"""Prepare small fused matrices for deep CUDA statevector regions."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import numpy as np

from flagquantum.core.ir.circuit import Instruction

from ...gate_matrix import gate_matrix

_GateKey = tuple[str, tuple[int, ...], tuple[tuple[str, int | float], ...]]
_DenseRegion = tuple[int, int, tuple[int, ...]]
_PREPARED_DENSE_MATRIX_CACHE_SIZE = 512


def _can_precompose(item: Instruction) -> bool:
    if len(item.wires) not in (1, 2) or item.matrix is not None:
        return False
    # Avoid repeated missing-key lookups on read-only scalar snapshots.
    if item.metadata and (
        item.metadata.get("is_channel") or item.metadata.get("is_dynamic")
    ):
        return False
    for value in item.params.values():
        if type(value) not in (int, float):
            return False
    return True


PRECOMPOSED_GATE = "_triton_dense_region"


@lru_cache(maxsize=32)
def dense_region_layout(
    qubits: tuple[tuple[int, ...], ...], gate_names: tuple[str, ...]
) -> tuple[_DenseRegion, ...]:
    """Find long contiguous gate regions on two or three active qubits."""
    regions = []
    start = 0
    while start < len(qubits):
        opening = qubits[start]
        if len(opening) != 2:
            start += 1
            continue
        active = set(opening)
        end = start + 1
        while end < len(qubits):
            expanded = active.union(qubits[end])
            if len(expanded) > 3:
                break
            active = expanded
            end += 1
        if end - start >= 16 and any(
            name not in {"cx", "cz", "rzz"} for name in gate_names[start:end]
        ):
            regions.append((start, end, tuple(sorted(active))))
        start = end
    return tuple(regions)


def dense_regions(instructions: tuple[Instruction, ...]) -> tuple[_DenseRegion, ...]:
    if not all(_can_precompose(item) for item in instructions):
        return ()
    return dense_region_layout(
        tuple(item.wires for item in instructions),
        tuple(item.name for item in instructions),
    )


def _region_word(
    instructions: tuple[Instruction, ...], qubits: tuple[int, ...]
) -> tuple[_GateKey, ...]:
    local_wires = {wire: index for index, wire in enumerate(qubits)}
    return tuple(
        (
            item.name,
            tuple(local_wires[wire] for wire in item.wires),
            tuple(sorted(item.params.items())),
        )
        for item in instructions
    )


@lru_cache(maxsize=1024)
def _embedded_matrix(width: int, gate: _GateKey) -> np.ndarray:
    import numpy as np

    name, wires, params = gate
    operator = (
        gate_matrix(
            Instruction(name, wires, params=dict(params)),
            bsz=1,
            device="cpu",
            dtype=torch.complex64,
        )
        .reshape(1 << len(wires), -1)
        .numpy()
    )
    lanes = np.arange(1 << width)
    local = np.zeros_like(lanes)
    mask = 0
    for wire in wires:
        bit = width - wire - 1
        local = (local << 1) | ((lanes >> bit) & 1)
        mask |= 1 << bit
    unaffected = lanes & ~mask
    result = np.where(
        unaffected[:, None] == unaffected[None, :],
        operator[local[:, None], local[None, :]],
        0,
    ).astype(np.complex128)
    result.setflags(write=False)
    return result


def _precompose_dense_array(width: int, word: tuple[_GateKey, ...]) -> np.ndarray:
    import numpy as np

    with torch.inference_mode(False), torch.no_grad():
        product = np.eye(1 << width, dtype=np.complex128)
        for gate in word:
            product = _embedded_matrix(width, gate) @ product
        return product


def precompose_dense_matrix(width: int, word: tuple[_GateKey, ...]) -> torch.Tensor:
    """Build the gate product in application order and return a complex64 matrix."""
    import numpy as np

    with torch.inference_mode(False), torch.no_grad():
        return torch.from_numpy(
            _precompose_dense_array(width, word).astype(np.complex64)
        )


def evolve_dense_vector(
    vector: np.ndarray, width: int, word: tuple[_GateKey, ...]
) -> np.ndarray:
    """Apply a local gate word to a known input using complex128 preparation."""
    for gate in word:
        vector = _embedded_matrix(width, gate) @ vector
    return vector


def evolve_local_vector(
    vector: np.ndarray,
    width: int,
    regions: Iterable[tuple[tuple[int, ...], np.ndarray]],
) -> np.ndarray:
    """Apply small region matrices to a component without embedding them."""
    import numpy as np

    shape = (2,) * width
    for wires, matrix in regions:
        arity = len(wires)
        leading = tuple(range(arity))
        columns = np.moveaxis(vector.reshape(shape), wires, leading)
        # A small contraction avoids dispatching a threaded BLAS multiply.
        result = np.einsum("ij,jk->ik", matrix, columns.reshape(1 << arity, -1))
        vector = np.moveaxis(result.reshape(shape), leading, wires).reshape(-1)
    return vector


@lru_cache(maxsize=_PREPARED_DENSE_MATRIX_CACHE_SIZE)
def _prepared_host_dense_matrix(width: int, word: tuple[_GateKey, ...]) -> torch.Tensor:
    return precompose_dense_matrix(width, word)


@lru_cache(maxsize=_PREPARED_DENSE_MATRIX_CACHE_SIZE)
def _prepared_dense_matrix(
    width: int, word: tuple[_GateKey, ...], device: torch.device
) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        return _prepared_host_dense_matrix(width, word).to(device)


def dense_basis_matrices(
    instructions: tuple[Instruction, ...],
    regions: tuple[_DenseRegion, ...],
    length: int,
) -> tuple[torch.Tensor, ...]:
    """Read the leading precomposed matrices on the host."""
    return tuple(
        _prepared_host_dense_matrix(
            len(wires), _region_word(instructions[start:stop], wires)
        )
        for start, stop, wires in regions[:length]
    )


def prepare_dense_instructions(
    instructions: tuple[Instruction, ...],
    regions: tuple[_DenseRegion, ...],
    device: torch.device,
) -> tuple[tuple[Instruction, ...], frozenset[int]]:
    """Collapse selected regions and return their positions in the lowered word."""
    lowered: list[Instruction] = []
    dense_positions = set()
    previous = 0
    for start, end, wires in regions:
        lowered.extend(instructions[previous:start])
        word = _region_word(instructions[start:end], wires)
        matrix = _prepared_dense_matrix(len(wires), word, device)
        dense_positions.add(len(lowered))
        lowered.append(Instruction("unitary", wires, matrix=matrix))
        previous = end
    lowered.extend(instructions[previous:])
    return tuple(lowered), frozenset(dense_positions)
