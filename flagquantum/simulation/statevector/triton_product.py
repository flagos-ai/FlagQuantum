"""Prepare zero-state product prefixes for eager CUDA statevector execution."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from flagquantum.core.ir.circuit import Instruction

from ..gate_matrix import gate_matrix
from .triton_dense import _can_precompose, _GateKey, _region_word, evolve_dense_vector

ProductPrefix = complex | tuple[torch.Tensor, torch.Tensor]
_PrefixGate = tuple[int, str, tuple[tuple[str, int | float], ...]]
ProductWord = tuple[_PrefixGate, ...]
_MAX_COMPONENT_WIRES = 3
_MAX_TABLE_WIRES = 14


@dataclass(frozen=True)
class _ExpandedSubsystem:
    amplitudes: torch.Tensor
    shape: tuple[int, ...]


ProductSubsystem = _ExpandedSubsystem | tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class _ProductPartition:
    cut: int
    components: tuple[tuple[int, ...], ...]
    owners: tuple[int, ...]


@lru_cache(maxsize=64)
def _product_factors(n_qubits: int, word: ProductWord) -> np.ndarray:
    factors = np.zeros((n_qubits, 2), dtype=np.complex128)
    factors[:, 0] = 1
    with torch.inference_mode(False), torch.no_grad():
        for wire, name, params in word:
            matrix = gate_matrix(
                Instruction(name, (0,), params=dict(params)),
                bsz=1,
                device="cpu",
                dtype=torch.complex64,
            ).reshape(2, 2)
            factors[wire] = matrix.resolve_conj().numpy() @ factors[wire]
    factors.setflags(write=False)
    return factors


def _product_vector(factors: np.ndarray) -> np.ndarray:
    values = np.ones(1, dtype=np.complex128)
    for factor in factors:
        values = (values[:, None] * factor[None, :]).reshape(-1)
    return values


def _device_vector(values: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(values.astype(np.complex64)).to(device)


@lru_cache(maxsize=64)
def prepare_product_tables(
    n_qubits: int, word: ProductWord, device: torch.device
) -> ProductPrefix:
    factors = _product_factors(n_qubits, word)
    if np.all(factors[:, 0] == factors[:, 1]):
        return complex(np.prod(factors[:, 0]))
    # The high-address table is the outer index in row-major state order.
    left, right = np.array_split(factors, 2)
    with torch.inference_mode(False), torch.no_grad():
        return (
            _device_vector(_product_vector(left), device),
            _device_vector(_product_vector(right), device),
        )


def product_prefix_word(instructions: tuple[Instruction, ...]) -> ProductWord:
    """Identify a sufficiently wide unary prefix of a scalar program."""
    end = 0
    wires = set()
    for item in instructions:
        if len(item.wires) != 1:
            break
        end += 1
        wires.add(item.wires[0])
    if len(wires) < 8 or not all(_can_precompose(item) for item in instructions):
        return ()
    return tuple(
        (item.wires[0], item.name, tuple(sorted(item.params.items())))
        for item in instructions[:end]
    )


def prepare_product_prefix(
    instructions: tuple[Instruction, ...], n_qubits: int, device: torch.device
) -> tuple[int, ProductPrefix | None]:
    """Prepare only the prefix as a scalar or two compact tables."""
    word = product_prefix_word(instructions)
    return (
        (len(word), prepare_product_tables(n_qubits, word, device))
        if word
        else (0, None)
    )


@lru_cache(maxsize=64)
def _prepare_subsystem(
    n_qubits: int,
    prefix: ProductWord,
    active: tuple[int, ...],
    tail: tuple[_GateKey, ...],
    device: torch.device,
) -> ProductSubsystem | None:
    factors = _product_factors(n_qubits, prefix)
    spectators = np.delete(factors, active, axis=0)
    uniform = np.all(spectators[:, 0] == spectators[:, 1])
    first_low = n_qubits - len(active)
    if not uniform and active != tuple(range(first_low, n_qubits)):
        return None
    with torch.inference_mode(False), torch.no_grad():
        small = evolve_dense_vector(
            _product_vector(factors[list(active)]), len(active), tail
        )
        if uniform:
            shape = tuple(2 if wire in active else 1 for wire in range(n_qubits))
            return _ExpandedSubsystem(
                _device_vector(small * np.prod(spectators[:, 0]), device), shape
            )
        middle = n_qubits // 2
        left = _product_vector(factors[:middle])
        right = _product_vector(factors[middle:first_low])
        return _device_vector(left, device), _device_vector(
            (right[:, None] * small[None, :]).reshape(-1), device
        )


@lru_cache(maxsize=64)
def _product_partition(
    n_qubits: int, operands: tuple[tuple[int, ...], ...]
) -> _ProductPartition | None:
    """Find a state-index cut that keeps every small interaction component intact."""
    parents = list(range(n_qubits))
    sizes = [1] * n_qubits

    def root(wire: int) -> int:
        while wire != parents[wire]:
            parents[wire] = parents[parents[wire]]
            wire = parents[wire]
        return wire

    for first, *others in operands:
        component = root(first)
        for wire in others:
            other = root(wire)
            if component == other:
                continue
            combined_size = sizes[component] + sizes[other]
            if combined_size > _MAX_COMPONENT_WIRES:
                return None
            if sizes[component] < sizes[other]:
                component, other = other, component
            parents[other] = component
            sizes[component] = combined_size

    grouped: dict[int, list[int]] = {}
    for wire in range(n_qubits):
        grouped.setdefault(root(wire), []).append(wire)
    components = tuple(tuple(wires) for wires in grouped.values())
    cuts = range(
        max(1, n_qubits - _MAX_TABLE_WIRES),
        min(n_qubits - 1, _MAX_TABLE_WIRES) + 1,
    )
    valid = (
        cut
        for cut in cuts
        if all(not wires[0] < cut <= wires[-1] for wires in components)
    )
    cut = min(valid, key=lambda index: abs(2 * index - n_qubits), default=None)
    if cut is None:
        return None
    owners = [0] * n_qubits
    for index, wires in enumerate(components):
        for wire in wires:
            owners[wire] = index
    return _ProductPartition(cut, components, tuple(owners))


@lru_cache(maxsize=64)
def _prepare_partition(
    n_qubits: int,
    prefix: ProductWord,
    partition: _ProductPartition,
    words: tuple[tuple[_GateKey, ...], ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    factors = _product_factors(n_qubits, prefix)
    cut = partition.cut
    left = np.ones((1,) * cut, dtype=np.complex128)
    right = np.ones((1,) * (n_qubits - cut), dtype=np.complex128)
    with torch.inference_mode(False), torch.no_grad():
        for wires, word in zip(partition.components, words, strict=True):
            small = evolve_dense_vector(
                _product_vector(factors[list(wires)]), len(wires), word
            )
            # Broadcast in original wire order, including interleaved components.
            if wires[-1] < cut:
                shape = tuple(2 if wire in wires else 1 for wire in range(cut))
                left = left * small.reshape(shape)
            else:
                shape = tuple(
                    2 if wire in wires else 1 for wire in range(cut, n_qubits)
                )
                right = right * small.reshape(shape)
        return _device_vector(left.reshape(-1), device), _device_vector(
            right.reshape(-1), device
        )


def prepare_product_subsystem(
    prefix: ProductWord,
    tail: tuple[Instruction, ...],
    n_qubits: int,
    device: torch.device,
) -> ProductSubsystem | None:
    """Evolve small independent components before writing the full state."""
    if len(tail) < 16:
        return None
    active: set[int] = set()
    for instruction in tail:
        active.update(instruction.wires)
        if len(active) > _MAX_COMPONENT_WIRES:
            break
    else:
        wires = tuple(sorted(active))
        return _prepare_subsystem(
            n_qubits, prefix, wires, _region_word(tail, wires), device
        )

    partition = _product_partition(
        n_qubits, tuple(instruction.wires for instruction in tail)
    )
    if partition is None:
        return None
    grouped: list[list[Instruction]] = [[] for _ in partition.components]
    for instruction in tail:
        grouped[partition.owners[instruction.wires[0]]].append(instruction)
    words = tuple(
        _region_word(tuple(instructions), wires)
        for instructions, wires in zip(grouped, partition.components, strict=True)
    )
    return _prepare_partition(n_qubits, prefix, partition, words, device)


def materialize_product_subsystem(
    subsystem: ProductSubsystem, n_qubits: int, device: str
) -> torch.Tensor:
    if isinstance(subsystem, _ExpandedSubsystem):
        return (
            subsystem.amplitudes.view(subsystem.shape)
            .expand((2,) * n_qubits)
            .contiguous()
            .view(1, -1)
        )
    return materialize_product_prefix(subsystem, n_qubits, device)


def materialize_product_prefix(
    prefix: ProductPrefix, n_qubits: int, device: str
) -> torch.Tensor:
    """Write the complete state in one CUDA fill or outer product."""
    if isinstance(prefix, complex):
        return torch.full(
            (1, 1 << n_qubits), prefix, dtype=torch.complex64, device=device
        )
    left, right = prefix
    return (left[:, None] * right[None, :]).reshape(1, -1)
