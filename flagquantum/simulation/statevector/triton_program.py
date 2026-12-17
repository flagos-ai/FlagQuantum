"""Differentiable matrix evolution with Triton kernels."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module
from itertools import combinations
from types import MappingProxyType
from typing import Any, Literal, cast

import torch
from torch.autograd.function import once_differentiable

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.operators.schema import canonical_opcode

from .triton_cost import CudaLaunchCosts, cuda_launch_costs
from .triton_dense import (
    PRECOMPOSED_GATE,
    _can_precompose,
    _DenseRegion,
    dense_region_layout,
)
from .triton_product import ProductPrefix, materialize_product_prefix

_RZ_CX_RY_CX = ("rz", "cx", "ry", "cx")
# Below this size, a device-side 2x2 product may cost more than a state pass.
_MIN_CUDA_QUBITS_FOR_MATRIX_FUSION = 22
_MIN_CUDA_QUBITS_FOR_CX_FUSION = 24
# Interleaved real and imaginary output indices must fit in signed int32.
_MAX_CUDA_QUBITS_FOR_CX_FUSION = 30
# The cataloged kernel unrolls the index permutation.
_MAX_CX_GATES_PER_KERNEL = 8
_TWO_QUBIT_DIAGONALS = frozenset({"cz", "rzz"})
_MIN_CUDA_QUBITS_FOR_DIAGONAL_FUSION = 24
_MAX_DIAGONAL_GATES_PER_KERNEL = 8
_DIAGONAL_GREEDY_WINDOW = 32
_DIAGONAL_SEARCH_WINDOWS = (8, 16)
_MAX_GATES_FOR_DIAGONAL_SEARCH = 16_384
_MAX_GATES_PER_TILE = 8
_MAX_ACTIVE_TILE_QUBITS = 3
_MIN_TILE_STATE_PASSES = 3
_TILE_DEPENDENCY_WINDOW = 64
_MIN_DENSE_WORD_GATES = 4
# The marginal first launch on A100 reached 569 ms for the shared three-wire binary.
_RUNTIME_TILE_COLD_US = 600_000
# Incremental disk load once the common Triton CUDA startup is paid.
_RUNTIME_TILE_DISK_LOAD_US = 8_000
# Allow for materializing an uncached gate descriptor in addition to warm packing.
_RUNTIME_TILE_DESCRIPTOR_US = 30
_launched_runtime_tiles: set[tuple[torch.device, int]] = set()
_DENSE_REGION_SETUP_US_PER_GATE = 24
# Dense and runtime gate words use the same width-specific CUDA binary.
_DENSE_REGION_DISK_LOAD_US = _RUNTIME_TILE_DISK_LOAD_US
# A three-wire binary takes longer to compile than a two-wire binary.
_DENSE_REGION_COLD_US = {2: 400_000, 3: 600_000}
# Reserve time for CUDA BLAS initialization even on subsequent selections.
_DENSE_MATMUL_FIRST_US = 50_000


@dataclass(frozen=True)
class _DenseExecution:
    regions: tuple[_DenseRegion, ...]
    matmul: bool = False
    order: tuple[int, ...] = ()

    @property
    def widths(self) -> frozenset[int]:
        return frozenset(len(wires) for _, _, wires in self.regions)


@dataclass(frozen=True)
class _DenseCandidate:
    kind: Literal["ordinary", "tile", "precomposed", "matmul"]
    schedule_us: float
    preparation_us: float = 0
    startup_us: float = 0
    execution: _DenseExecution | None = None
    tile_widths: frozenset[int] = frozenset()

    @property
    def widths(self) -> frozenset[int]:
        return self.execution.widths if self.execution is not None else self.tile_widths

    @property
    def total_us(self) -> float:
        return self.schedule_us + self.preparation_us + self.startup_us


@dataclass(frozen=True)
class _DenseDecision:
    candidates: tuple[_DenseCandidate, ...]
    selected: _DenseCandidate
    baseline: _DenseCandidate
    margin_us: float
    reason: Literal["gain_below_margin", "estimated_gain"]


def _launch(
    state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.statevector.program"
    )
    module: Any = getattr(torch, state.device.type)
    with module.device(state.device):
        return cast(
            torch.Tensor,
            kernel.launch_matrix(state.contiguous(), matrix.contiguous(), qubits),
        )


def _launch_two_local_matrices(
    state: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    first_qubit: int,
    second_qubit: int,
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.statevector.program"
    )
    with torch.accelerator.device_index(state.device.index):
        return cast(
            torch.Tensor,
            kernel.launch_two_local_matrices(
                state,
                first.contiguous(),
                second.contiguous(),
                first_qubit,
                second_qubit,
            ),
        )


def _launch_diagonal_region(
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    qubits: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    from ..kernels.triton.statevector.diagonal import launch_two_qubit_diagonal_region

    with torch.accelerator.device_index(state.device.index):
        return launch_two_qubit_diagonal_region(state, matrices, qubits)


def _launch_cx_region(
    state: torch.Tensor, qubits: tuple[tuple[int, ...], ...], n_qubits: int
) -> torch.Tensor:
    from .cx_sequence_dispatch import (
        _apply_cataloged_cx_sequence,
        _build_cx_sequence_masks,
    )

    controls, targets = zip(*qubits, strict=True)
    control_masks, target_masks, reverse_controls, reverse_targets = (
        _build_cx_sequence_masks(
            controls,
            targets,
            n_qubits=n_qubits,
            device=state.device,
            non_blocking=True,
        )
    )
    return _apply_cataloged_cx_sequence(
        state,
        control_masks=control_masks,
        target_masks=target_masks,
        reverse_control_masks=reverse_controls,
        reverse_target_masks=reverse_targets,
        n_wires=n_qubits,
    )


def _launch_rz_cx_ry_cx(
    state: torch.Tensor,
    rz: torch.Tensor,
    ry: torch.Tensor,
    rz_qubit: int,
    control: int,
    target: int,
) -> torch.Tensor:
    kernel: Any = import_module(
        "flagquantum.simulation.kernels.triton.statevector.program"
    )
    module: Any = getattr(torch, state.device.type)
    with module.device(state.device):
        return cast(
            torch.Tensor,
            kernel.launch_rz_cx_ry_cx(state, rz, ry, rz_qubit, control, target),
        )


class _ApplyMatrix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
    ) -> torch.Tensor:
        ctx.save_for_backward(state, matrix)
        ctx.qubits = qubits
        return _launch(state, matrix, qubits)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, upstream: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        state, matrix = ctx.saved_tensors
        state_gradient = matrix_gradient = None
        if ctx.needs_input_grad[0]:
            state_gradient = _launch(upstream, matrix.mH.resolve_conj(), ctx.qubits)
        if ctx.needs_input_grad[1]:
            n_qubits = state.numel().bit_length() - 1
            order = (*ctx.qubits, *(w for w in range(n_qubits) if w not in ctx.qubits))
            # The gate-matrix VJP uses Torch; reverse state evolution uses Triton.
            before = (
                state.reshape((2,) * n_qubits)
                .permute(order)
                .reshape(matrix.shape[0], -1)
            )
            after = (
                upstream.reshape((2,) * n_qubits)
                .permute(order)
                .reshape(matrix.shape[0], -1)
            )
            matrix_gradient = after @ before.mH
        return state_gradient, matrix_gradient, None


_MatrixStep = Literal[
    "matrix",
    "single_qubit_region",
    "cx_region",
    "rz_cx_ry_cx",
    "diagonal_region",
    "amplitude_tile",
    "dense_region",
]


def matrix_program_gate_names(instructions: tuple[Instruction, ...]) -> tuple[str, ...]:
    return tuple(
        canonical_opcode(item.name) if item.matrix is None else ""
        for item in instructions
    )


def _diagonal_gate_order(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    *,
    window: int = _DIAGONAL_GREEDY_WINDOW,
    trim_deferred: bool = False,
) -> list[int]:
    """Move diagonal gates forward across disjoint gates within a short window."""

    order: list[int] = []
    offset = 0
    while offset < len(gate_names):
        if gate_names[offset] not in _TWO_QUBIT_DIAGONALS:
            order.append(offset)
            offset += 1
            continue
        diagonal = [offset]
        deferred = []
        blocked_qubits: set[int] = set()
        limit = min(len(gate_names), offset + window)
        end = offset + 1
        while end < limit and len(diagonal) < _MAX_DIAGONAL_GATES_PER_KERNEL:
            if gate_names[end] in _TWO_QUBIT_DIAGONALS and blocked_qubits.isdisjoint(
                qubits[end]
            ):
                diagonal.append(end)
            else:
                deferred.append(end)
                blocked_qubits.update(qubits[end])
            end += 1
        order.extend(diagonal)
        if trim_deferred:
            # Leave the untouched suffix available to seed the next group.
            end = diagonal[-1] + 1
            order.extend(index for index in deferred if index < end)
        else:
            order.extend(deferred)
        offset = end
    return order


def _can_fuse_diagonal(
    n_qubits: int, *, cuda: bool, gradients: bool, capturing: bool
) -> bool:
    return (
        cuda
        and _MIN_CUDA_QUBITS_FOR_DIAGONAL_FUSION <= n_qubits <= 30
        and not gradients
        and not capturing
    )


def _matrix_program_steps(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    *,
    n_qubits: int,
    cuda: bool,
    gradients: bool,
    capturing: bool = False,
) -> Iterator[tuple[_MatrixStep, int, int]]:
    fuse_four_gates = bool(gate_names) and not gradients
    fuse_matrices = cuda and n_qubits >= _MIN_CUDA_QUBITS_FOR_MATRIX_FUSION
    fuse_cx = (
        cuda
        and _MIN_CUDA_QUBITS_FOR_CX_FUSION <= n_qubits <= _MAX_CUDA_QUBITS_FOR_CX_FUSION
        and not capturing
    )
    fuse_diagonal = bool(gate_names) and _can_fuse_diagonal(
        n_qubits, cuda=cuda, gradients=gradients, capturing=capturing
    )
    offset = 0
    while offset < len(qubits):
        end = offset + 1
        kind: _MatrixStep = "matrix"
        if gate_names and gate_names[offset] == PRECOMPOSED_GATE:
            yield "dense_region", offset, end
            offset = end
            continue
        if fuse_four_gates and gate_names[offset : offset + 4] == _RZ_CX_RY_CX:
            rz_qubits, cx_qubits, ry_qubits, closing_qubits = qubits[
                offset : offset + 4
            ]
            control, target = cx_qubits
            if (
                cx_qubits == closing_qubits
                and ry_qubits == (target,)
                and rz_qubits
                in (
                    (control,),
                    (target,),
                )
            ):
                yield "rz_cx_ry_cx", offset, offset + 4
                offset += 4
                continue
        if fuse_cx and gate_names[offset : offset + 2] == ("cx", "cx"):
            kind = "cx_region"
            limit = min(len(qubits), offset + _MAX_CX_GATES_PER_KERNEL)
            end += 1
            while end < limit and gate_names[end] == "cx":
                end += 1
        elif (
            fuse_diagonal
            and end < len(qubits)
            and gate_names[offset] in _TWO_QUBIT_DIAGONALS
            and gate_names[end] in _TWO_QUBIT_DIAGONALS
        ):
            kind = "diagonal_region"
            limit = min(len(qubits), offset + _MAX_DIAGONAL_GATES_PER_KERNEL)
            end += 1
            while end < limit and gate_names[end] in _TWO_QUBIT_DIAGONALS:
                end += 1
        elif fuse_matrices and len(qubits[offset]) == 1:
            kind = "single_qubit_region"
            while end < len(qubits) and len(qubits[end]) == 1:
                # Leave the opening RZ available for the four-gate kernel.
                if fuse_four_gates and gate_names[end : end + 4] == _RZ_CX_RY_CX:
                    break
                end += 1
        yield kind, offset, end
        offset = end


def _single_qubit_launches(
    qubits: tuple[tuple[int, ...], ...], n_qubits: int, gradients: bool
) -> Iterator[tuple[int, ...]]:
    if gradients:
        yield from qubits
        return
    # Pair the most significant bits first for more coalesced loads.
    pending = iter(sorted(qubits))
    for first in pending:
        if n_qubits - first[0] - 1 < 3:
            yield first
            yield from pending
            break
        second = next(pending, ())
        yield (*first, *second)


@dataclass(frozen=True)
class _MatrixSchedule:
    order: tuple[int, ...]
    qubits: tuple[tuple[int, ...], ...]
    steps: tuple[tuple[_MatrixStep, int, int], ...]
    scans: float


def _weighted_state_passes(
    steps: tuple[tuple[_MatrixStep, int, int], ...],
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    gradients: bool,
) -> float:
    scans = 0.0
    for kind, start, end in steps:
        if kind == "single_qubit_region":
            distinct = tuple(dict.fromkeys(qubits[start:end]))
            scans += sum(
                1 for _ in _single_qubit_launches(distinct, n_qubits, gradients)
            )
        elif kind == "matrix" and len(qubits[start]) == 2:
            scans += 1.3
        else:
            scans += 1
    return scans


def _matrix_schedule(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    *,
    n_qubits: int,
    cuda: bool,
    gradients: bool,
    capturing: bool = False,
    window: int = _DIAGONAL_GREEDY_WINDOW,
    trim_deferred: bool = False,
) -> _MatrixSchedule:
    order: tuple[int, ...] = ()
    if not _TWO_QUBIT_DIAGONALS.isdisjoint(gate_names) and _can_fuse_diagonal(
        n_qubits, cuda=cuda, gradients=gradients, capturing=capturing
    ):
        order = tuple(
            _diagonal_gate_order(
                qubits, gate_names, window=window, trim_deferred=trim_deferred
            )
        )
        qubits = tuple(qubits[index] for index in order)
        gate_names = tuple(gate_names[index] for index in order)
    steps = tuple(
        _matrix_program_steps(
            qubits,
            gate_names,
            n_qubits=n_qubits,
            cuda=cuda,
            gradients=gradients,
            capturing=capturing,
        )
    )
    scans = _weighted_state_passes(steps, qubits, n_qubits, gradients)
    return _MatrixSchedule(order, qubits, steps, scans)


def _calibrated_schedule_us(
    schedule: _MatrixSchedule,
    n_qubits: int,
    costs: CudaLaunchCosts,
    gate_names: tuple[str, ...] = (),
    *,
    dense_matmul: bool = False,
) -> float:
    def low_bits(wires: tuple[int, ...]) -> int:
        return sum(wire >= n_qubits - 3 for wire in wires)

    total = 0.0
    for kind, start, end in schedule.steps:
        if kind == "single_qubit_region":
            distinct = tuple(dict.fromkeys(schedule.qubits[start:end]))
            total += (end - start - len(distinct)) * costs.matrix_product
            for wires in _single_qubit_launches(distinct, n_qubits, gradients=False):
                timings = costs.matrix_1q if len(wires) == 1 else costs.two_local
                total += timings[low_bits(wires)]
        elif kind == "dense_region":
            wires = schedule.qubits[start]
            width = len(wires)
            total += (
                costs.dense_matmul[width - 2]
                if dense_matmul
                else costs.dense_regions[width - 2][low_bits(wires)]
            )
        elif kind == "amplitude_tile":
            operands = schedule.qubits[start:end]
            wires = tuple({wire for gate_wires in operands for wire in gate_wires})
            dense = sum(
                len(gate_wires) == 2 and name not in {"cx", "cz", "rzz"}
                for gate_wires, name in zip(
                    operands, gate_names[start:end], strict=True
                )
            )
            total += costs.runtime_tile_us(
                len(wires), low_bits(wires), end - start, dense
            )
            total += _RUNTIME_TILE_DESCRIPTOR_US
        elif kind == "diagonal_region":
            total += costs.diagonal_region[end - start - 2]
        elif kind == "cx_region":
            total += costs.cx_region[end - start - 2]
        elif kind == "rz_cx_ry_cx":
            total += costs.rz_cx_ry_cx[low_bits(schedule.qubits[start + 1])]
        else:
            wires = schedule.qubits[start]
            timings = costs.matrix_1q if len(wires) == 1 else costs.matrix_2q
            total += timings[low_bits(wires)]
    return total


@lru_cache(maxsize=16)
def _search_diagonal_schedule(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    search: bool,
    costs: CudaLaunchCosts | None = None,
) -> _MatrixSchedule:
    greedy = _matrix_schedule(
        qubits, gate_names, n_qubits=n_qubits, cuda=True, gradients=False
    )
    if not search:
        return greedy

    candidates = [greedy]
    for window, trim in (
        *((window, False) for window in _DIAGONAL_SEARCH_WINDOWS),
        (_DIAGONAL_GREEDY_WINDOW, True),
    ):
        candidates.append(
            _matrix_schedule(
                qubits,
                gate_names,
                n_qubits=n_qubits,
                cuda=True,
                gradients=False,
                window=window,
                trim_deferred=trim,
            )
        )

    weighted = min(range(len(candidates)), key=lambda index: candidates[index].scans)
    if greedy.scans - candidates[weighted].scans < max(2, 0.03 * greedy.scans):
        weighted = 0
    if costs is None:
        return candidates[weighted]

    timings = [_calibrated_schedule_us(item, n_qubits, costs) for item in candidates]
    best = min(range(len(candidates)), key=timings.__getitem__)
    weighted_us = timings[weighted]
    # Require a larger gain when leaving greedy, where search overhead matters.
    # When two optimized schedules are close, keep the established selection.
    min_gain = (
        max(2 * costs.matrix_1q[0], 0.03 * weighted_us)
        if weighted == 0
        else 0.01 * weighted_us
    )
    return (
        candidates[best]
        if weighted_us - timings[best] >= min_gain
        else candidates[weighted]
    )


def _select_matrix_schedule(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    *,
    n_qubits: int,
    cuda: bool,
    gradients: bool,
    capturing: bool = False,
    search: bool = True,
    device: torch.device | None = None,
) -> _MatrixSchedule:
    if (
        len(qubits) <= _MAX_GATES_FOR_DIAGONAL_SEARCH
        and _can_fuse_diagonal(
            n_qubits, cuda=cuda, gradients=gradients, capturing=capturing
        )
        and not _TWO_QUBIT_DIAGONALS.isdisjoint(gate_names)
    ):
        search = (
            search and sum(name in _TWO_QUBIT_DIAGONALS for name in gate_names) >= 32
        )
        costs = cuda_launch_costs(device, n_qubits) if search else None
        return _search_diagonal_schedule(qubits, gate_names, n_qubits, search, costs)
    return _matrix_schedule(
        qubits,
        gate_names,
        n_qubits=n_qubits,
        cuda=cuda,
        gradients=gradients,
        capturing=capturing,
    )


def estimate_cuda_matrix_program_ms(
    instructions: tuple[Instruction, ...], *, n_qubits: int, gradients: bool
) -> float:
    """Estimate relative planning costs from warmed A100 measurements."""
    qubits = tuple(item.wires for item in instructions)
    names = matrix_program_gate_names(instructions)
    matrix_ms = sum(
        0.67 if name == "u3" else 0.15 if item.params else 0.03
        for name, item in zip(names, instructions, strict=True)
    )
    schedule = _select_matrix_schedule(
        qubits, names, n_qubits=n_qubits, cuda=True, gradients=gradients
    )
    return matrix_ms + schedule.scans * max(0.004, (2**n_qubits) * 16 / 1.2e9)


def _tile_matrix_steps(
    steps: tuple[tuple[_MatrixStep, int, int], ...],
    qubits: tuple[tuple[int, ...], ...],
) -> Iterator[tuple[_MatrixStep, int, int]]:
    """Combine adjacent kernel steps when at least three passes fit one small tile."""
    index = 0
    while index < len(steps):
        _, start, stop = steps[index]
        active: set[int] = set()
        end = index
        for candidate in range(index, min(index + _MAX_GATES_PER_TILE, len(steps))):
            kind, first, last = steps[candidate]
            if kind == "dense_region" or last - start > _MAX_GATES_PER_TILE:
                break
            operands = qubits[first:last]
            if any(len(wires) not in (1, 2) for wires in operands):
                break
            active.update(wire for wires in operands for wire in wires)
            if len(active) > _MAX_ACTIVE_TILE_QUBITS:
                break
            end, stop = candidate, last
        if end - index + 1 >= _MIN_TILE_STATE_PASSES and any(
            len(wires) == 2 for wires in qubits[start:stop]
        ):
            yield "amplitude_tile", start, stop
            index = end + 1
        else:
            yield steps[index]
            index += 1


def _dependency_words(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    max_gates: int,
    accept: Callable[[list[int], frozenset[int]], bool],
) -> Iterator[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Grow connected words across gates on disjoint wires within a fixed window."""
    wires = tuple(frozenset(operands) for operands in qubits)
    scheduled = [False] * len(qubits)
    for start, active in enumerate(wires):
        if scheduled[start]:
            continue
        word = [start]
        if 1 <= len(active) <= 2 and gate_names[start] != PRECOMPOSED_GATE:
            blocked: set[int] = set()
            for index in range(
                start + 1, min(len(wires), start + _TILE_DEPENDENCY_WINDOW)
            ):
                if scheduled[index]:
                    continue
                operands = wires[index]
                if (
                    1 <= len(operands) <= 2
                    and gate_names[index] != PRECOMPOSED_GATE
                    and not active.isdisjoint(operands)
                    and blocked.isdisjoint(operands)
                    and len(active | operands) <= _MAX_ACTIVE_TILE_QUBITS
                ):
                    word.append(index)
                    active = active | operands
                    if len(word) == max_gates:
                        break
                else:
                    # A later gate can cross skipped gates only on disjoint wires.
                    blocked.update(operands)
        if accept(word, active):
            for index in word:
                scheduled[index] = True
            yield tuple(word), tuple(sorted(active))
        else:
            yield (start,), ()


def _dependent_tile_words(
    qubits: tuple[tuple[int, ...], ...], gate_names: tuple[str, ...], n_qubits: int
) -> Iterator[tuple[int, ...]]:
    def accept(word: list[int], active: frozenset[int]) -> bool:
        if len(word) < _MIN_TILE_STATE_PASSES or len(active) < 2:
            return False
        local_qubits = tuple(qubits[index] for index in word)
        local_names = tuple(gate_names[index] for index in word)
        local_steps = tuple(
            _matrix_program_steps(
                local_qubits, local_names, n_qubits=n_qubits, cuda=True, gradients=False
            )
        )
        return (
            _weighted_state_passes(local_steps, local_qubits, n_qubits, False)
            >= _MIN_TILE_STATE_PASSES
        )

    for word, _ in _dependency_words(qubits, gate_names, _MAX_GATES_PER_TILE, accept):
        yield word


@lru_cache(maxsize=32)
def _dependency_dense_execution(
    qubits: tuple[tuple[int, ...], ...], gate_names: tuple[str, ...]
) -> _DenseExecution | None:
    diagonal_or_permutation = {"cx", "cz", "rzz"}
    if all(name in diagonal_or_permutation for name in gate_names):
        return None

    def accept(word: list[int], active: frozenset[int]) -> bool:
        return (
            len(word) >= _MIN_DENSE_WORD_GATES
            and len(active) >= 2
            and any(gate_names[index] not in diagonal_or_permutation for index in word)
        )

    order: list[int] = []
    regions: list[_DenseRegion] = []
    for word, active in _dependency_words(
        qubits, gate_names, _TILE_DEPENDENCY_WINDOW, accept
    ):
        start = len(order)
        order.extend(word)
        if active:
            regions.append((start, len(order), active))
    if not regions:
        return None
    return _DenseExecution(
        tuple(regions), order=tuple(order) if order != list(range(len(qubits))) else ()
    )


@lru_cache(maxsize=16)
def _dependency_tile_schedule(
    steps: tuple[tuple[_MatrixStep, int, int], ...],
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
) -> _MatrixSchedule:
    contiguous = tuple(_tile_matrix_steps(steps, qubits))
    contiguous_scans = _weighted_state_passes(contiguous, qubits, n_qubits, False)
    words = tuple(_dependent_tile_words(qubits, gate_names, n_qubits))
    if len(words) == len(qubits):
        return _MatrixSchedule((), qubits, contiguous, contiguous_scans)

    order = tuple(index for word in words for index in word)
    ordered_qubits = tuple(qubits[index] for index in order)
    ordered_names = tuple(gate_names[index] for index in order)
    result: list[tuple[_MatrixStep, int, int]] = []

    def append_gap(start: int, end: int) -> None:
        result.extend(
            (kind, start + first, start + last)
            for kind, first, last in _matrix_program_steps(
                ordered_qubits[start:end],
                ordered_names[start:end],
                n_qubits=n_qubits,
                cuda=True,
                gradients=False,
            )
        )

    gap = offset = 0
    for word in words:
        stop = offset + len(word)
        if len(word) > 1:
            append_gap(gap, offset)
            result.append(("amplitude_tile", offset, stop))
            gap = stop
        offset = stop
    append_gap(gap, offset)
    candidate = tuple(result)
    scans = _weighted_state_passes(candidate, ordered_qubits, n_qubits, False)
    if scans >= contiguous_scans:
        return _MatrixSchedule((), qubits, contiguous, contiguous_scans)
    return _MatrixSchedule(order, ordered_qubits, candidate, scans)


@lru_cache(maxsize=16)
def _automatic_tile_schedule(
    steps: tuple[tuple[_MatrixStep, int, int], ...],
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    costs: CudaLaunchCosts,
    warm_widths: frozenset[int],
    disk_widths: frozenset[int] = frozenset(),
) -> _MatrixSchedule | None:
    if len(steps) < _MIN_TILE_STATE_PASSES or any(
        len(operands) not in (1, 2) and name != PRECOMPOSED_GATE
        for operands, name in zip(qubits, gate_names, strict=True)
    ):
        return None
    baseline_us = _calibrated_schedule_us(
        _MatrixSchedule((), qubits, steps, 0), n_qubits, costs
    )
    # Without a warm tile binary, even eliminating every launch must cover JIT.
    if not (warm_widths or disk_widths) and baseline_us <= _RUNTIME_TILE_COLD_US:
        return None

    candidate = _dependency_tile_schedule(steps, qubits, gate_names, n_qubits)
    widths = _tile_widths(candidate)
    if not widths:
        return None
    candidate_names = (
        tuple(gate_names[index] for index in candidate.order)
        if candidate.order
        else gate_names
    )
    candidate_us = _calibrated_schedule_us(candidate, n_qubits, costs, candidate_names)
    candidate_us += sum(
        _RUNTIME_TILE_DISK_LOAD_US if width in disk_widths else _RUNTIME_TILE_COLD_US
        for width in widths - warm_widths
    )
    margin = max(2 * costs.matrix_1q[0], 0.05 * baseline_us)
    return candidate if baseline_us - candidate_us >= margin else None


def _tile_widths(schedule: _MatrixSchedule) -> frozenset[int]:
    return frozenset(
        len({wire for operands in schedule.qubits[start:end] for wire in operands})
        for kind, start, end in schedule.steps
        if kind == "amplitude_tile"
    )


def _select_runtime_tiles(
    steps: tuple[tuple[_MatrixStep, int, int], ...],
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    device: torch.device,
    costs: CudaLaunchCosts,
) -> _MatrixSchedule | None:
    warm = frozenset(
        width for width in (2, 3) if (device, width) in _launched_runtime_tiles
    )
    args = steps, qubits, gate_names, n_qubits, costs, warm
    selected = _automatic_tile_schedule(*args)
    if selected is not None:
        return selected
    optimistic = _automatic_tile_schedule(*args, frozenset({2, 3}) - warm)
    if optimistic is None:
        return None

    from ..kernels.triton.statevector.amplitude_tile import (
        runtime_tile_has_reusable_binary,
    )

    disk = frozenset(
        width
        for width in _tile_widths(optimistic) - warm
        if runtime_tile_has_reusable_binary(device, width)
    )
    return _automatic_tile_schedule(*args, disk)


def _estimate_precomposed_candidate(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    device: torch.device,
    regions: tuple[_DenseRegion, ...],
    costs: CudaLaunchCosts,
    *,
    dense_matmul: bool = False,
    order: tuple[int, ...] = (),
) -> _DenseCandidate:
    if order:
        qubits = tuple(qubits[index] for index in order)
        gate_names = tuple(gate_names[index] for index in order)
    lowered_wires = []
    lowered_names = []
    previous = 0
    for start, end, wires in regions:
        lowered_wires.extend(qubits[previous:start])
        lowered_names.extend(gate_names[previous:start])
        lowered_wires.append(wires)
        lowered_names.append(PRECOMPOSED_GATE)
        previous = end
    lowered_wires.extend(qubits[previous:])
    lowered_names.extend(gate_names[previous:])
    schedule = _select_matrix_schedule(
        tuple(lowered_wires),
        tuple(lowered_names),
        n_qubits=n_qubits,
        cuda=True,
        gradients=False,
        device=device,
    )
    return _DenseCandidate(
        kind="matmul" if dense_matmul else "precomposed",
        schedule_us=_calibrated_schedule_us(
            schedule, n_qubits, costs, dense_matmul=dense_matmul
        ),
        preparation_us=_DENSE_REGION_SETUP_US_PER_GATE
        * sum(end - start for start, end, _ in regions),
        startup_us=_DENSE_MATMUL_FIRST_US if dense_matmul else 0,
        execution=_DenseExecution(regions, matmul=dense_matmul, order=order),
    )


@lru_cache(maxsize=16)
def _estimate_dense_candidates(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    device: torch.device,
    regions: tuple[_DenseRegion, ...],
    warm_tile_widths: frozenset[int],
    costs: CudaLaunchCosts,
) -> tuple[_DenseCandidate, ...]:
    baseline = _select_matrix_schedule(
        qubits, gate_names, n_qubits=n_qubits, cuda=True, gradients=False, device=device
    )
    ordered_names = (
        tuple(gate_names[index] for index in baseline.order)
        if baseline.order
        else gate_names
    )
    candidates = [
        _DenseCandidate("ordinary", _calibrated_schedule_us(baseline, n_qubits, costs))
    ]
    tiled = _automatic_tile_schedule(
        baseline.steps,
        baseline.qubits,
        ordered_names,
        n_qubits,
        costs,
        warm_tile_widths,
        frozenset({2, 3}) - warm_tile_widths,
    )
    if tiled is not None:
        tiled_names = (
            tuple(ordered_names[index] for index in tiled.order)
            if tiled.order
            else ordered_names
        )
        tiled_us = _calibrated_schedule_us(tiled, n_qubits, costs, tiled_names)
        candidates.append(
            _DenseCandidate(
                "tile",
                tiled_us,
                tile_widths=_tile_widths(tiled),
            )
        )
    layouts = [_DenseExecution(regions)] if regions else []
    dependent = _dependency_dense_execution(qubits, gate_names)
    if dependent is not None and dependent not in layouts:
        layouts.append(dependent)
    for layout in layouts:
        candidates.append(
            _estimate_precomposed_candidate(
                qubits,
                gate_names,
                n_qubits,
                device,
                layout.regions,
                costs,
                order=layout.order,
            )
        )
        contiguous = tuple(
            region
            for region in layout.regions
            if region[2] == tuple(range(n_qubits - len(region[2]), n_qubits))
        )
        if costs.dense_matmul and contiguous and layout.widths - warm_tile_widths:
            candidates.append(
                _estimate_precomposed_candidate(
                    qubits,
                    gate_names,
                    n_qubits,
                    device,
                    contiguous,
                    costs,
                    dense_matmul=True,
                    order=layout.order,
                )
            )
    return tuple(candidates)


@lru_cache(maxsize=16)
def _dense_cache_scenarios(
    estimates: tuple[_DenseCandidate, ...],
    cold_widths: frozenset[int],
    launch_margin_us: float,
) -> tuple[frozenset[int], Mapping[frozenset[int], _DenseDecision]]:
    """Resolve at most four cache states without repeating schedule estimation."""
    ordinary = estimates[0]
    decisions: dict[frozenset[int], _DenseDecision] = {}
    for size in range(len(cold_widths) + 1):
        for widths in combinations(sorted(cold_widths), size):
            disk = frozenset(widths)
            candidates = [ordinary]
            baseline = ordinary
            for candidate in estimates[1:]:
                if candidate.kind == "tile":
                    startup = sum(
                        _RUNTIME_TILE_DISK_LOAD_US
                        if width in disk
                        else _RUNTIME_TILE_COLD_US
                        for width in candidate.tile_widths & cold_widths
                    )
                    tile = replace(candidate, startup_us=startup)
                    if ordinary.total_us - tile.total_us >= max(
                        launch_margin_us, 0.05 * ordinary.total_us
                    ):
                        baseline = tile
                        candidates.append(tile)
                    continue
                execution = candidate.execution
                assert execution is not None
                missing = execution.widths & cold_widths
                if candidate.kind == "precomposed":
                    startup = sum(
                        _DENSE_REGION_DISK_LOAD_US
                        if width in disk
                        else _DENSE_REGION_COLD_US[width]
                        for width in missing
                    )
                    candidates.append(replace(candidate, startup_us=startup))
                elif missing - disk:
                    candidates.append(candidate)
            margin = max(launch_margin_us, 0.05 * baseline.total_us)
            fastest = min(
                (
                    candidate
                    for candidate in candidates
                    if candidate.execution is not None
                ),
                key=lambda candidate: candidate.total_us,
            )
            accept = baseline.total_us - fastest.total_us >= margin
            decisions[disk] = _DenseDecision(
                tuple(candidates),
                fastest if accept else baseline,
                baseline,
                margin,
                "estimated_gain" if accept else "gain_below_margin",
            )

    # An unknown width matters only when toggling that bit can change the
    # execution. Consider mixed cache states as well as both extremes.
    probe = frozenset(
        width
        for width in cold_widths
        if any(
            decision.selected.execution != decisions[disk | {width}].selected.execution
            for disk, decision in decisions.items()
            if width not in disk
        )
    )
    return probe, MappingProxyType(decisions)


def select_precomposed_regions(
    instructions: tuple[Instruction, ...], n_qubits: int, device: torch.device
) -> _DenseExecution | None:
    if not _MIN_DENSE_WORD_GATES <= len(instructions) <= _MAX_GATES_FOR_DIAGONAL_SEARCH:
        return None
    costs = cuda_launch_costs(device, n_qubits)
    if (
        costs is None
        or not costs.dense_regions
        or not all(_can_precompose(item) for item in instructions)
    ):
        return None
    qubits = tuple(item.wires for item in instructions)
    names = tuple(item.name for item in instructions)
    regions = dense_region_layout(qubits, names)
    if not regions and _dependency_dense_execution(qubits, names) is None:
        return None
    warm_widths = frozenset(
        width for width in (2, 3) if (device, width) in _launched_runtime_tiles
    )
    estimates = _estimate_dense_candidates(
        qubits, names, n_qubits, device, regions, warm_widths, costs
    )
    widths = frozenset(width for candidate in estimates for width in candidate.widths)
    probe, decisions = _dense_cache_scenarios(
        estimates,
        widths - warm_widths,
        2 * costs.matrix_1q[0],
    )
    disk_widths = frozenset()
    if probe:
        from ..kernels.triton.statevector.amplitude_tile import (
            runtime_tile_has_reusable_binary,
        )

        disk_widths = frozenset(
            width
            for width in sorted(probe)
            if runtime_tile_has_reusable_binary(device, width)
        )
    return decisions[disk_widths].selected.execution


def _launch_dense_region(
    state: torch.Tensor, matrix: torch.Tensor, wires: tuple[int, ...]
) -> torch.Tensor:
    from ..kernels.triton.statevector.amplitude_tile import launch_dense_region

    with torch.accelerator.device_index(state.device.index):
        result = launch_dense_region(state, matrix, wires)
    _launched_runtime_tiles.add((state.device, len(wires)))
    return result


def _launch_dense_matmul(state: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a small matrix on the contiguous low bits of the state index."""
    dim = matrix.shape[0]
    return torch.mm(state.view(-1, dim), matrix.T).view_as(state)


def evolve_matrix_program(
    matrices: tuple[torch.Tensor, ...],
    *,
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    device: str,
    gate_names: tuple[str, ...] = (),
    capturing: bool = False,
    tile_fusion: bool | None = None,
    dependency_tiles: bool = False,
    runtime_tile_gates: bool = False,
    initial_product: ProductPrefix | None = None,
    dense_matmul: bool = False,
) -> torch.Tensor:
    if len(matrices) != len(qubits):
        raise ValueError("Triton matrix and qubit counts must match")
    if initial_product is None:
        state = torch.zeros((1, 2**n_qubits), dtype=torch.complex64, device=device)
        state[0, :1].fill_(1)
    else:
        state = materialize_product_prefix(initial_product, n_qubits, device)
    needs_gradients = torch.is_grad_enabled() and any(
        matrix.requires_grad for matrix in matrices
    )
    can_tile = (
        state.is_cuda and 3 <= n_qubits <= 30 and not (needs_gradients or capturing)
    )
    auto_costs = (
        cuda_launch_costs(state.device, n_qubits)
        if tile_fusion is None
        and can_tile
        and 12 <= len(qubits) <= _MAX_GATES_FOR_DIAGONAL_SEARCH
        else None
    )
    if not _TWO_QUBIT_DIAGONALS.isdisjoint(gate_names) and _can_fuse_diagonal(
        n_qubits, cuda=state.is_cuda, gradients=needs_gradients, capturing=capturing
    ):
        schedule = _select_matrix_schedule(
            qubits,
            gate_names,
            n_qubits=n_qubits,
            cuda=True,
            gradients=False,
            device=state.device,
        )
        matrices = tuple(matrices[index] for index in schedule.order)
        if tile_fusion or auto_costs is not None:
            gate_names = tuple(gate_names[index] for index in schedule.order)
        qubits = schedule.qubits
        steps = iter(schedule.steps)
    else:
        steps = _matrix_program_steps(
            qubits,
            gate_names,
            n_qubits=n_qubits,
            cuda=state.is_cuda,
            gradients=needs_gradients,
            capturing=capturing,
        )
    if can_tile and (tile_fusion or auto_costs is not None):
        if not gate_names:
            gate_names = ("",) * len(qubits)
        baseline_steps = tuple(steps)
        tiled = None
        if auto_costs is not None:
            tiled = _select_runtime_tiles(
                baseline_steps, qubits, gate_names, n_qubits, state.device, auto_costs
            )
            runtime_tile_gates = tiled is not None
        elif dependency_tiles:
            tiled = _dependency_tile_schedule(
                baseline_steps, qubits, gate_names, n_qubits
            )
        elif tile_fusion:
            baseline_steps = tuple(_tile_matrix_steps(baseline_steps, qubits))
        steps = iter(tiled.steps if tiled is not None else baseline_steps)
        if tiled is not None and tiled.order:
            matrices = tuple(matrices[index] for index in tiled.order)
            gate_names = tuple(gate_names[index] for index in tiled.order)
            qubits = tiled.qubits
    record_tile_launches = runtime_tile_gates and (
        auto_costs is not None or cuda_launch_costs(state.device, n_qubits) is not None
    )
    apply_matrix = cast(Callable[..., torch.Tensor], _ApplyMatrix.apply)
    for kind, start, end in steps:
        if kind == "dense_region":
            if dense_matmul:
                state = _launch_dense_matmul(state, matrices[start])
            else:
                state = _launch_dense_region(state, matrices[start], qubits[start])
        elif kind == "amplitude_tile":
            from ..kernels.triton.statevector.amplitude_tile import (
                launch_amplitude_tile,
            )

            with torch.accelerator.device_index(state.device.index):
                state = launch_amplitude_tile(
                    state,
                    matrices[start:end],
                    qubits[start:end],
                    gate_names[start:end],
                    runtime_gates=runtime_tile_gates,
                )
            if record_tile_launches and all(
                matrix.dtype == state.dtype for matrix in matrices[start:end]
            ):
                width = len(
                    {wire for operands in qubits[start:end] for wire in operands}
                )
                _launched_runtime_tiles.add((state.device, width))
        elif kind == "rz_cx_ry_cx":
            control, target = qubits[start + 1]
            state = _launch_rz_cx_ry_cx(
                state,
                matrices[start],
                matrices[start + 2],
                qubits[start][0],
                control,
                target,
            )
        elif kind == "cx_region":
            with torch.accelerator.device_index(state.device.index):
                state = _launch_cx_region(state, qubits[start:end], n_qubits)
        elif kind == "diagonal_region":
            state = _launch_diagonal_region(
                state, matrices[start:end], qubits[start:end]
            )
        elif kind == "single_qubit_region":
            region: dict[tuple[int, ...], torch.Tensor] = {}
            for gate_qubits, matrix in zip(
                qubits[start:end], matrices[start:end], strict=True
            ):
                if gate_qubits in region:
                    matrix = matrix @ region[gate_qubits]
                region[gate_qubits] = matrix
            for launch_qubits in _single_qubit_launches(
                tuple(region), n_qubits, needs_gradients
            ):
                if len(launch_qubits) == 1:
                    state = apply_matrix(state, region[launch_qubits], launch_qubits)
                else:
                    first, second = launch_qubits
                    state = _launch_two_local_matrices(
                        state, region[(first,)], region[(second,)], first, second
                    )
        else:
            state = apply_matrix(state, matrices[start], qubits[start])
    return state
