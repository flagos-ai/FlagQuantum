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

from .triton_cost import CudaLaunchCosts, cuda_launch_costs, cuda_wide_matrix_costs
from .triton_dense import (
    _PREPARED_DENSE_MATRIX_CACHE_SIZE,
    PRECOMPOSED_GATE,
    _can_precompose,
    _DenseRegion,
    dense_region_layout,
)
from .triton_product import (
    ProductPrefix,
    _WideBasisPartition,
    independent_prefix,
    materialize_product_prefix,
    materialize_wide_basis_prefix,
    try_finish_indexed_product,
    wide_basis_partition,
)

_RZ_CX_RY_CX = ("rz", "cx", "ry", "cx")
# Below this size, a device-side 2x2 product may cost more than a state pass.
_MIN_CUDA_QUBITS_FOR_MATRIX_FUSION = 22
_MIN_CUDA_QUBITS_FOR_CX_FUSION = 24
# Interleaved real and imaginary output indices must fit in signed int32.
_MAX_CUDA_QUBITS_FOR_CX_FUSION = 30
# The cataloged kernel unrolls the index permutation.
_MAX_CX_GATES_PER_KERNEL = 8
_TWO_QUBIT_DIAGONALS = frozenset({"cz", "rzz", "cphase"})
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
_MIN_AUTO_TILE_GATES = 12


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
    shares_two_wire_matrix: bool = False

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
    "factor_pair",
    "factor_triple",
    "factor_quad",
    "staggered",
]
_MatrixApplication = Callable[
    [torch.Tensor, torch.Tensor, tuple[int, ...]], torch.Tensor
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


def prepare_small_matrix_aot(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    device: torch.device,
) -> _MatrixApplication | None:
    """Resolve a complete short matrix schedule before bypassing the JIT launcher."""
    if not (
        device.type == "cuda"
        and 0 < n_qubits < _MIN_CUDA_QUBITS_FOR_MATRIX_FUSION
        and 0 < len(qubits) < _MIN_AUTO_TILE_GATES
    ):
        return None
    widths = {len(wires) for wires in qubits}
    if not widths <= {1, 2} or any(
        kind != "matrix"
        for kind, _, _ in _matrix_program_steps(
            qubits, gate_names, n_qubits=n_qubits, cuda=True, gradients=False
        )
    ):
        return None

    from ..kernels.triton.statevector.runtime_tile_aot import (
        launch_small_matrix_aot,
        small_matrix_aot_functions,
    )

    functions = small_matrix_aot_functions(device, tuple(sorted(widths)))
    if functions is None:
        return None

    def apply(
        state: torch.Tensor, matrix: torch.Tensor, wires: tuple[int, ...]
    ) -> torch.Tensor:
        output = torch.empty_like(state)
        bits = tuple(n_qubits - wire - 1 for wire in wires)
        launch_small_matrix_aot(
            functions[len(wires)],
            state,
            matrix.resolve_conj().resolve_neg().contiguous(),
            output,
            bits,
        )
        return output

    return apply


@dataclass(frozen=True)
class _MatrixSchedule:
    order: tuple[int, ...]
    qubits: tuple[tuple[int, ...], ...]
    steps: tuple[tuple[_MatrixStep, int, int], ...]
    scans: float


def _factor_pair_us(
    first: tuple[int, ...],
    second: tuple[int, ...],
    n_qubits: int,
    costs: CudaLaunchCosts,
) -> float | None:
    operands = (first, second)
    factor = _factor_layout_us(operands, n_qubits, costs.factor_pair)
    if factor is None:
        return None
    separate = sum(_factor_single_us(pair, n_qubits, costs) for pair in operands)
    return factor if factor < 0.95 * separate else None


def _factor_layout_us(
    operands: tuple[tuple[int, ...], ...],
    n_qubits: int,
    timings: tuple[float, ...],
) -> float | None:
    wires = {wire for pair in operands for wire in pair}
    if any(len(pair) != 2 for pair in operands) or len(wires) != 2 * len(operands):
        return None
    # Consecutive active low bits spread stores across more memory sectors.
    low = 0
    while n_qubits - 1 - low in wires:
        low += 1
    if len(operands) == 4:
        low = sum(wire >= n_qubits - 3 for wire in wires)
    return timings[low] if low < len(timings) else None


def _factor_single_us(
    wires: tuple[int, ...], n_qubits: int, costs: CudaLaunchCosts
) -> float:
    return costs.matrix_2q[sum(wire >= n_qubits - 3 for wire in wires)]


def _factor_pair_steps(
    steps: Iterator[tuple[_MatrixStep, int, int]],
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    costs: CudaLaunchCosts,
) -> Iterator[tuple[_MatrixStep, int, int]]:
    pending = next(steps, None)
    for step in steps:
        if pending is None:
            pending = step
            continue
        kind, start, stop = pending
        next_kind, next_start, next_stop = step
        if (
            kind == next_kind == "dense_region"
            and stop == next_start
            and _factor_pair_us(qubits[start], qubits[next_start], n_qubits, costs)
            is not None
        ):
            yield "factor_pair", start, next_stop
            pending = None
        else:
            yield pending
            pending = step
    if pending is not None:
        yield pending


def _factor_steps(
    steps: Iterator[tuple[_MatrixStep, int, int]],
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    costs: CudaLaunchCosts,
    *,
    factor_quads: bool = False,
) -> Iterator[tuple[_MatrixStep, int, int]]:
    """Choose adjacent, disjoint two-wire regions with the highest total savings."""
    widths = ((2, costs.factor_pair), (3, costs.factor_triple))
    if factor_quads and costs.factor_quad:
        widths += ((4, costs.factor_quad),)
    kinds: tuple[_MatrixStep, ...] = ("factor_pair", "factor_triple", "factor_quad")
    sequence = tuple(steps)
    saving = [0.0] * (len(sequence) + 1)
    counts = [1] * len(sequence)
    for i in range(len(sequence) - 1, -1, -1):
        saving[i] = saving[i + 1]
        for count, timings in widths:
            window = sequence[i : i + count]
            if len(window) != count or any(
                kind != "dense_region" for kind, _, _ in window
            ):
                continue
            start = window[0][1]
            if window[-1][2] != start + count:
                continue
            operands = qubits[start : start + count]
            factor = _factor_layout_us(operands, n_qubits, timings)
            if factor is None:
                continue
            separate = sum(
                _factor_single_us(wires, n_qubits, costs) for wires in operands
            )
            gain = separate - factor
            if gain >= 0.05 * separate and gain + saving[i + count] > saving[i]:
                saving[i] = gain + saving[i + count]
                counts[i] = count
    i = 0
    while i < len(sequence):
        count = counts[i]
        if count == 1:
            yield sequence[i]
        else:
            yield kinds[count - 2], sequence[i][1], sequence[i + count - 1][2]
        i += count


def _wide_basis_prefix_length(
    steps: tuple[tuple[_MatrixStep, int, int], ...],
    qubits: tuple[tuple[int, ...], ...],
    *,
    disjoint: bool = True,
) -> int:
    active: set[int] = set()
    length = 0
    for kind, start, stop in steps:
        wires = qubits[start]
        if (
            kind != "dense_region"
            or stop != start + 1
            or len(wires) != 2
            or (disjoint and not active.isdisjoint(wires))
        ):
            break
        active.update(wires)
        length += 1
    return length


def _staggered_order(qubits, names, start, n_qubits, offset, limit, reverse):
    """Group adjacent pairs and their interior successors across two layers."""

    def run(i):
        end = i
        while end < len(names) and names[end] == PRECOMPOSED_GATE:
            pair = qubits[end]
            if (
                len(pair) != 2
                or pair[1] != pair[0] + 1
                or (end > i and pair[0] != qubits[end - 1][1] + 1)
            ):
                break
            end += 1
        return end

    order = list(range(start))
    tiles = set()
    while start < len(names):
        mid = run(start)
        if mid == start:
            order.extend(range(start, len(names)))
            break
        end = run(mid)
        if (
            mid - start < 4
            or end - mid < 3
            or abs(qubits[start][0] - qubits[mid][0]) != 1
        ):
            order.extend(range(start, mid))
            start = mid
            continue
        skip = int(qubits[start][0] > qubits[mid][0])
        used = set()
        for i in range(start + offset, min(mid - 3, start + offset + 4 * limit), 4):
            j = mid + skip + i - start
            if j + 3 > end or qubits[i + 3][1] >= n_qubits - 2:
                break
            tiles.add(len(order))
            indices = (*range(i, i + 4), *range(j, j + 3))
            order.extend(indices)
            used.update(indices)
        for begin, stop in ((start, mid), (mid, end)):
            indices = range(begin, stop)
            order.extend(
                k for k in (reversed(indices) if reverse else indices) if k not in used
            )
        start = end
    return tuple(order), frozenset(tiles)


@lru_cache(maxsize=16)
def _choose_staggered(qubits, names, prefix, n, costs, original):
    """Compare cross-layer tiles and the remaining factor launches as a unit."""
    # Warm H800 measurements for an aligned eight-wire window. Avoid the two
    # lowest address bits where the extra memory transactions erase the gain.
    tile_us = costs.staggered_us

    def price(layout, steps):
        other = tuple(step for step in steps if step[0] != "staggered")
        return tile_us * (len(steps) - len(other)) + _calibrated_schedule_us(
            _MatrixSchedule((), layout, other, 0), n, costs
        )

    best = (), original
    if any(
        k
        not in {
            "dense_region",
            "factor_pair",
            "factor_triple",
            "factor_quad",
            "single_qubit_region",
        }
        for k, _, _ in original
    ):
        return best
    if any(len(q) not in (1, 2) for q in qubits[prefix:]) or any(
        k == "single_qubit_region" and end - start > 2 for k, start, end in original
    ):
        return best
    minimum = price(qubits, original)
    # At most three non-overlapping eight-wire windows per layer at 28-30 wires.
    for offset in (0, 1):
        for limit in (1, 2, 3):
            for reverse in (False, True):
                order, tiles = _staggered_order(
                    qubits, names, prefix, n, offset, limit, reverse
                )
                if not tiles:
                    continue
                layout = tuple(qubits[i] for i in order)
                residual = []
                i = prefix
                while i < len(names):
                    if i in tiles:
                        residual.append(("staggered", i, i + 7))
                        i += 7
                    elif names[order[i]] == PRECOMPOSED_GATE:
                        residual.append(("dense_region", i, i + 1))
                        i += 1
                    else:
                        residual.append(("single_qubit_region", i, i + 1))
                        i += 1
                steps = tuple(
                    _factor_steps(iter(residual), layout, n, costs, factor_quads=True)
                )
                estimate = price(layout, steps)
                if estimate < minimum:
                    best = order, steps
                    minimum = estimate
    return best


def prepare_wide_factor_aot(
    qubits: tuple[tuple[int, ...], ...],
    names: tuple[str, ...],
    n_qubits: int,
    device: torch.device,
    *,
    factor_triples: bool = False,
    basis_matrices: Callable[[int], tuple[torch.Tensor, ...]] | None = None,
) -> Callable[[tuple[torch.Tensor, ...]], torch.Tensor] | None:
    """Resolve all variants of a wide factor schedule before launch."""
    costs = cuda_wide_matrix_costs(device, n_qubits)
    if costs is None or not costs.factor_pair or not qubits:
        return None

    from ..kernels.triton.statevector.runtime_tile_aot import (
        WideArtifactKind,
        indexed_product_aot_function,
        launch_wide_matrix_aot,
        wide_matrix_aot_functions,
    )

    steps = tuple(
        _matrix_program_steps(
            qubits, names, n_qubits=n_qubits, cuda=True, gradients=False
        )
    )

    def resolve(
        schedule: Iterator[tuple[_MatrixStep, int, int]],
        *,
        prefix_length: int = 0,
        prefix_function: int | None = None,
        partition: _WideBasisPartition | None = None,
        allow_staggered: bool = True,
        table_order: tuple[int, ...] = (),
    ) -> Callable[[tuple[torch.Tensor, ...]], torch.Tensor] | None:
        ordered: list[tuple[WideArtifactKind, int, int, tuple[int, ...]]] = []
        reordered: tuple[int, ...] = ()
        original = ()
        layout = qubits
        # Only leading two-wire dense steps are permuted, so names and step
        # offsets stay valid. Staggered tiles only reorder the remaining suffix.
        if table_order:
            layout = tuple(qubits[i] for i in table_order) + qubits[len(table_order) :]
        if allow_staggered and prefix_length and costs.staggered_us > 0:
            original = tuple(schedule)
            reordered, planned = _choose_staggered(
                layout, names, prefix_length, n_qubits, costs, original
            )
            if reordered:
                layout = tuple(layout[index] for index in reordered)
            schedule = iter(planned)
        for step, start, stop in schedule:
            bits = tuple(
                n_qubits - 1 - wire for wires in layout[start:stop] for wire in wires
            )
            kind: WideArtifactKind
            if step == "staggered":
                kind = "staggered"
                bits = (bits[7],)
            elif step == "factor_pair":
                kind = "factor-pair"
            elif step == "factor_triple":
                kind = "factor-triple"
            elif step == "factor_quad":
                kind = "factor-quad"
            elif step == "single_qubit_region" and stop - start <= 2:
                kind = "wide-matrix1" if n_qubits > 30 else "matrix1"
                ordered.extend(
                    (kind, offset, offset + 1, (bit,))
                    for offset, bit in enumerate(bits, start=start)
                )
                continue
            elif step != "dense_region" or len(bits) != 2:
                return None
            elif min(bits) >= 3:
                kind = "grouped-matrix"
            else:
                kind = "wide-matrix2" if n_qubits > 30 else "matrix2"
            ordered.append((kind, start, stop, bits))
        kinds = tuple(dict.fromkeys(kind for kind, *_ in ordered))
        functions = wide_matrix_aot_functions(device, kinds) if kinds else {}
        if functions is None:
            if reordered:
                return resolve(
                    iter(original),
                    prefix_length=prefix_length,
                    prefix_function=prefix_function,
                    partition=partition,
                    allow_staggered=False,
                    table_order=table_order,
                )
            return None

        def execute(matrices: tuple[torch.Tensor, ...]) -> torch.Tensor:
            if prefix_function is None or basis_matrices is None:
                state = torch.zeros(
                    (1, 1 << n_qubits), dtype=torch.complex64, device=device
                )
                state[0, :1].fill_(1)
            else:
                if table_order:
                    leading = basis_matrices(len(table_order))
                    host = tuple(leading[i] for i in table_order[:prefix_length])
                    matrices = (
                        tuple(matrices[i] for i in table_order)
                        + matrices[len(table_order) :]
                    )
                else:
                    host = basis_matrices(prefix_length)
                state = materialize_wide_basis_prefix(
                    prefix_function,
                    host,
                    layout[:prefix_length],
                    n_qubits,
                    device,
                    partition=partition,
                )
            if reordered:
                matrices = tuple(matrices[i] for i in reordered)
            for kind, start, stop, bits in ordered:
                operands = matrices[start:stop]
                if kind == "staggered":
                    operands = (torch.stack(operands),)
                state = launch_wide_matrix_aot(
                    functions[kind], kind, state, operands, bits
                )
            return state

        return execute

    # At least two factor passes are replaced by a single product materialization.
    if basis_matrices is not None:
        prefix_length = _wide_basis_prefix_length(steps, qubits)
        partition = None
        if prefix_length < 8:
            dense_length = _wide_basis_prefix_length(steps, qubits, disjoint=False)
            partition = wide_basis_partition(qubits[:dense_length], n_qubits)
            if partition is not None:
                prefix_length = partition.length
        if prefix_length >= 8:
            prefix_function = indexed_product_aot_function(device, wide=True)
            if prefix_function is not None:
                if costs.independent_tables:
                    length = _wide_basis_prefix_length(steps, qubits, disjoint=False)
                    cut = independent_prefix(qubits[:length], n_qubits, prefix_length)
                    if cut is not None:
                        order, tables = cut
                        layout = tuple(qubits[i] for i in order) + qubits[length:]
                        packed = _factor_steps(
                            iter(steps[tables.length :]),
                            layout,
                            n_qubits,
                            costs,
                            factor_quads=True,
                        )
                        early = resolve(
                            packed,
                            prefix_length=tables.length,
                            prefix_function=prefix_function,
                            partition=tables,
                            table_order=order,
                        )
                        if early is not None:
                            return early
                suffix = _factor_steps(
                    iter(steps[prefix_length:]),
                    qubits,
                    n_qubits,
                    costs,
                    factor_quads=True,
                )
                combined = resolve(
                    suffix,
                    prefix_length=prefix_length,
                    prefix_function=prefix_function,
                    partition=partition,
                )
                if combined is not None:
                    return combined

    schedule = tuple(
        _factor_steps(iter(steps), qubits, n_qubits, costs, factor_quads=True)
    )
    optimized = resolve(iter(schedule))
    if optimized is None and any(kind == "factor_quad" for kind, _, _ in schedule):
        optimized = resolve(_factor_steps(iter(steps), qubits, n_qubits, costs))
    if optimized is not None or factor_triples:
        return optimized
    # Preserve the four-wire AOT first execution for older bundles.
    return resolve(_factor_pair_steps(iter(steps), qubits, n_qubits, costs))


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
            if dense_matmul:
                total += costs.dense_matmul[width - 2]
            elif width == 2:
                total += costs.matrix_2q[low_bits(wires)]
            else:
                total += costs.dense_regions[width - 2][low_bits(wires)]
        elif kind == "factor_pair":
            factor = _factor_pair_us(
                schedule.qubits[start], schedule.qubits[start + 1], n_qubits, costs
            )
            assert factor is not None
            total += factor
        elif kind in {"factor_triple", "factor_quad"}:
            timings = (
                costs.factor_quad if kind == "factor_quad" else costs.factor_triple
            )
            factor = _factor_layout_us(schedule.qubits[start:end], n_qubits, timings)
            assert factor is not None
            total += factor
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
        elif kind == "diagonal_region" and costs.diagonal_region:
            total += costs.diagonal_region[end - start - 2]
        elif kind == "cx_region" and costs.cx_region:
            total += costs.cx_region[end - start - 2]
        elif kind == "rz_cx_ry_cx" and costs.rz_cx_ry_cx:
            total += costs.rz_cx_ry_cx[low_bits(schedule.qubits[start + 1])]
        elif kind == "matrix":
            wires = schedule.qubits[start]
            timings = costs.matrix_1q if len(wires) == 1 else costs.matrix_2q
            total += timings[low_bits(wires)]
        else:
            total += min(costs.matrix_1q)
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
def _pair_local_dense_execution(
    qubits: tuple[tuple[int, ...], ...],
) -> _DenseExecution | None:
    """Fold unary predecessors on both operands into a two-wire gate."""
    pending: dict[int, list[int]] = {}
    order: list[int] = []
    regions: list[_DenseRegion] = []
    for index, wires in enumerate(qubits):
        if len(wires) == 1:
            pending.setdefault(wires[0], []).append(index)
            continue
        start = len(order)
        matched = len(wires) == 2 and all(wire in pending for wire in wires)
        order.extend(sorted(i for wire in wires for i in pending.pop(wire, ())))
        order.append(index)
        if matched:
            regions.append((start, len(order), tuple(sorted(wires))))
    if not regions:
        return None
    order.extend(sorted(i for word in pending.values() for i in word))
    return _DenseExecution(tuple(regions), order=tuple(order))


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

    words = tuple(
        _dependency_words(qubits, gate_names, _TILE_DEPENDENCY_WINDOW, accept)
    )
    if not any(active for _, active in words):
        return None

    # A word rejected by the forward search may fit a later region. Move the
    # single gate only to the first word that touches any of its operands.
    next_touch: dict[int, int] = {}
    prefixes: dict[int, list[int]] = {}
    absorbed: set[int] = set()
    for position in range(len(words) - 1, -1, -1):
        word, active = words[position]
        operands = active or qubits[word[0]]
        destination = position
        if not active and gate_names[word[0]] != PRECOMPOSED_GATE:
            following = min(
                (next_touch.get(wire, len(words)) for wire in operands),
                default=len(words),
            )
            if following < len(words):
                target, target_wires = words[following]
                if (
                    target[0] - word[0] < _TILE_DEPENDENCY_WINDOW
                    and set(operands).issubset(target_wires)
                    and len(target) + len(prefixes.get(following, ()))
                    < _TILE_DEPENDENCY_WINDOW
                ):
                    prefixes.setdefault(following, []).append(word[0])
                    absorbed.add(position)
                    destination = following
        for wire in operands:
            next_touch[wire] = destination

    order: list[int] = []
    regions: list[_DenseRegion] = []
    for position, (word, active) in enumerate(words):
        if position in absorbed:
            continue
        start = len(order)
        order.extend(reversed(prefixes.get(position, ())))
        order.extend(word)
        if active:
            regions.append((start, len(order), active))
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


def _lower_dense_regions(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    regions: tuple[_DenseRegion, ...],
    order: tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[str, ...]]:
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
    return tuple(lowered_wires), tuple(lowered_names)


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
    baseline_two_wire_layouts: frozenset[bool] = frozenset(),
    factor_triples: bool = False,
) -> _DenseCandidate:
    lowered_wires, lowered_names = _lower_dense_regions(
        qubits, gate_names, regions, order
    )
    schedule = _select_matrix_schedule(
        lowered_wires,
        lowered_names,
        n_qubits=n_qubits,
        cuda=True,
        gradients=False,
        device=device,
    )
    if costs.factor_pair and not dense_matmul:
        steps = iter(schedule.steps)
        if factor_triples:
            steps = _factor_steps(
                steps, schedule.qubits, n_qubits, costs, factor_quads=True
            )
        else:
            steps = _factor_pair_steps(steps, schedule.qubits, n_qubits, costs)
        paired_steps = tuple(steps)
        schedule = replace(
            schedule,
            steps=paired_steps,
            scans=_weighted_state_passes(
                paired_steps, schedule.qubits, n_qubits, False
            ),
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
        shares_two_wire_matrix=all(
            (max(wires) < n_qubits - 3) in baseline_two_wire_layouts
            for _, _, wires in regions
            if len(wires) == 2
        ),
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
    baseline_two_wire_layouts = _two_wire_matrix_layouts(baseline, n_qubits)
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
    paired = _pair_local_dense_execution(qubits)
    if paired is not None and paired not in layouts:
        layouts.append(paired)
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
                baseline_two_wire_layouts=baseline_two_wire_layouts,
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
    offline_dense_widths: frozenset[int] = frozenset(),
    replaying: bool = False,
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
                        if width in disk or width in offline_dense_widths
                        else _DENSE_REGION_COLD_US[width]
                        for width in missing
                        if width != 2
                        or not (candidate.shares_two_wire_matrix or replaying)
                    )
                    preparation = candidate.preparation_us
                    if (
                        replaying
                        and execution.widths == {2}
                        and len(execution.regions) <= _PREPARED_DENSE_MATRIX_CACHE_SIZE
                    ):
                        preparation = 0
                    candidates.append(
                        replace(
                            candidate, startup_us=startup, preparation_us=preparation
                        )
                    )
                elif missing - disk - offline_dense_widths:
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


def _two_wire_matrix_layouts(
    schedule: _MatrixSchedule, n_qubits: int
) -> frozenset[bool]:
    return frozenset(
        max(schedule.qubits[start]) < n_qubits - 3
        for kind, start, _ in schedule.steps
        if kind == "matrix" and len(schedule.qubits[start]) == 2
    )


@lru_cache(maxsize=16)
def _wide_pair_candidates(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    device: torch.device,
    costs: CudaLaunchCosts,
    replaying: bool,
) -> tuple[_DenseExecution | None, _DenseExecution | None]:
    paired = _pair_local_dense_execution(qubits)
    if paired is None:
        return None, None
    baseline = _select_matrix_schedule(
        qubits, gate_names, n_qubits=n_qubits, cuda=True, gradients=False, device=device
    )
    ordinary = _DenseCandidate(
        "ordinary", _calibrated_schedule_us(baseline, n_qubits, costs)
    )
    estimated = _estimate_precomposed_candidate(
        qubits,
        gate_names,
        n_qubits,
        device,
        paired.regions,
        costs,
        order=paired.order,
        baseline_two_wire_layouts=_two_wire_matrix_layouts(baseline, n_qubits),
        factor_triples=replaying,
    )
    _, decisions = _dense_cache_scenarios(
        (ordinary, estimated),
        frozenset({2}),
        2 * min(costs.matrix_1q),
        replaying=replaying,
    )
    return (
        decisions[frozenset()].selected.execution,
        decisions[frozenset({2})].selected.execution,
    )


def _estimate_wide_pair_schedule(
    qubits: tuple[tuple[int, ...], ...],
    gate_names: tuple[str, ...],
    n_qubits: int,
    device: torch.device,
    costs: CudaLaunchCosts,
    replaying: bool,
) -> _DenseExecution | None:
    # Cache only cost decisions. AOT availability depends on the live hooks
    # and bundle directory, which can change between runs of the same plan.
    cold, offline = _wide_pair_candidates(
        qubits, gate_names, n_qubits, device, costs, replaying
    )
    if cold is not None or replaying:
        return cold
    # Charge the disk load instead of JIT only for a complete offline schedule.
    if offline is None:
        return None
    wires, names = _lower_dense_regions(
        qubits, gate_names, offline.regions, offline.order
    )
    if prepare_wide_factor_aot(wires, names, n_qubits, device) is None:
        return None
    return offline


def select_precomposed_regions(
    instructions: tuple[Instruction, ...],
    n_qubits: int,
    device: torch.device,
    *,
    replaying: bool = False,
) -> _DenseExecution | None:
    if not _MIN_DENSE_WORD_GATES <= len(instructions) <= _MAX_GATES_FOR_DIAGONAL_SEARCH:
        return None
    costs = cuda_launch_costs(device, n_qubits)
    if (costs is None and cuda_wide_matrix_costs(device, n_qubits) is None) or not all(
        _can_precompose(item) for item in instructions
    ):
        return None
    qubits = tuple(item.wires for item in instructions)
    names = tuple(item.name for item in instructions)
    if costs is None:
        wide_costs = cuda_wide_matrix_costs(device, n_qubits)
        assert wide_costs is not None
        planned = _estimate_wide_pair_schedule(
            qubits, names, n_qubits, device, wide_costs, replaying
        )
        if planned is None:
            return None
        free, _ = torch.cuda.mem_get_info(device)
        reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        # The candidate uses the same two complex64 state buffers as ordinary gates.
        return planned if free + reusable >= 2 * (8 << n_qubits) else None
    if not costs.dense_regions:
        return None
    regions = dense_region_layout(qubits, names)
    if (
        not regions
        and _dependency_dense_execution(qubits, names) is None
        and _pair_local_dense_execution(qubits) is None
    ):
        return None
    warm_widths = frozenset(
        width for width in (2, 3) if (device, width) in _launched_runtime_tiles
    )
    from ..kernels.triton.statevector.runtime_tile_aot import small_matrix_aot_functions

    offline_two_wire = small_matrix_aot_functions(device, (2,)) is not None
    if not offline_two_wire and costs.jit_matrix_2q:
        costs = replace(costs, matrix_2q=costs.jit_matrix_2q)
    estimates = _estimate_dense_candidates(
        qubits, names, n_qubits, device, regions, warm_widths, costs
    )
    widths = frozenset(width for candidate in estimates for width in candidate.widths)
    offline_dense_widths = frozenset()
    if 2 in widths - warm_widths and offline_two_wire:
        offline_dense_widths |= {2}
    if 3 in widths - warm_widths:
        from ..kernels.triton.statevector.runtime_tile_aot import (
            runtime_tile_aot_function,
        )

        if runtime_tile_aot_function(device, 3, kind="dense") is not None:
            offline_dense_widths |= {3}
    probe, decisions = _dense_cache_scenarios(
        estimates,
        widths - warm_widths,
        2 * costs.matrix_1q[0],
        offline_dense_widths,
        replaying=replaying,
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
    state: torch.Tensor,
    matrix: torch.Tensor,
    wires: tuple[int, ...],
    *,
    allow_inplace: bool = False,
) -> torch.Tensor:
    from ..kernels.triton.statevector.amplitude_tile import (
        launch_shared_dense_region,
        try_launch_dense_tile_aot,
    )

    with torch.accelerator.device_index(state.device.index):
        if len(wires) == 2 and state.numel() > 1 << 27:
            return _launch(state, matrix, wires)
        if (
            len(wires) == 2
            and state.numel() <= 1 << 30
            and matrix.device == state.device
            and matrix.dtype == state.dtype == torch.complex64
            and matrix.is_contiguous()
            and not (matrix.is_conj() or matrix.is_neg())
        ):
            from ..kernels.triton.statevector.runtime_tile_aot import (
                launch_small_matrix_aot,
                small_matrix_aot_functions,
            )

            functions = small_matrix_aot_functions(state.device, (2,))
            if functions is not None:
                output = torch.empty_like(state)
                n_qubits = state.numel().bit_length() - 1
                bits = tuple(n_qubits - wire - 1 for wire in wires)
                launch_small_matrix_aot(functions[2], state, matrix, output, bits)
                return output
            return _launch(state, matrix, wires)
        offline = try_launch_dense_tile_aot(
            state, matrix, wires, allow_inplace=allow_inplace
        )
        if offline is not None:
            return offline
        result = launch_shared_dense_region(state, matrix, wires)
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
    offline_matrices: _MatrixApplication | None = None,
    inplace_dense_regions: bool = False,
    factor_triples: bool = False,
) -> torch.Tensor:
    if len(matrices) != len(qubits):
        raise ValueError("Triton matrix and qubit counts must match")
    needs_gradients = torch.is_grad_enabled() and any(
        matrix.requires_grad for matrix in matrices
    )
    allow_inplace = inplace_dense_regions and not (needs_gradients or capturing)
    if (
        allow_inplace
        and not dense_matmul
        and len(matrices) == 1
        and gate_names == (PRECOMPOSED_GATE,)
    ):
        finished = try_finish_indexed_product(
            initial_product, n_qubits, matrices[0], qubits[0]
        )
        if finished is not None:
            return finished
    if initial_product is None:
        state = torch.zeros((1, 2**n_qubits), dtype=torch.complex64, device=device)
        state[0, :1].fill_(1)
    else:
        state = materialize_product_prefix(initial_product, n_qubits, device)
    can_tile = (
        state.is_cuda and 3 <= n_qubits <= 30 and not (needs_gradients or capturing)
    )
    auto_costs = (
        cuda_launch_costs(state.device, n_qubits)
        if tile_fusion is None
        and can_tile
        and _MIN_AUTO_TILE_GATES <= len(qubits) <= _MAX_GATES_FOR_DIAGONAL_SEARCH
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
    apply_matrix = offline_matrices or cast(
        Callable[..., torch.Tensor], _ApplyMatrix.apply
    )
    if allow_inplace and not dense_matmul:
        wide_costs = cuda_wide_matrix_costs(state.device, n_qubits)
        if wide_costs is not None and wide_costs.factor_pair:
            if factor_triples:
                steps = _factor_steps(
                    steps, qubits, n_qubits, wide_costs, factor_quads=True
                )
            else:
                steps = _factor_pair_steps(steps, qubits, n_qubits, wide_costs)
    for kind, start, end in steps:
        if kind == "factor_quad":
            from ..kernels.triton.statevector.factor_quad import launch_factor_quad

            with torch.accelerator.device_index(state.device.index):
                state = launch_factor_quad(
                    state, matrices[start:end], qubits[start:end]
                )
        elif kind == "factor_triple":
            from ..kernels.triton.statevector.factor_triple import launch_factor_triple

            with torch.accelerator.device_index(state.device.index):
                state = launch_factor_triple(
                    state,
                    (matrices[start], matrices[start + 1], matrices[start + 2]),
                    (qubits[start], qubits[start + 1], qubits[start + 2]),
                )
        elif kind == "factor_pair":
            from ..kernels.triton.statevector.factor_pair import launch_factor_pair

            with torch.accelerator.device_index(state.device.index):
                state = launch_factor_pair(
                    state,
                    (matrices[start], matrices[start + 1]),
                    (qubits[start], qubits[start + 1]),
                )
        elif kind == "dense_region":
            if dense_matmul:
                state = _launch_dense_matmul(state, matrices[start])
            else:
                state = _launch_dense_region(
                    state, matrices[start], qubits[start], allow_inplace=allow_inplace
                )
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
