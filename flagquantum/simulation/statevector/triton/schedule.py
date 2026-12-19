"""Choose gate ordering and factor schedules for Triton matrix evolution."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.core.operators.schema import canonical_opcode

from .cost import CudaLaunchCosts, cuda_launch_costs, cuda_wide_matrix_costs
from .dense import PRECOMPOSED_GATE
from .product import (
    _WideBasisPartition,
    independent_prefix,
    materialize_wide_basis_prefix,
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
# Allow for materializing an uncached gate descriptor in addition to warm packing.
_RUNTIME_TILE_DESCRIPTOR_US = 30
_MIN_AUTO_TILE_GATES = 12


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
    # Interleaved complex64 offsets must fit the kernel's signed 32-bit index.
    if device.type != "cuda" or not 0 < n_qubits <= 30:
        return None
    if not 0 < len(qubits) < _MIN_AUTO_TILE_GATES:
        return None
    widths = {len(wires) for wires in qubits}
    if not widths <= {1, 2}:
        return None
    schedule = _matrix_schedule(
        qubits, gate_names, n_qubits=n_qubits, cuda=True, gradients=False
    )
    for kind, start, end in schedule.steps:
        if end != start + 1 or kind not in ("matrix", "single_qubit_region"):
            return None

    from ...kernels.triton.statevector.aot.launch import launch_small_matrix_aot
    from ...kernels.triton.statevector.runtime_tile_aot import (
        small_matrix_aot_functions,
    )

    functions = small_matrix_aot_functions(device, tuple(sorted(widths)))
    if functions is None:
        return None

    def apply(
        state: torch.Tensor, matrix: torch.Tensor, operands: tuple[int, ...]
    ) -> torch.Tensor:
        output = torch.empty_like(state)
        bits = tuple(n_qubits - wire - 1 for wire in operands)
        launch_small_matrix_aot(
            functions[len(operands)],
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
    qubits: tuple[int, ...], n_qubits: int, costs: CudaLaunchCosts
) -> float:
    return costs.matrix_2q[sum(wire >= n_qubits - 3 for wire in qubits)]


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
    """Choose adjacent, disjoint two-qubit regions with the highest total savings."""
    kinds: tuple[_MatrixStep, ...] = ("factor_pair", "factor_triple", "factor_quad")
    sequence = tuple(steps)
    masks = []
    for kind, start, stop in sequence:
        if kind == "dense_region" and stop == start + 1 and len(qubits[start]) == 2:
            a, b = qubits[start]
            masks.append((1 << (n_qubits - 1 - a)) | (1 << (n_qubits - 1 - b)))
        else:
            masks.append(0)
    counts = costs.factor_counts(
        masks, factor_quads, [start for _, start, _ in sequence]
    )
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


_Steps = tuple[tuple[_MatrixStep, int, int], ...]
_Qubits = tuple[tuple[int, ...], ...]


def _staggered_order(
    qubits: _Qubits,
    names: tuple[str, ...],
    start: int,
    n_qubits: int,
    offset: int,
    limit: int,
    reverse: bool,
) -> tuple[tuple[int, ...], frozenset[int]]:
    """Group adjacent pairs and their interior successors across two layers."""

    def run(i: int) -> int:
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
        used: set[int] = set()
        for i in range(start + offset, min(mid - 3, start + offset + 4 * limit), 4):
            j = mid + skip + i - start
            if j + 3 > end or qubits[i + 3][1] >= n_qubits - 2:
                break
            tiles.add(len(order))
            indices = (*range(i, i + 4), *range(j, j + 3))
            order.extend(indices)
            used.update(indices)
        for begin, stop in ((start, mid), (mid, end)):
            interval = range(begin, stop)
            order.extend(
                k
                for k in (reversed(interval) if reverse else interval)
                if k not in used
            )
        start = end
    return tuple(order), frozenset(tiles)


@lru_cache(maxsize=16)
def _choose_staggered(
    qubits: _Qubits,
    names: tuple[str, ...],
    prefix: int,
    n: int,
    costs: CudaLaunchCosts,
    original: _Steps,
) -> tuple[tuple[int, ...], _Steps]:
    """Compare cross-layer tiles and the remaining factor launches as a unit."""
    # Warm H800 measurements for an aligned eight-qubit window. Avoid the two
    # lowest address bits where the extra memory transactions erase the gain.
    tile_us = costs.staggered_us

    def price(layout: _Qubits, steps: _Steps) -> float:
        other = tuple(step for step in steps if step[0] != "staggered")
        return tile_us * (len(steps) - len(other)) + _calibrated_schedule_us(
            _MatrixSchedule((), layout, other, 0), n, costs
        )

    best: tuple[tuple[int, ...], _Steps] = (), original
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
    # At most three non-overlapping eight-qubit windows per layer at 28-30 qubits.
    for offset in (0, 1):
        for limit in (1, 2, 3):
            for reverse in (False, True):
                order, tiles = _staggered_order(
                    qubits, names, prefix, n, offset, limit, reverse
                )
                if not tiles:
                    continue
                layout = tuple(qubits[i] for i in order)
                residual: list[tuple[_MatrixStep, int, int]] = []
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

    from ...kernels.triton.statevector.aot.catalog import WideArtifactKind
    from ...kernels.triton.statevector.aot.launch import launch_wide_matrix_aot
    from ...kernels.triton.statevector.runtime_tile_aot import (
        indexed_product_aot_function,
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
        original: _Steps = ()
        layout = qubits
        # Only leading two-qubit dense steps are permuted, so names and step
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
    # Preserve the four-qubit AOT first execution for older bundles.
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
    def low_bits(qubits: tuple[int, ...]) -> int:
        return sum(wire >= n_qubits - 3 for wire in qubits)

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
    return matrix_ms + schedule.scans * max(0.004, (1 << n_qubits) * 16 / 1.2e9)
