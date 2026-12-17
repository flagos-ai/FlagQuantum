"""Compare dense and tiled execution plans including cold-start costs."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from types import MappingProxyType
from typing import Literal

import torch

from flagquantum.core.ir.circuit import Instruction

from . import schedule as triton_schedule
from .cost import (
    CudaLaunchCosts,
    available_state_bytes,
    cuda_launch_costs,
    cuda_wide_matrix_costs,
)
from .dense import (
    _PREPARED_DENSE_MATRIX_CACHE_SIZE,
    PRECOMPOSED_GATE,
    _can_precompose,
    _DenseRegion,
    dense_region_layout,
)
from .schedule import (
    _MAX_GATES_FOR_DIAGONAL_SEARCH,
    _calibrated_schedule_us,
    _factor_pair_steps,
    _factor_steps,
    _matrix_program_steps,
    _MatrixSchedule,
    _MatrixStep,
    _weighted_state_passes,
    prepare_wide_factor_aot,
)

_MAX_GATES_PER_TILE = 8
_MAX_ACTIVE_TILE_QUBITS = 3
_MIN_TILE_STATE_PASSES = 3
_TILE_DEPENDENCY_WINDOW = 64
_MIN_DENSE_WORD_GATES = 4
# The marginal first launch on A100 reached 569 ms for the shared three-qubit binary.
_RUNTIME_TILE_COLD_US = 600_000
# Incremental disk load once the common Triton CUDA startup is paid.
_RUNTIME_TILE_DISK_LOAD_US = 8_000
_launched_runtime_tiles: set[tuple[torch.device, int]] = set()
_DENSE_REGION_SETUP_US_PER_GATE = 24
# Dense and runtime gate words use the same width-specific CUDA binary.
_DENSE_REGION_DISK_LOAD_US = _RUNTIME_TILE_DISK_LOAD_US
# A three-qubit binary takes longer to compile than a two-qubit binary.
_DENSE_REGION_COLD_US = {2: 400_000, 3: 600_000}
# Reserve time for CUDA BLAS initialization even on subsequent selections.
_DENSE_MATMUL_FIRST_US = 50_000


def record_tile_launch(device: torch.device, width: int) -> None:
    """Mark the shared binary warm only after a successful launch."""
    _launched_runtime_tiles.add((device, width))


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
    """Grow connected words across gates on disjoint qubits within a fixed window."""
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
                    # A later gate can cross skipped gates only on disjoint qubits.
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
    """Fold unary predecessors on both operands into a two-qubit gate."""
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

    from ...kernels.triton.statevector.tiles.amplitude import (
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
    lowered_wires: list[tuple[int, ...]] = []
    lowered_names: list[str] = []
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
    baseline_two_qubit_layouts: frozenset[bool] = frozenset(),
    factor_triples: bool = False,
) -> _DenseCandidate:
    lowered_wires, lowered_names = _lower_dense_regions(
        qubits, gate_names, regions, order
    )
    schedule = triton_schedule._select_matrix_schedule(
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
            (max(wires) < n_qubits - 3) in baseline_two_qubit_layouts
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
    baseline = triton_schedule._select_matrix_schedule(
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
    baseline_two_qubit_layouts = _two_wire_matrix_layouts(baseline, n_qubits)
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
                baseline_two_qubit_layouts=baseline_two_qubit_layouts,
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
                        (
                            _RUNTIME_TILE_DISK_LOAD_US
                            if width in disk
                            else _RUNTIME_TILE_COLD_US
                        )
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
                        (
                            _DENSE_REGION_DISK_LOAD_US
                            if width in disk or width in offline_dense_widths
                            else _DENSE_REGION_COLD_US[width]
                        )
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
    baseline = triton_schedule._select_matrix_schedule(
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
        baseline_two_qubit_layouts=_two_wire_matrix_layouts(baseline, n_qubits),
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
        # The candidate uses the same two complex64 state buffers as ordinary gates.
        return planned if available_state_bytes(device) >= 2 * (8 << n_qubits) else None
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
    from ...kernels.triton.statevector.runtime_tile_aot import (
        small_matrix_aot_functions,
    )

    offline_two_wire = small_matrix_aot_functions(device, (2,)) is not None
    if not offline_two_wire and costs.jit_matrix_2q:
        costs = replace(costs, matrix_2q=costs.jit_matrix_2q)
    estimates = _estimate_dense_candidates(
        qubits, names, n_qubits, device, regions, warm_widths, costs
    )
    widths = frozenset(width for candidate in estimates for width in candidate.widths)
    offline_dense_widths: frozenset[int] = frozenset()
    if 2 in widths - warm_widths and offline_two_wire:
        offline_dense_widths |= {2}
    if 3 in widths - warm_widths:
        from ...kernels.triton.statevector.runtime_tile_aot import (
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
    disk_widths: frozenset[int] = frozenset()
    if probe:
        from ...kernels.triton.statevector.tiles.amplitude import (
            runtime_tile_has_reusable_binary,
        )

        disk_widths = frozenset(
            width
            for width in sorted(probe)
            if runtime_tile_has_reusable_binary(device, width)
        )
    return decisions[disk_widths].selected.execution
