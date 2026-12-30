"""Reuse rank bits only after an entire set of sliced bonds has closed."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from flagquantum.simulation.tensor_network.models import (
    PairContractionStep,
    TensorNetworkExpectationPlan,
    TensorNetworkSlicingPlan,
)
from flagquantum.simulation.tensor_network.path_search import _path_score

from .slice_replay import _EIGHT_RANK_LIMIT, _PACKED_REPLAY_LIMIT, _PREPARED_GRID_LIMIT
from .stage_projection import _project_path, _Projection
from .training_cut_search import _WIDE_GRID_BITS
from .training_cuts import _grid_cuts
from .training_rotations import _restore_bonds

_Operands = tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...]
_Path = tuple[PairContractionStep, ...]


@dataclass(frozen=True)
class _StagedCuts:
    groups: tuple[tuple[int, ...], ...]
    reductions: tuple[int, ...]
    path: _Path
    projection: _Projection | None = None
    local_rows: int = 1

    def assignments(self, rank: int) -> tuple[tuple[tuple[int, int], ...], ...]:
        return tuple(
            self.assignment(rank * self.local_rows + i) for i in range(self.local_rows)
        )

    def assignment(self, rank: int) -> tuple[tuple[int, int], ...]:
        return tuple(
            (label, (rank >> bit) & 1)
            for group in self.groups
            for bit, label in enumerate(group)
        )


def _independent_stages(
    operands: _Operands, path: _Path, closures: dict[int, tuple[int, ...]]
) -> bool:
    """Each sum must dominate all earlier sums and consume only its own bits."""
    owner = {label: end for end, group in closures.items() for label in group}
    # Track the last completed sum and any still-open rank dependencies.
    live = {
        name: (-1, {owner[k] for k in labels if k in owner})
        for name, labels, _ in operands
    }
    previous = -1
    for index, step in enumerate(path):
        left, a = live.pop(step.left)
        right, b = live.pop(step.right)
        last = max(left, right)
        active = a | b
        if len(active) > 1:
            return False
        if index in closures:
            if active != {index} or last != previous:
                return False
            last = previous = index
            active.clear()
        live[f"({step.left},{step.right})"] = last, active
    return previous == max(closures)


def _project_repeated_peaks(
    operands: _Operands,
    outputs: tuple[int, ...],
    full: _Path,
    path: _Path,
    eligible: set[int],
    width: int,
    largest: int,
    rows: int,
) -> _StagedCuts | None:
    """Restart a cut at each narrow boundary in a chain of costly pairs."""
    ends = [i for i, step in enumerate(full) if step.estimated_cost == largest]
    if not 2 <= len(ends) <= 5 or any(
        full[i].intermediate_size > 1 << 18 for i in ends[:-1]
    ):
        return None
    groups = []
    start = 0
    for end in ends:
        closing = full[end]
        common = eligible.intersection(closing.left_labels, closing.right_labels)
        common.difference_update(closing.output_labels)
        if start:
            # An internal binary bond open after the previous sum and
            # closed here proves the two pairs belong to the same chain.
            common.intersection_update(full[start - 1].output_labels)
        for step in full[start:end]:
            if step.estimated_cost >= largest // 8:
                common.intersection_update(step.left_labels + step.right_labels)
        if len(common) < width:
            return None
        groups.append(tuple(sorted(common)[:width]))
        start = end + 1
    projection, projected = _project_path(operands, outputs, full, ends, tuple(groups))
    peak, cost, writes = _path_score(path)
    new_peak, new_cost, new_writes = _path_score(projected)
    traffic = 2 * sum(full[i].intermediate_size for i in ends[:-1])
    # Small pairs amortize extra collectives only with substantial savings.
    if (
        new_peak >= peak
        or 2 * new_cost > rows * cost
        or 2 * (new_writes + traffic) > rows * writes
    ):
        return None
    return _StagedCuts(
        tuple(groups),
        tuple(i + j for j, i in enumerate(ends[:-1])),
        projected,
        projection,
    )


@lru_cache(maxsize=2)
def _partition(
    operands: _Operands,
    outputs: tuple[int, ...],
    path: _Path,
    labels: tuple[int, ...],
    width: int,
    rows: int = 1,
) -> _StagedCuts | None:
    full = _restore_bonds(path, operands, outputs)
    if not full:
        return None
    counts = Counter(k for _, keys, _ in operands for k in keys)
    excluded = set(outputs)
    for _, keys, shape in operands:
        excluded.update(k for k, size in zip(keys, shape, strict=True) if size != 2)
    eligible = {k for k, count in counts.items() if count == 2} - excluded
    largest = max(step.estimated_cost for step in full)
    if largest < 1 << 30:
        # No individual pair reaches the ordinary heavy-section threshold.
        return _project_repeated_peaks(
            operands, outputs, full, path, eligible, width, largest, rows
        )
    # The baseline can leave an entire heavy section unsliced.
    # Rank the remaining bonds by the work they cover there. Only try a
    # further section if multiple bonds close together on the same pair.
    if width <= 2 or len(operands) > _PACKED_REPLAY_LIMIT:
        # A longer sweep can leave a second peak outside all seed cuts.
        # On the final pass prefer bonds closing at that peak, excluding
        # cheaper trailing pairs that would mix two rank assignments.
        for attempt in range(2 if len(operands) > _PREPARED_GRID_LIMIT else 1):
            uncovered = [
                step
                for step in full
                if step.estimated_cost >= 1 << 30
                and set(labels).isdisjoint(step.left_labels + step.right_labels)
            ]
            if attempt:
                uncovered = [s for s in uncovered if s.estimated_cost >= largest // 2]
            if not uncovered:
                break
            dominant = max(uncovered, key=lambda step: step.estimated_cost)
            candidates = eligible.intersection(
                dominant.left_labels + dominant.right_labels
            )
            weights: Counter[int] = Counter()
            for step in uncovered:
                for key in candidates.intersection(
                    step.left_labels + step.right_labels
                ):
                    weights[key] += step.estimated_cost
            for key in sorted(candidates, key=lambda k: (-weights[k], k)):
                closing = next(
                    step
                    for step in reversed(full)
                    if key in step.left_labels or key in step.right_labels
                )
                if (
                    len(
                        candidates.intersection(
                            closing.left_labels, closing.right_labels
                        )
                    )
                    >= width
                ):
                    labels = (*labels, key)
                    break
    closures: dict[int, tuple[int, ...]] = {}
    for label in labels:
        if label not in eligible:
            return None
        active = [
            i
            for i, step in enumerate(full)
            if label in step.left_labels or label in step.right_labels
        ]
        if not active or active[-1] in closures:
            return None
        end = active[-1]
        closing = full[end]
        common = eligible.intersection(closing.left_labels, closing.right_labels)
        common.difference_update(closing.output_labels)
        heavy = [i for i in active if full[i].estimated_cost >= 1 << 30]
        if not heavy or label not in common:
            return None
        for i in heavy:
            common.intersection_update(full[i].left_labels + full[i].right_labels)
        if len(common) < width:
            return None
        closures[end] = tuple(sorted(common)[:width])
    if len(closures) < 2 or not _independent_stages(operands, full, closures):
        return None
    ends = sorted(closures)
    groups = tuple(closures[end] for end in ends)
    cut = {k for group in groups for k in group}
    pruned = tuple(
        (
            name,
            tuple(k for k in keys if k not in cut),
            tuple(d for k, d in zip(keys, shape, strict=True) if k not in cut),
        )
        for name, keys, shape in operands
    )
    local = _restore_bonds(full, pruned, outputs)
    if not local:
        return None
    peak, cost, writes = _path_score(local)
    old_peak, old_cost, old_writes = _path_score(path)
    # Compare against all independent rows that this rank would execute.
    # The rows run sequentially, so their peak is still a single row.
    old_cost *= rows
    old_writes *= rows
    # Require headroom for both the forward and adjoint communication.
    if peak > old_peak or 4 * cost > 3 * old_cost or writes >= old_writes:
        return None
    # The peak can sit between stages. In that case require savings in
    # both work and tape volume after charging for the boundary copies.
    if peak == old_peak and (
        5 * cost > 3 * old_cost
        or 4 * (writes + 2 * sum(local[i].intermediate_size for i in ends[:-1]))
        > 3 * old_writes
    ):
        return None
    baseline = _StagedCuts(groups, tuple(ends[:-1]), local)
    # Look for an earlier handoff when a large contraction immediately
    # following a sum is still performed in full by every rank.
    if not any(
        step.estimated_cost >= 1 << 30
        and cut.isdisjoint(step.left_labels + step.right_labels)
        for step in full[ends[0] + 1 : ends[-1]]
    ):
        return baseline
    limit = 1 << 20
    if any(full[i].intermediate_size > limit for i in ends[:-1]):
        return baseline
    splits = [ends[0]]
    chain = [groups[0]]
    for i in range(ends[0] + 1, ends[-1] + 1):
        step = full[i]
        if step.estimated_cost < 1 << 30 or step.intermediate_size > limit:
            continue
        # A binary internal label open on the previous output and closed
        # here proves this pair consumes that output through the tree.
        bonds = eligible.intersection(
            full[splits[-1]].output_labels, step.left_labels, step.right_labels
        )
        bonds.difference_update(step.output_labels)
        if len(bonds) >= width:
            chain.append(tuple(sorted(bonds)[:width]))
            splits.append(i)
            if len(splits) > 5:
                return baseline
    if splits[-1] != ends[-1] or len(chain) <= len(groups):
        return baseline
    projection, projected = _project_path(operands, outputs, full, splits, tuple(chain))
    new_peak, new_cost, new_writes = _path_score(projected)
    traffic = 2 * sum(full[i].intermediate_size for i in splits[:-1])
    if new_peak >= peak or 4 * new_cost > 3 * cost or new_writes + traffic >= writes:
        return baseline
    return _StagedCuts(
        tuple(chain),
        tuple(i + j for j, i in enumerate(splits[:-1])),
        projected,
        projection,
    )


def staged_training_cuts(
    plan: TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    world_size: int,
) -> _StagedCuts | None:
    """Close independent binary cuts with one or two assignments per rank."""
    # The grid planner selects at least two cuts. On two ranks each
    # worker would otherwise replay two of the four assignments.
    rows = 2 if world_size == 2 else 1
    wide = (
        world_size in (2, 4, 8)
        and slicing.n_slices == 1 << _WIDE_GRID_BITS
        and slicing.slice_shape == (2,) * _WIDE_GRID_BITS
        and len(plan.nodes) > _PACKED_REPLAY_LIMIT
        and slicing.contraction_path_source == "native_training"
        and not slicing.canonicalize_unit_extent_labels
    )
    extended = (
        world_size == 8
        and _PREPARED_GRID_LIMIT < len(plan.nodes) <= _EIGHT_RANK_LIMIT
        and slicing.contraction_path_source == "native"
        and not slicing.canonicalize_unit_extent_labels
        and slicing.n_slices == world_size
        and slicing.slice_shape == (2, 2, 2)
    )
    if wide or extended:
        # Three seed edges locate the heavy regions before rank assignment.
        seed = _grid_cuts(plan, slicing.sliced_labels[:3], stage_seed=True)
        if seed is None:
            return None
        slicing = seed
    elif (
        world_size not in (2, 4, 8)
        or slicing.n_slices != world_size * rows
        or slicing.slice_shape != (2,) * (slicing.n_slices.bit_length() - 1)
        or slicing.contraction_path_source != "native_training"
        or slicing.canonicalize_unit_extent_labels
        or slicing.per_slice_cost < 1 << 30
    ):
        return None
    operands = tuple((n.name, n.labels, tuple(n.tensor.shape)) for n in plan.nodes)
    # Keep the four-way tree on two devices. The low bit selects a
    # local row and the high bit selects its owner. Both bits are free
    # for reuse once the local sum and rank sum complete.
    paired = wide and world_size == 2
    cuts = _partition(
        operands,
        plan.output_labels,
        slicing.contraction_path,
        slicing.sliced_labels,
        2 if paired else world_size.bit_length() - 1,
        1 if paired else rows,
    )
    if not paired or cuts is None:
        return cuts
    if cuts.projection is not None or len(cuts.groups) > 4:
        return None
    return _StagedCuts(cuts.groups, cuts.reductions, cuts.path, local_rows=2)
