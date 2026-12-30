"""Select internal bonds by the work they remove from a training contraction."""

from collections import Counter
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from types import MappingProxyType
from typing import Literal

import torch

from flagquantum.simulation.tensor_network.contraction import (
    _slice_nodes,
)
from flagquantum.simulation.tensor_network.models import (
    DEFAULT_WRITE_WEIGHT,
    PairContractionStep,
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
    TensorNetworkSlicingPlan,
)
from flagquantum.simulation.tensor_network.path_search import (
    _contract_nodes_quality_multistart,
    _label_dims,
    _path_score,
)

from .slice_replay import (
    _LARGE_ROW_LIMIT,
    _PACKED_REPLAY_LIMIT,
    _PACKED_TAPE_LIMIT,
    _PREPARED_GRID_LIMIT,
    _SINGLE_REAL_TAPE_LIMIT,
    _STREAMED_COMPLEX_LIMIT,
    _streaming_saves_work,
)
from .training_rotations import (
    _DEFAULT_TRIALS,
    _annealed_orders,
    _coarsen_grid,
    _project_cuts,
    _restore_bonds,
    _retune_grid_row,
    _rotate_binary_path,
    _single_grid_row,
)
from .training_sweep import (
    _GENERAL_NODE_LIMIT,
    _SWEEP_NODE_LIMIT,
    diagonal_sweep,
    paired_row_sweep,
)

# Bound ordinary execution when a wide prepared grid cannot replay.
# Ten binary cuts cap the fallback task list at 1024 assignments.
_WIDE_GRID_BITS = 10
_PROJECTION_NODE_LIMIT = _PACKED_REPLAY_LIMIT


@dataclass(frozen=True)
class _TrainingLayout:
    inputs: tuple[tuple[tuple[int, ...], torch.Size], ...]
    dims: Mapping[int, int]
    internal: tuple[int, ...]
    batch_label: int


_last_layout: ContextVar[_TrainingLayout | None] = ContextVar(
    "tn_training_layout", default=None
)


def _training_layout(nodes: Sequence[TensorNetworkNode]) -> _TrainingLayout:
    """Share the validated label census between cut selection and reverse.

    Only labels and extents determine this metadata. Output labels are
    excluded by the caller, and no tensors or autograd history are cached.
    """
    cached = _last_layout.get()
    if (
        cached is not None
        and len(cached.inputs) == len(nodes)
        and all(
            node.labels == labels and node.tensor.shape == shape
            for node, (labels, shape) in zip(nodes, cached.inputs, strict=True)
        )
    ):
        return cached
    inputs = tuple((tuple(node.labels), node.tensor.shape) for node in nodes)
    dims = _label_dims(nodes)
    counts: Counter[int] = Counter()
    fixed: set[int] = set()
    for labels, shape in inputs:
        counts.update(labels)
        if sum(dim > 1 for dim in shape) < 2:
            fixed.update(labels)
    layout = _TrainingLayout(
        inputs,
        MappingProxyType(dims),
        tuple(k for k, count in counts.items() if count >= 2 and k not in fixed),
        max(dims, default=-1) + 1,
    )
    if len(nodes) <= _PROJECTION_NODE_LIMIT:
        _last_layout.set(layout)
    return layout


@lru_cache(maxsize=8)
def _project_binary_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Score cuts on immutable path metadata without retaining gate tensors."""
    original = _direct_binary_cuts(path, operands_spec, outputs, eligible, count)
    if count <= 2 or not original[1]:
        return original
    previous = _path_score(original[1])
    if previous[0] < 65536:
        return original

    # Wider partitions can lock in an expensive early cut. Try the refined
    # four-slice tree once, restoring all bonds before selecting wider cuts.
    _, seed = _project_binary_cuts(path, operands_spec, outputs, eligible, 2)
    restored = _restore_bonds(seed, operands_spec, outputs)
    if not restored:
        return original
    candidate = _project_cuts(
        restored,
        operands_spec,
        outputs,
        eligible,
        count,
        True,
        skip_cut=frozenset(original[0]),
    )
    if not candidate[1]:
        return original
    current = _path_score(candidate[1])
    if any(x > y for x, y in zip(current, previous, strict=True)):
        return original
    # Keep the existing order for estimated savings below five percent.
    old_cost = previous[1] + DEFAULT_WRITE_WEIGHT * previous[2]
    new_cost = current[1] + DEFAULT_WRITE_WEIGHT * current[2]
    return candidate if new_cost * 100 <= old_cost * 95 else original


def _direct_binary_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    original = _choose_cuts(path, operands_spec, outputs, eligible, count, False)
    if not original[1] or _path_score(original[1])[0] < 8192:
        return original
    candidate = _choose_cuts(path, operands_spec, outputs, eligible, count, True)
    if candidate[1]:
        previous = _path_score(original[1])
        current = _path_score(candidate[1])
        if current != previous and all(
            x <= y for x, y in zip(current, previous, strict=True)
        ):
            original = candidate
    return _reselect_cuts(original, operands_spec, outputs, eligible)


def _reselect_cuts(
    original: tuple[tuple[int, ...], tuple[PairContractionStep, ...]],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    count = len(original[0])
    # Slicing can change the optimal tree, which in turn changes the most
    # useful cuts. Only revisit large intermediates on a cache miss.
    for iteration in range(2):
        labels, projected = original
        score = _path_score(projected)
        if score[0] < 65536:
            break
        restored = _restore_bonds(projected, operands_spec, outputs)
        if not restored:
            break
        candidate = _project_cuts(
            restored,
            operands_spec,
            outputs,
            eligible,
            count,
            True,
            skip_cut=frozenset(labels) if iteration == 0 else None,
        )
        if not candidate[1]:
            break
        updated = _path_score(candidate[1])
        if any(x > y for x, y in zip(updated, score, strict=True)) or updated == score:
            break
        original = candidate
        if set(labels) == set(candidate[0]):
            break
    return original


@lru_cache(maxsize=2)
def _unsliced_path(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    refine: bool,
) -> tuple[PairContractionStep, ...]:
    """Share the two initial trees across cut counts without caching tensors."""
    return _rotate_binary_path(path, operands_spec, outputs, frozenset(), refine)


def _choose_cuts(
    path: tuple[PairContractionStep, ...],
    operands_spec: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    count: int,
    refine: bool,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Score cuts on immutable path metadata without retaining gate tensors."""
    path = _unsliced_path(path, operands_spec, outputs, refine)
    return _project_cuts(path, operands_spec, outputs, eligible, count, refine)


def _brickwork_layers(plan: TensorNetworkExpectationPlan) -> bool:
    """Recognize alternating open-chain pairs after complete single-site rows."""
    width = plan.n_qubits
    if width < 2:
        return False
    half, remainder = divmod(len(plan.nodes) - width - 1, 2)
    if remainder or half <= width:
        return False
    for offset in (0, half):
        position = offset + width
        parity = 0
        while position < offset + half:
            row = plan.nodes[position : position + width]
            position += width
            stop = position + (width - parity) // 2
            if stop > offset + half or any(
                sum(dim == 2 for dim in node.tensor.shape) != 2 for node in row
            ):
                return False
            for wire, gate in zip(
                range(parity, width - 1, 2), plan.nodes[position:stop], strict=True
            ):
                if sum(dim == 2 for dim in gate.tensor.shape) != 4:
                    return False
                if gate.labels[-2:] != (row[wire].labels[-2], row[wire + 1].labels[-2]):
                    return False
            position = stop
            parity ^= 1
    return True


def _prefer_grid_projection(
    current: tuple[int, int, int], proposed: tuple[int, int, int]
) -> bool:
    """Require arithmetic savings without increasing peak size or tape."""
    peak, work, writes = current
    high, products, volume = proposed
    # A different tree changes the ready matrix batches. Marginal savings
    # in products can be lost to additional launches and operand copies.
    return high <= peak and volume <= writes and 20 * products <= 19 * work


def select_training_cuts(
    plan: TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    *,
    wide_sweep: tuple[PairContractionStep, ...] = (),
) -> TensorNetworkSlicingPlan:
    """Keep the existing cut unless work drops without increasing peak or tape."""
    count = len(slicing.sliced_labels)
    if (
        plan.bsz != 1
        or len(plan.nodes) > _PROJECTION_NODE_LIMIT
        or not 1 <= count <= 8
        or slicing.slice_shape != (2,) * count
        or not slicing.budget_satisfied
        or slicing.canonicalize_unit_extent_labels
        or slicing.contraction_path
        or slicing.peak_size < 16384
    ):
        return slicing
    counts: Counter[int] = Counter()
    excluded = set(plan.output_labels)
    binary: set[int] = set()
    for node in plan.nodes:
        if len(set(node.labels)) != len(node.labels):
            return slicing
        counts.update(node.labels)
        if sum(dim > 1 for dim in node.tensor.shape) < 2:
            excluded.update(node.labels)
        for label, dim in zip(node.labels, node.tensor.shape, strict=True):
            if dim == 2:
                binary.add(label)
            elif dim != 1:
                return slicing
    if binary.intersection(plan.output_labels) or any(
        counts[label] != 2 for label in binary
    ):
        return slicing
    eligible = frozenset(binary - excluded)
    if len(eligible) < count:
        return slicing
    specs = tuple(
        (node.name, node.labels, tuple(node.tensor.shape)) for node in plan.nodes
    )
    # Keep general tree refinement bounded. Alternating disjoint pairs
    # have no diagonal sweep, but the unsliced tree is already available.
    wide = (
        len(plan.nodes) > _GENERAL_NODE_LIMIT
        and not _brickwork_layers(plan)
        and not any(
            n.name.startswith(("ket:control:", "target:ket:")) for n in plan.nodes
        )
    )
    if wide and len(plan.nodes) > _SWEEP_NODE_LIMIT:
        return slicing
    labels: tuple[int, ...]
    path: tuple[PairContractionStep, ...]
    if wide:
        sweep = wide_sweep or diagonal_sweep(plan)
        if not sweep:
            return slicing
        labels, path = (), ()
    else:
        initial = plan.quality_multistart_path()
        labels, path = _project_binary_cuts(
            initial, specs, plan.output_labels, eligible, count
        )
        sweep = diagonal_sweep(plan) if path and _path_score(path)[0] >= 65536 else ()
        if (
            not sweep
            and path
            and count in (2, 3)
            and len(plan.nodes) <= _GENERAL_NODE_LIMIT
            and _path_score(path)[0] >= 8192
            # Restrict the extra cold search to low-degree graphs.
            # Dense two-site gates retain the bond restoration strategy.
            and all(sum(d > 1 for d in shape) <= 3 for _, _, shape in specs)
        ):
            # A write penalty can lock in a large product before slicing.
            # Try cheaper products on the original graph and its projection.
            # Keep only Pareto improvements over the existing sliced tree.
            incumbent = _path_score(path)
            for penalty in (0, 1):
                start = _rotate_binary_path(
                    initial, specs, plan.output_labels, frozenset(), True, penalty
                )
                alternative, trial = _project_cuts(
                    start,
                    specs,
                    plan.output_labels,
                    eligible,
                    count,
                    True,
                    write_weight=penalty,
                )
                if not trial:
                    continue
                score = _path_score(trial)
                if score != incumbent and all(
                    x <= y for x, y in zip(score, incumbent, strict=True)
                ):
                    labels, path, incumbent = alternative, trial, score
    if sweep:
        # For wide sweeps the reverse needs each intermediate again.
        # Favor larger matrix products over writing a long chain of
        # nearly identical frontiers. Each binary cut can reduce each
        # write by at most half. Use the strongest rotation penalty if
        # even that optimistic estimate exceeds two GiB per slice.
        weight = (
            128
            if _path_score(sweep)[2] * slicing.element_size_bytes
            > (2 << 30) * slicing.n_slices
            else DEFAULT_WRITE_WEIGHT
        )
        alternative, candidate = _project_cuts(
            sweep,
            specs,
            plan.output_labels,
            eligible,
            count,
            True,
            write_weight=weight,
        )
        if wide:
            labels, path = alternative, candidate
        elif candidate:
            current = _path_score(path)
            proposed = _path_score(candidate)
            if proposed != current and all(
                x <= y for x, y in zip(proposed, current, strict=True)
            ):
                labels, path = alternative, candidate
    # Small grids without prepared pairs use the general search. Compare
    # that tree with a spatial sweep before accepting its projected cuts.
    if (
        not sweep
        and path
        and count in (2, 3, 4)
        and 1024 <= len(plan.nodes) <= _GENERAL_NODE_LIMIT
        and _path_score(path)[0] >= 65536
    ):
        spatial_path = paired_row_sweep(plan)
        if spatial_path:
            alternative, proposal = _choose_cuts(
                spatial_path, specs, plan.output_labels, eligible, count, True
            )
            if proposal and _prefer_grid_projection(
                _path_score(path), _path_score(proposal)
            ):
                labels, path = alternative, proposal
    if not path:
        return slicing
    peak, cost, writes = _path_score(path)
    if peak > slicing.peak_size or cost >= slicing.per_slice_cost:
        return slicing
    sample = _slice_nodes(plan.nodes, dict.fromkeys(slicing.sliced_labels, 0))
    previous = _contract_nodes_quality_multistart(sample, plan.output_labels)
    if writes > _path_score(previous)[2]:
        return slicing
    # A rank-25 binary intermediate plus the batch label cannot use
    # real replay. Try at most four assignments per original slice and
    # accept only a reduction in total arithmetic and intermediate writes.
    if (
        not sweep
        and count in (2, 3)
        and slicing.element_size_bytes == 16
        and peak >= 1 << 25
    ):
        extra, smaller = _project_binary_cuts(
            plan.quality_multistart_path(), specs, plan.output_labels, eligible, 4
        )
        if smaller:
            new_peak, new_cost, new_writes = _path_score(smaller)
            factor = 1 << (4 - count)
            inputs = sum(node.tensor.numel() for node in plan.nodes)
            if (
                new_peak <= 1 << 24
                and new_cost * factor < cost
                and new_writes * factor < writes
                and (new_writes + inputs) * slicing.element_size_bytes
                <= _SINGLE_REAL_TAPE_LIMIT
            ):
                labels, path = extra, smaller
                peak, cost = new_peak, new_cost
    # An extra binary cut can keep a wide sweep inside one replay tape.
    # Decide from topology alone so all ranks agree, including when their
    # free memory differs. Count unsliced leaves as a conservative bound.
    if (
        sweep
        and path is candidate
        and count <= 2
        and slicing.element_size_bytes == 16
        and writes * slicing.element_size_bytes > _SINGLE_REAL_TAPE_LIMIT
    ):
        extra, smaller = _project_cuts(
            sweep,
            specs,
            plan.output_labels,
            eligible,
            count + 1,
            True,
            write_weight=weight,
        )
        new_peak, new_cost, new_writes = _path_score(smaller)
        inputs = sum(node.tensor.numel() for node in plan.nodes)
        # Bound total writes and allow at most 5% more arithmetic across
        # both children. A lower peak alone cannot justify extra work.
        if (
            smaller
            and new_peak < peak
            and new_writes * 2 <= writes
            and new_cost * 2 < slicing.per_slice_cost
            and new_cost * 2 * 100 <= cost * 105
            and (new_writes + inputs) * slicing.element_size_bytes
            <= _SINGLE_REAL_TAPE_LIMIT
        ):
            labels, path = extra, smaller
            peak, cost = new_peak, new_cost
    # Peak rank alone can hide a large sum of saved intermediates.
    # If a single binary slice still exceeds the real replay budget, try
    # the next four seeded trees before falling back to eager execution.
    # Use only topology metadata so every worker makes the same decision.
    if (
        not sweep
        and len(labels) == count
        and count in (2, 3)
        and slicing.element_size_bytes == 16
        and writes * slicing.element_size_bytes > _SINGLE_REAL_TAPE_LIMIT
    ):
        inputs = sum(node.tensor.numel() for node in plan.nodes)
        for spatial in (False, True):
            alternate = (
                paired_row_sweep(plan)
                if spatial
                else _contract_nodes_quality_multistart(
                    plan.nodes, plan.output_labels, seed=4
                )
            )
            if not alternate or alternate == plan.quality_multistart_path():
                continue
            cuts, retry = _choose_cuts(
                alternate, specs, plan.output_labels, eligible, count, True
            )
            if not retry:
                continue
            rank_peak, work, volume = _path_score(retry)
            # The row sweep can trade arithmetic for a much smaller tape.
            # Require lower weighted cost and cap extra products at 20%.
            if (
                rank_peak <= min(peak, 1 << 24)
                and (volume + inputs) * slicing.element_size_bytes
                <= _SINGLE_REAL_TAPE_LIMIT
                and work < slicing.per_slice_cost
                and work * 5 <= cost * (6 if spatial else 5)
                and work + DEFAULT_WRITE_WEIGHT * volume
                <= cost + DEFAULT_WRITE_WEIGHT * writes
            ):
                labels, path = cuts, retry
                peak, cost = rank_peak, work
                break
    n_slices = 1 << len(labels)
    total = cost * n_slices
    return replace(
        slicing,
        sliced_labels=labels,
        slice_shape=(2,) * len(labels),
        n_slices=n_slices,
        contraction_path=path,
        peak_size=peak,
        peak_bytes=peak * slicing.element_size_bytes,
        per_slice_cost=cost,
        total_estimated_cost=total,
        recomputation_factor=(
            total / slicing.baseline_estimated_cost
            if slicing.baseline_estimated_cost
            else 1.0
        ),
        contraction_path_source="native_training",
    )


# Only immutable layout metadata survives between training calls.
_CutInput = tuple[str, tuple[int, ...], torch.Size, torch.dtype, torch.device]


def _cut_input(node: TensorNetworkNode) -> _CutInput:
    return (
        node.name,
        node.labels,
        node.tensor.shape,
        node.tensor.dtype,
        node.tensor.device,
    )


_last_cuts: ContextVar[
    tuple[tuple[object, ...], tuple[_CutInput, ...], TensorNetworkSlicingPlan] | None
] = ContextVar("tn_training_cuts", default=None)


def _wide_training_cuts(
    plan: TensorNetworkExpectationPlan, labels: tuple[int, ...]
) -> TensorNetworkSlicingPlan | None:
    """Use the actual unsliced sweep as the work reference on wide plans.

    The unsliced multistart path is never projected above the general node
    limit. Search the original sliced network as usual, retaining the same
    acceptance checks. Return to the standard planner on any fallback.
    """
    if (
        not _GENERAL_NODE_LIMIT < len(plan.nodes) <= _SWEEP_NODE_LIMIT
        or plan.bsz != 1
        or not 1 <= len(labels) <= 8
        or len(set(labels)) != len(labels)
    ):
        return None
    layout = _training_layout(plan.nodes)
    if any(k in plan.output_labels or layout.dims.get(k) != 2 for k in labels):
        return None
    sweep = diagonal_sweep(plan)
    if not sweep:
        return None
    sample = _slice_nodes(plan.nodes, dict.fromkeys(labels, 0))
    previous = _contract_nodes_quality_multistart(sample, plan.output_labels)
    peak, cost, _ = _path_score(previous)
    size = max(node.tensor.element_size() for node in plan.nodes)
    count = 1 << len(labels)
    original = TensorNetworkSlicingPlan(
        sliced_labels=labels,
        slice_shape=(2,) * len(labels),
        n_slices=count,
        per_slice_cost=cost,
        total_estimated_cost=cost * count,
        peak_size=peak,
        peak_bytes=peak * size,
        element_size_bytes=size,
        baseline_estimated_cost=_path_score(sweep)[1],
    )
    selected = select_training_cuts(plan, original, wide_sweep=sweep)
    return None if selected is original else selected


def automatic_training_cuts(
    plan: TensorNetworkExpectationPlan,
    labels: tuple[int, ...],
    *,
    materialize: bool = False,
    chain: bool = False,
) -> TensorNetworkSlicingPlan:
    """Reuse the last projected path without retaining the gate tensors."""
    key = (plan.n_qubits, plan.bsz, plan.output_labels, labels, materialize, chain)
    cached = _last_cuts.get()
    # Compare one input at a time. Materializing thousands of temporary
    # tuples on every hit can stall a rank before the next collective.
    if (
        cached is not None
        and cached[0] == key
        and len(cached[1]) == len(plan.nodes)
        and all(
            _cut_input(node) == previous
            for node, previous in zip(plan.nodes, cached[1], strict=True)
        )
    ):
        return cached[2]
    selected = _grid_cuts(plan, labels, chain=chain)
    if selected is None:
        selected = _wide_training_cuts(plan, labels)
    if selected is None:
        selected = select_training_cuts(plan, plan.slicing_plan(sliced_labels=labels))
    if (
        materialize
        and not selected.contraction_path
        and len(plan.nodes) <= _PROJECTION_NODE_LIMIT
    ):
        # A small cone often needs no path refinement. Preserve the default
        # sliced order explicitly so it is eligible for packed graph replay.
        sample = _slice_nodes(plan.nodes, dict.fromkeys(selected.sliced_labels, 0))
        path = replace(plan, nodes=sample, path=()).quality_multistart_path()
        selected = replace(
            selected, contraction_path=path, contraction_path_source="native_training"
        )
    _last_cuts.set((key, tuple(map(_cut_input, plan.nodes)), selected))
    return selected


def training_batch_width(
    plan: TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    tasks: dict[int, int],
) -> int:
    """Batch small projected CPU tapes when every rank has complete batches."""
    if (
        slicing.contraction_path_source != "native_training"
        or not slicing.contraction_path
        or plan.nodes[0].tensor.device.type != "cpu"
        or torch.is_autocast_enabled("cpu")
        or torch.are_deterministic_algorithms_enabled()
    ):
        return 1
    # This bounds logical inputs and forward tape, excluding solver workspace.
    inputs = sum(
        node.tensor.numel() * node.tensor.element_size() for node in plan.nodes
    )
    outputs = sum(pair.intermediate_size for pair in slicing.contraction_path)
    member_bytes = inputs + outputs * slicing.element_size_bytes
    for width in (8, 4, 2):
        if width * member_bytes <= 96 * 1024**2 and all(
            count % width == 0 for count in tasks.values()
        ):
            return width
    return 1


def _group_local_cuts(
    nodes: Sequence[TensorNetworkNode],
    path: tuple[PairContractionStep, ...],
    cuts: tuple[int, ...],
    rank_bits: int,
) -> tuple[tuple[int, ...], int, bool]:
    """Order local cuts, then price one group using the replay sharing threshold."""
    bits = {label: 1 << i for i, label in enumerate(cuts)}
    deps = {node.name: sum(bits.get(k, 0) for k in node.labels) for node in nodes}
    costs: Counter[int] = Counter()
    for step in path:
        mask = deps[step.left] | deps[step.right]
        deps[f"({step.left},{step.right})"] = mask
        costs[mask] += (
            step.estimated_cost + DEFAULT_WRITE_WEIGHT * step.intermediate_size
        )

    def repeated(group: tuple[int, ...]) -> int:
        variable = sum(bits[k] for k in group)
        return sum(cost for mask, cost in costs.items() if mask & variable)

    count = min(2, len(cuts) - rank_bits)
    group = min(combinations(cuts, count), key=repeated)
    fixed = tuple(k for k in cuts if k not in group)
    ordered = fixed[:-rank_bits] + group + fixed[-rank_bits:]
    total = sum(costs.values())
    width = 1 << count
    saved = (width - 1) * (total - repeated(group))
    shared = _streaming_saves_work(width * total, saved)
    return ordered, width * total - (saved if shared else 0), shared


def _recover_grid_cuts(
    orders: Sequence[tuple[tuple[PairContractionStep, ...], int]],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    peak_limit: int,
    inputs: int,
    size: int,
    rank_bits: int,
    *,
    mode: Literal["ordinary", "adaptive", "streamed"] = "ordinary",
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Compare total work across feasible streamed row and column trees."""
    best = None
    # Each extra bit doubles the assignments. Keep the packed leaf bound
    # even before slicing shrinks the inputs. Capture still streams at most
    # four rows at a time, independently of the number of local assignments.
    max_bits = rank_bits + 4
    while max_bits > rank_bits and (inputs << (max_bits - rank_bits)) > 262144:
        max_bits -= 1
    if max_bits < 5:
        return (), ()
    # The ordinary search uses one extra cut as a temporary seed. It
    # is also the first executable width for a streamed retry, so project
    # that width only once and share the best tree between refinements.
    wide = mode != "ordinary" and max_bits == rank_bits + 4 and size == 16
    if mode == "streamed" and not wide:
        return (), ()
    first = max_bits + 1 if mode == "streamed" else 5
    limit = _WIDE_GRID_BITS if wide else max_bits
    for bits in range(first, min(len(eligible), limit + 1) + 1):
        if best is not None and bits > max_bits:
            break
        for order, weight in orders:
            cuts, path = _project_cuts(
                order, specs, outputs, eligible, bits, True, write_weight=weight
            )
            peak, cost, writes = _path_score(path)
            if (
                not path
                or peak > peak_limit
                or (inputs + writes) * size > _LARGE_ROW_LIMIT
            ):
                continue
            score = (cost + DEFAULT_WRITE_WEIGHT * writes) << bits
            if best is None or score < best[0]:
                best = (score, cuts, path)
    if best is None:
        return (), ()
    args = (best, specs, outputs, eligible, peak_limit, inputs, size)
    bits = len(best[1])
    if mode != "streamed" and bits <= max_bits + 1:
        result = _refine_grid_cuts(*args, seed_only=bits > max_bits, streamed=False)
        if result[1] or not wide:
            return result
    return _refine_grid_cuts(*args, seed_only=bits > limit, streamed=True)


def _refine_grid_cuts(
    best: tuple[int, tuple[int, ...], tuple[PairContractionStep, ...]],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    peak_limit: int,
    inputs: int,
    size: int,
    *,
    seed_only: bool,
    streamed: bool,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Refine a projected tree, restoring a bond for search-only seeds."""
    total, cuts, path = best
    if len(cuts) < 6:
        return cuts, path
    _, _, volume = _path_score(path)
    cut = frozenset(cuts)
    # Wide partitions replay the same tree many times. Explore rotations
    # with a second write penalty and let intermediate search trees exceed
    # the original volume. Only the final tree is eligible for execution.
    trials = _DEFAULT_TRIALS
    search_volume = volume
    if streamed:
        trials += tuple((seed, 16 * DEFAULT_WRITE_WEIGHT) for seed, _ in trials)
        search_volume = min(2 * volume, _LARGE_ROW_LIMIT // size - inputs)
    roots = [path]
    for _ in range(2):
        candidates = []
        for root in roots:
            for trial in _annealed_orders(root, specs, outputs, trials, cut=cut):
                peak, cost, writes = _path_score(trial)
                score = (cost + DEFAULT_WRITE_WEIGHT * writes) << len(cuts)
                if (
                    peak <= peak_limit
                    and (seed_only or writes <= search_volume)
                    and score < total
                ):
                    candidates.append((score, trial))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0])
        roots = [trial for _, trial in candidates[:2]]
        total, path = candidates[0]

    # Restore the original axes before trying one fewer cut. Bound both
    # the extra live bytes and the total work, including all assignments.
    if not seed_only and total * 4 > best[0] * 3:
        return best[1], best[2]
    restored = _restore_bonds(path, specs, outputs)
    if restored:
        trial_cuts, trial_path = _project_cuts(
            restored, specs, outputs, eligible, len(cuts) - 1, True
        )
        peak, cost, writes = _path_score(trial_path)
        if (
            trial_path
            and peak <= peak_limit
            and (seed_only or writes * 8 <= volume * 9)
            and (writes + inputs) * size <= _LARGE_ROW_LIMIT
            and (
                seed_only
                or ((cost + DEFAULT_WRITE_WEIGHT * writes) << len(trial_cuts)) < total
            )
        ):
            return trial_cuts, trial_path
    if streamed and not seed_only and _path_score(path)[2] * 8 > volume * 9:
        return best[1], best[2]
    return ((), ()) if seed_only else (cuts, path)


def _column_cuts(
    root: tuple[PairContractionStep, ...],
    specs: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...],
    outputs: tuple[int, ...],
    eligible: frozenset[int],
    peak_limit: int,
    inputs: int,
    size: int,
    row_orders: Sequence[tuple[PairContractionStep, ...]],
    rank_bits: int,
) -> tuple[tuple[int, ...], tuple[PairContractionStep, ...]]:
    """Find a compact five-cut tree, then trade writes for fewer products."""
    # Start with the existing memory-first search. For ordinary streamed
    # rows, try two lower write penalties on the same starting tree.
    orders = _annealed_orders(root, specs, outputs, ((0, 1024), (0, 32), (1, 64)))
    best = None
    budget = _LARGE_ROW_LIMIT
    for order in orders:
        cuts, path = _project_cuts(
            order, specs, outputs, eligible, 5, True, write_weight=512
        )
        peak, work, writes = _path_score(path)
        row_bytes = (writes + inputs) * size
        if not path or peak > peak_limit or row_bytes > budget:
            if best is None:
                # Preserve every previously accepted plan. Only expand
                # the search when the memory-first column tree also fails.
                candidates = [(row, DEFAULT_WRITE_WEIGHT) for row in row_orders]
                candidates.extend((tree, 512) for tree in (order, *orders))
                args = (specs, outputs, eligible, peak_limit, inputs, size, rank_bits)
                result = _recover_grid_cuts(candidates, *args, mode="adaptive")
                if result[1] or size != 16 or inputs * 16 > 262144:
                    return result
                # If neither sweep fits even in chunks, restart the first
                # tree from each axis with low and high write penalties.
                restarts = [
                    (trial, DEFAULT_WRITE_WEIGHT)
                    for tree in (*row_orders[:1], order)
                    for trial in _annealed_orders(
                        tree, specs, outputs, ((0, DEFAULT_WRITE_WEIGHT), (0, 512))
                    )
                ]
                return _recover_grid_cuts(restarts, *args, mode="streamed")
            continue
        score = work + DEFAULT_WRITE_WEIGHT * writes
        if best is None:
            best = (cuts, path)
            if row_bytes > _STREAMED_COMPLEX_LIMIT:
                break
            budget = _STREAMED_COMPLEX_LIMIT
            # Leave headroom for the loss of cross-slice subtree reuse.
            target = 3 * score // 4
        elif score <= target:
            return cuts, path
    return best or ((), ())


def _dependent_pairs(
    nodes: Sequence[TensorNetworkNode],
    cuts: tuple[int, ...],
    path: tuple[PairContractionStep, ...],
) -> int:
    """Count products that cannot be shared by subtree owners."""
    labels = frozenset(cuts)
    dependent = {n.name for n in nodes if not labels.isdisjoint(n.labels)}
    leaves = len(dependent)
    for step in path:
        if step.left in dependent or step.right in dependent:
            dependent.add(f"({step.left},{step.right})")
    return len(dependent) - leaves


def _grid_cuts(
    plan: TensorNetworkExpectationPlan,
    labels: tuple[int, ...],
    *,
    stage_seed: bool = False,
    chain: bool = False,
) -> TensorNetworkSlicingPlan | None:
    """Project exposed control bonds directly without a general tree search.

    A stage seed only supplies topology to the partitioner. It may exceed
    the ordinary tape budget and must never be executed directly. The
    independent fallback and captured schedule each check their own tape.
    """
    prepared = any(node.name.endswith(":prepared") for node in plan.nodes)
    small_grid = not chain and len(plan.nodes) <= min(
        _GENERAL_NODE_LIMIT, _SWEEP_NODE_LIMIT
    )
    if (
        (len(plan.nodes) > _PREPARED_GRID_LIMIT and not stage_seed)
        or len(labels) not in (2, 3, 4)
        or (small_grid and not prepared)
        or not any(x.name.endswith(":crossing") for x in plan.nodes)
    ):
        return None
    sweep = paired_row_sweep(plan, chain=chain)
    if not sweep:
        return None
    layout = _training_layout(plan.nodes)
    eligible = (
        frozenset(k for k, d in layout.dims.items() if d == 2)
        - frozenset(plan.output_labels)
        - frozenset(
            k for node in plan.nodes if node.tensor.numel() < 4 for k in node.labels
        )
    )
    if (
        not set(labels) <= set(layout.dims)
        or len(set(labels)) != len(labels)
        or any(layout.dims[k] != 2 for k in labels)
        or len(eligible) < len(labels)
    ):
        return None
    specs = tuple(
        (node.name, node.labels, tuple(node.tensor.shape)) for node in plan.nodes
    )
    # Compact replay can drop the batch axis even for a rank-25
    # intermediate. Avoid doubling the slice count just to fit that
    # axis. If one row exceeds the replay budget, retry with a third
    # cut. Only use shared layout metadata so all ranks agree.
    size = max(node.tensor.element_size() for node in plan.nodes)
    inputs = sum(node.tensor.numel() for node in plan.nodes)
    peak_limit = 1 << (25 if prepared else 24)
    counts: tuple[int, ...] = (
        (2, 3) if prepared and len(labels) == 2 else (len(labels),)
    )
    if prepared and len(plan.nodes) > _PACKED_REPLAY_LIMIT and not stage_seed:
        counts = (*counts, _WIDE_GRID_BITS)
    # A compact double layer can still overflow the complex replay tape.
    # Score both axes and a product-first rotation before adding a cut.
    tape_limit = _SINGLE_REAL_TAPE_LIMIT
    if small_grid and not stage_seed:
        tape_limit = _PACKED_TAPE_LIMIT
        # One additional cut still fits four assignments per rank.
        if len(labels) < 4:
            counts = (*counts, 4)
    # Changing the number of cuts only changes the projections.
    starts: list[tuple[tuple[PairContractionStep, ...], int]] = []
    for count in counts:
        if len(eligible) < count:
            return None
        if stage_seed:
            # This topology is only scored after independent stage cuts.
            # Minimize products first. The rank cuts shrink the saved
            # intermediates before the replay memory check.
            start = _rotate_binary_path(
                sweep, specs, plan.output_labels, frozenset(), True, 0
            )
            cuts, path = _project_cuts(
                start, specs, plan.output_labels, eligible, count, True
            )
        else:
            cuts, path = _choose_cuts(
                sweep, specs, plan.output_labels, eligible, count, True
            )
        peak, cost, writes = _path_score(path)
        if small_grid and not stage_seed and peak >= 1 << 18:
            if not starts:
                other = paired_row_sweep(plan, column_first=True)
                for order, weight in (
                    (sweep, 0),
                    (sweep, 1),
                    (other, DEFAULT_WRITE_WEIGHT),
                ):
                    if order:
                        starts.append(
                            (
                                _rotate_binary_path(
                                    order,
                                    specs,
                                    plan.output_labels,
                                    frozenset(),
                                    True,
                                    weight,
                                ),
                                weight,
                            )
                        )
            for start, weight in starts:
                trial, candidate = _project_cuts(
                    start,
                    specs,
                    plan.output_labels,
                    eligible,
                    count,
                    True,
                    write_weight=weight,
                )
                if not candidate:
                    continue
                high, work, volume = _path_score(candidate)
                if (
                    high <= min(peak, peak_limit)
                    and (volume + inputs) * size <= tape_limit
                    and (
                        work + DEFAULT_WRITE_WEIGHT * volume
                        < cost + DEFAULT_WRITE_WEIGHT * writes
                        or (writes + inputs) * size > tape_limit
                    )
                ):
                    peak, cost, writes = high, work, volume
                    cuts, path = trial, candidate
        if (
            small_grid
            and not stage_seed
            and count == 4
            and (
                len(labels) < 4
                or peak > peak_limit
                or (writes + inputs) * size > tape_limit
            )
        ):
            # Only a speculative fourth cut may be reduced to three.
            # A required fourth cut keeps all sixteen ranks occupied.
            initial = (
                starts[0][0]
                if starts
                else _rotate_binary_path(
                    sweep, specs, plan.output_labels, frozenset(), True, 0
                )
            )
            limit = _STREAMED_COMPLEX_LIMIT
            orders = []
            wider = []
            for order in _annealed_orders(initial, specs, plan.output_labels):
                orders.append(order)
                for bits in range(max(3, len(labels)), 5):
                    trial, candidate = _project_cuts(
                        order, specs, plan.output_labels, eligible, bits, True
                    )
                    if not candidate:
                        continue
                    high, work, volume = _path_score(candidate)
                    if high > peak_limit:
                        continue
                    if (volume + inputs) * size > limit:
                        # A grouped replay can admit a larger tape. Keep
                        # these projections until the fifth cut is priced.
                        if (
                            bits == 4
                            and size == 16
                            and (volume + inputs) * size <= _LARGE_ROW_LIMIT
                        ):
                            score = work + DEFAULT_WRITE_WEIGHT * volume
                            wider.append((score, high, volume, trial, candidate))
                        continue
                    if (
                        (writes + inputs) * size > limit
                        or peak > peak_limit
                        or ((work + DEFAULT_WRITE_WEIGHT * volume) << bits)
                        < ((cost + DEFAULT_WRITE_WEIGHT * writes) << len(cuts))
                    ):
                        cuts, path = trial, candidate
                        peak, cost, writes = high, work, volume
                    break
            # One more bond fits eight streamed rows per rank on four
            # devices. Only try it after every smaller projection failed.
            # Use the unsliced input size as a conservative leaf bound.
            if (
                (peak > peak_limit or (writes + inputs) * size > limit)
                and len(eligible) >= 5
                and inputs * 8 <= 262144
            ):
                for order in orders:
                    trial, candidate = _project_cuts(
                        order, specs, plan.output_labels, eligible, 5, True
                    )
                    if not candidate:
                        continue
                    high, work, volume = _path_score(candidate)
                    if high <= peak_limit and (volume + inputs) * size <= limit:
                        cuts, path = trial, candidate
                        peak, cost, writes = high, work, volume
                        break
                else:
                    # A product-first sweep may keep too many wide boundaries
                    # alive. Retry across columns with a higher write penalty.
                    other = paired_row_sweep(plan, column_first=True)
                    if other:
                        root = _rotate_binary_path(
                            other, specs, plan.output_labels, frozenset(), True, 0
                        )
                        trial, candidate = _column_cuts(
                            root,
                            specs,
                            plan.output_labels,
                            eligible,
                            peak_limit,
                            inputs,
                            size,
                            orders,
                            len(labels),
                        )
                        if candidate:
                            cuts, path = trial, candidate
                            peak, cost, writes = _path_score(path)
                            limit = _LARGE_ROW_LIMIT
                if len(cuts) == 5 and wider:
                    pair = _coarsen_grid(wider, path, specs, plan.output_labels)
                    if pair is not None:
                        if len(labels) == 3:
                            pair = _single_grid_row(
                                pair, specs, plan.output_labels, inputs
                            )
                        cuts, path = pair
                        peak, cost, writes = _path_score(path)
                        limit = _LARGE_ROW_LIMIT
            # If only one local bit remains, try to eliminate it. Use
            # the cell boundary tree and favor writes during projection
            # to fit the larger row. Compare total work across all slices.
            if len(cuts) == 3 and len(labels) == 2:
                tree = paired_row_sweep(plan, partition=True)
                root = _rotate_binary_path(
                    tree, specs, plan.output_labels, frozenset(), True, 0
                )
                for order in _annealed_orders(root, specs, plan.output_labels):
                    trial, candidate = _project_cuts(
                        order,
                        specs,
                        plan.output_labels,
                        eligible,
                        2,
                        True,
                        write_weight=16 * DEFAULT_WRITE_WEIGHT,
                    )
                    if not candidate:
                        continue
                    high, work, volume = _path_score(candidate)
                    if (
                        high <= peak_limit
                        and (volume + inputs) * size <= limit
                        and ((work + DEFAULT_WRITE_WEIGHT * volume) << 2)
                        < ((cost + DEFAULT_WRITE_WEIGHT * writes) << len(cuts))
                    ):
                        cuts, path = trial, candidate
                        peak, cost, writes = high, work, volume
            tape_limit = limit
        if stage_seed or (
            peak <= peak_limit and (writes + inputs) * size <= tape_limit
        ):
            break
    else:
        return None
    # Projecting a prepared grid can expose a cheaper grouping at the
    # same rank count. Keep the peak, arithmetic and retained tape bounded.
    streamed = (
        small_grid
        and not stage_seed
        and size == 16
        and len(labels) < len(cuts) == 4
        and peak >= 1 << 22
        and writes * size >= 1024**3
    )
    old_cuts, old_path = cuts, path
    old_score = peak, cost, writes
    if streamed or (
        small_grid and not stage_seed and len(cuts) == len(labels) and peak >= 1 << 19
    ):
        bonds, projected = _reselect_cuts(
            (cuts, path), specs, plan.output_labels, eligible
        )
        projected = _rotate_binary_path(
            projected, specs, plan.output_labels, frozenset(bonds), False, 0
        )
        projection_score = _path_score(projected)
        if _prefer_grid_projection((peak, cost, writes), projection_score):
            cuts, path = bonds, projected
            peak, cost, writes = projection_score
    # On small single-row tapes, extra launches on every rank can outweigh
    # arithmetic savings. Try adding the fourth bond after rotating three
    # cuts on the column sweep. Require substantially less replicated work.
    if (
        small_grid
        and not stage_seed
        and size == 16
        and len(labels) == len(cuts) == 4
        and peak <= 1 << 20
        and cuts != old_cuts
        and starts
        and starts[-1][1] == DEFAULT_WRITE_WEIGHT
    ):
        prefix, partial = _project_cuts(
            starts[-1][0], specs, plan.output_labels, eligible, 3, True
        )
        extra, candidate = _project_cuts(
            partial,
            specs,
            plan.output_labels,
            eligible - frozenset(prefix),
            1,
            True,
            prior=frozenset(prefix),
        )
        if extra:
            high, work, volume = _path_score(candidate)
            if (
                high <= peak
                and work * 100 <= cost * 105
                and volume * 4 <= writes * 5
                and (volume + inputs) * size <= tape_limit
                and 5 * _dependent_pairs(plan.nodes, prefix + extra, candidate)
                <= 4 * _dependent_pairs(plan.nodes, cuts, path)
            ):
                cuts, path = prefix + extra, candidate
                peak, cost, writes = high, work, volume
    # Refine expensive packed and streamed rows before grouping assignments.
    if (
        small_grid
        and not stage_seed
        and size == 16
        and peak >= 1 << 22
        and (
            (len(cuts) == 4 and writes * size >= 1024**3)
            or (
                len(cuts) in (3, 5)
                and 256 * 1024**2 <= writes * size <= _STREAMED_COMPLEX_LIMIT
            )
        )
    ):
        path = _retune_grid_row(path, specs, plan.output_labels, cuts)
        peak, cost, writes = _path_score(path)
    if streamed and path is not old_path:
        # A cheaper individual row may duplicate branches that used to
        # be shared. Require savings both with and without local reuse.
        prior, before, was_shared = _group_local_cuts(
            plan.nodes, old_path, old_cuts, len(labels)
        )
        grouped, after, shared = _group_local_cuts(plan.nodes, path, cuts, len(labels))
        # Avoid replacing one four-row replay with four independent
        # launches. The cost model does not include this launch overhead.
        lost_group = len(cuts) - len(labels) == 2 and was_shared and not shared
        if cost > old_score[1] or after >= before or lost_group:
            cuts, path = prior, old_path
            peak, cost, writes = old_score
        elif (writes + inputs) * size > _PACKED_TAPE_LIMIT:
            cuts = grouped
    elif (
        not stage_seed
        and small_grid
        and len(labels) < len(cuts) <= _WIDE_GRID_BITS
        and (writes + inputs) * size > _PACKED_TAPE_LIMIT
    ):
        cuts, _, _ = _group_local_cuts(plan.nodes, path, cuts, len(labels))
    count = 1 << len(cuts)
    baseline = _path_score(sweep)[1]
    return TensorNetworkSlicingPlan(
        sliced_labels=cuts,
        slice_shape=(2,) * len(cuts),
        n_slices=count,
        per_slice_cost=cost,
        total_estimated_cost=cost * count,
        peak_size=peak,
        peak_bytes=peak * size,
        element_size_bytes=size,
        baseline_estimated_cost=baseline,
        recomputation_factor=cost * count / baseline,
        contraction_path=path,
        contraction_path_source="native_training",
    )
