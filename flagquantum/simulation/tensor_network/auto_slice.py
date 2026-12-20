"""Select internal cuts for replicated-output, round-robin contraction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import prod

from .contraction import (
    _dynamic_path_from_pair_steps,
    _internal_slice_candidates,
    _normalize_sliced_labels,
    _pair_steps_from_dynamic_path,
    _slice_nodes,
)
from .models import PairContractionStep, TensorNetworkNode, TensorNetworkSlicingPlan
from .path_search import _label_dims, _path_score
from .planning import ContractionCosts, ContractionTree, SliceFinder


def _rank_cuts(
    finder: SliceFinder, candidates: Sequence[int], world_size: int, max_slices: int
) -> tuple[int, ...]:
    """Keep one low-cost prefix per attainable slice count until all ranks work.

    This evaluates every single cut. Multi-cut choices are heuristic since
    equal-count prefixes can interact differently with later indices.
    """

    def score(cost: ContractionCosts) -> tuple[int, int, int | float, int]:
        waves = (cost.nslices + world_size - 1) // world_size
        return waves * cost.flops, cost.total_flops, cost.size, cost.nslices

    frontier: dict[int, tuple[tuple[int, ...], ContractionCosts]] = {
        1: ((), finder.cost0)
    }
    for label in sorted(candidates):
        # Like SliceFinder.trial, materialize zero write savings before removal.
        # First-step reductions can eliminate an index without writing it.
        dim = finder.cost0.size_dict[label]
        if dim <= 1:
            continue
        for count, (cuts, cost) in tuple(frontier.items()):
            if count >= world_size or count * dim > max_slices:
                continue
            _ = cost.write_reductions[label]
            trial = cost.remove(label)
            old = frontier.get(trial.nslices)
            if old is None or score(trial) < score(old[1]):
                frontier[trial.nslices] = (cuts + (label,), trial)
    valid = [item for count, item in frontier.items() if count >= world_size]
    if not valid:
        raise ValueError(
            "no internal cuts provide one slice per rank within max_slices"
        )
    return min(valid, key=lambda item: score(item[1]))[0]


def plan_rank_slices(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    steps: Sequence[PairContractionStep],
    *,
    world_size: int,
    max_slices: int = 4096,
    sliced_labels: Sequence[int] | None = None,
) -> TensorNetworkSlicingPlan:
    """Select cuts and rebuild the executable pair steps in the original order."""
    if not 1 <= world_size <= max_slices or len(nodes) < 2:
        raise ValueError("need two nodes and 1 <= world_size <= max_slices")
    dims = _label_dims(nodes)
    path = _dynamic_path_from_pair_steps(nodes, steps)
    if sliced_labels is None:
        make_tree: Callable[..., ContractionTree] = ContractionTree.from_path
        tree = make_tree(
            tuple(node.labels for node in nodes), tuple(output_labels), dims, path=path
        )
        finder = SliceFinder(tree, target_slices=world_size, allow_outer=False)
        labels = _rank_cuts(
            finder,
            _internal_slice_candidates(nodes, output_labels),
            world_size,
            max_slices,
        )
    else:
        labels = _normalize_sliced_labels(nodes, output_labels, sliced_labels)
    shape = tuple(dims[label] for label in labels)
    count = prod(shape)
    if not world_size <= count <= max_slices:
        raise ValueError("need at least one slice per rank and at most max_slices")
    sample = _slice_nodes(nodes, dict.fromkeys(labels, 0))
    sliced_steps = _pair_steps_from_dynamic_path(sample, output_labels, path)
    peak, cost, _ = _path_score(sliced_steps)
    baseline = _path_score(steps)[1]
    width = max(node.tensor.element_size() for node in nodes)
    return TensorNetworkSlicingPlan(
        sliced_labels=labels,
        slice_shape=shape,
        n_slices=count,
        per_slice_cost=cost,
        total_estimated_cost=cost * count,
        peak_size=peak,
        baseline_estimated_cost=baseline,
        recomputation_factor=cost * count / baseline,
        element_size_bytes=width,
        peak_bytes=peak * width,
        contraction_path=sliced_steps,
        contraction_path_source=(
            "rank_slice_finder" if sliced_labels is None else "fixed_rank_cuts"
        ),
    )
