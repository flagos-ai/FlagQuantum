"""Select internal cuts for replicated-output, round-robin contraction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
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


def _refine_path(
    sample: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    path: tuple[tuple[int, int], ...],
    iterations: int,
) -> tuple[tuple[int, int], ...]:
    """Reoptimize six-leaf subtrees with the selected bonds removed."""
    make_tree: Callable[..., ContractionTree] = ContractionTree.from_path
    tree = make_tree(
        tuple(node.labels for node in sample),
        tuple(output_labels),
        _label_dims(sample),
        path=path,
    )
    refine: Callable[..., ContractionTree] = tree.subtree_reconfigure
    refined = refine(subtree_size=6, maxiter=iterations, minimize="flops", seed=0)
    extract: Callable[[], tuple[tuple[int, int], ...]] = refined.get_path
    return tuple(extract())


def plan_reconfigured_slices(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    steps: Sequence[PairContractionStep],
    *,
    world_size: int,
    max_slices: int = 4096,
    iterations: int = 12,
) -> TensorNetworkSlicingPlan:
    """Reconfigure after slicing, then reconsider cuts on the lifted pair order."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    initial = plan_rank_slices(
        nodes, output_labels, steps, world_size=world_size, max_slices=max_slices
    )
    if len(nodes) <= 2:
        return initial
    sample = _slice_nodes(nodes, dict.fromkeys(initial.sliced_labels, 0))
    path = _dynamic_path_from_pair_steps(sample, initial.contraction_path)
    proposal = _refine_path(sample, output_labels, path, iterations)
    if proposal == path:
        return initial
    # Selecting an index changes axes but preserves all leaf positions.
    lifted = _pair_steps_from_dynamic_path(nodes, output_labels, proposal)

    def metrics(plan: TensorNetworkSlicingPlan) -> tuple[int, int, int, int]:
        waves = (plan.n_slices + world_size - 1) // world_size
        return (
            waves * plan.per_slice_cost,
            plan.total_estimated_cost,
            plan.peak_size,
            waves * _path_score(plan.contraction_path)[2],
        )

    best = initial
    limits = metrics(initial)
    for labels in (initial.sliced_labels, None):
        candidate = plan_rank_slices(
            nodes,
            output_labels,
            lifted,
            world_size=world_size,
            max_slices=max_slices,
            sliced_labels=labels,
        )
        costs = metrics(candidate)
        if costs < metrics(best) and all(
            a <= b for a, b in zip(costs, limits, strict=True)
        ):
            best = candidate
    if best is initial:
        return initial
    return replace(
        best,
        baseline_estimated_cost=initial.baseline_estimated_cost,
        recomputation_factor=best.total_estimated_cost
        / initial.baseline_estimated_cost,
        contraction_path_source="rank_slice_subtree",
    )
