"""Native tensor network data structures and contraction runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import product
from math import prod
from typing import Any, TypeVar

import torch

from .models import (
    PairContractionStep,
    TensorNetworkContractionProfile,
    TensorNetworkNode,
    TensorNetworkSlicingPlan,
)
from .path_search import (
    _QUALITY_MULTISTART_PATH_CACHE,
    _contract_nodes_beam,
    _contract_nodes_greedy,
    _contract_nodes_optimal,
    _contract_nodes_quality_multistart,
    _contract_nodes_quality_reconfigured,
    _dry_run_tensor,
    _label_counts,
    _label_dims,
    _linearize_contraction_tree,
    _Node,
    _product,
    _profile_cache_key,
    _quality_multistart_cache_key,
    _SearchNode,
    _tree_from_steps,
)
from .planner_backend import search_contraction_plan
from .stages import execute_pair_steps as _execute_pair_steps

_CONTRACTION_PROFILE_CACHE: dict[tuple[Any, ...], TensorNetworkContractionProfile] = {}


_SliceNode = TypeVar("_SliceNode", TensorNetworkNode, _SearchNode)


def _slice_nodes(
    nodes: Sequence[_SliceNode],
    assignments: Mapping[int, int],
) -> tuple[_SliceNode, ...]:
    sliced_nodes: list[_SliceNode] = []
    cuts = set(assignments)
    for node in nodes:
        # Both node types are immutable. Most gates do not touch a cut.
        if cuts.isdisjoint(node.labels):
            sliced_nodes.append(node)
            continue
        tensor = node.tensor
        labels = list(node.labels)
        for label, value in assignments.items():
            while label in labels:
                axis = labels.index(label)
                tensor = tensor.select(axis, int(value))
                labels.pop(axis)
        sliced_nodes.append(replace(node, tensor=tensor, labels=tuple(labels)))
    return tuple(sliced_nodes)


def _canonicalize_unit_extent_nodes(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
) -> tuple[tuple[TensorNetworkNode, ...], tuple[int, ...]]:
    """Remove mathematically inert size-one axes and absorb scalar nodes."""

    dims = _label_dims(nodes)
    normalized: list[TensorNetworkNode] = []
    scalar: torch.Tensor | None = None
    for node in nodes:
        tensor = node.tensor
        labels: list[int] = []
        for axis in range(tensor.ndim - 1, -1, -1):
            if int(tensor.shape[axis]) == 1:
                tensor = tensor.select(axis, 0)
            else:
                labels.insert(0, int(node.labels[axis]))
        if tensor.ndim == 0:
            scalar = tensor if scalar is None else scalar * tensor
            continue
        normalized.append(
            TensorNetworkNode(
                tensor=tensor,
                labels=tuple(labels),
                name=node.name,
                metadata=node.metadata,
            )
        )
    if not normalized:
        if scalar is None:
            raise ValueError("cannot canonicalize an empty tensor network")
        normalized.append(TensorNetworkNode(tensor=scalar, labels=(), name="scalar"))
    elif scalar is not None:
        first = normalized[0]
        normalized[0] = TensorNetworkNode(
            tensor=first.tensor * scalar,
            labels=first.labels,
            name=first.name,
            metadata=first.metadata,
        )
    normalized_output = tuple(
        int(label) for label in output_labels if int(dims[label]) != 1
    )
    return tuple(normalized), normalized_output


def _internal_slice_candidates(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
) -> tuple[int, ...]:
    output_set = set(output_labels)
    counts = _label_counts(nodes)
    return tuple(
        label
        for label, count in counts.items()
        if count >= 2 and label not in output_set
    )


_SLICED_INNER_ORDERS = {
    "sliced": "greedy",
    "auto_sliced": "greedy",
    "beam_sliced": "beam",
    "quality_sliced": "quality_multistart",
}


def contract_nodes_with_byte_budget(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    max_peak_bytes: int,
    contraction_strategy: str = "quality_multistart",
    max_slices: int | None = 4096,
    max_recomputation_factor: float | None = 64.0,
) -> tuple[torch.Tensor, TensorNetworkSlicingPlan]:
    """Contract a network under a declared peak budget, or refuse to.

    The declared budget is a hard peak, not a hint: the planner picks the slices
    that hold the peak inside it and raises when no slicing can, so a run admitted
    against a capacity never contracts past it. This adds the second half of that
    refusal, which is the reason a budget can be unaffordable even when it is
    reachable: a peak met only by slicing into a number of terms that dwarfs the
    memory it saves. The plan's economics are checked before any slice runs, so an
    impossible budget ends in a bounded preflight error rather than a run that
    looks like it has hung — on an eight-qubit bra-operator-ket network a 128-byte
    budget needs 131072 whole-network contractions to save 524288 bytes.

    ``contraction_strategy`` is the order *inside* each slice, taken either as a
    slicing family name or directly. A budget cannot be met by the caller's
    unsliced order alone, so this is where an order request is resolved: a slicing
    family keeps its own inner order, and any other order is contracted in
    ``quality_multistart`` order inside each slice because that is the only inner
    order whose slicing search is affordable — the ``greedy`` search explores each
    candidate slice set with a fresh dry-run contraction, which on a 75-node
    expectation network costs minutes before it produces a plan.
    """

    inner = _SLICED_INNER_ORDERS.get(contraction_strategy, "quality_multistart")
    if inner not in {"greedy", "beam", "quality_multistart"}:
        raise ValueError(
            "the order inside each slice must be 'greedy', 'beam', or "
            "'quality_multistart'."
        )
    if int(max_peak_bytes) < 1:
        raise ValueError("max_peak_bytes must be a positive byte count")
    slicing = _build_slicing_plan(
        nodes,
        output_labels,
        max_intermediate_bytes=int(max_peak_bytes),
        contraction_strategy=inner,
    )
    slicing.validate_economics(
        max_slices=max_slices,
        max_recomputation_factor=max_recomputation_factor,
    )
    result, _ = _contract_nodes_sliced(
        nodes,
        output_labels,
        max_intermediate_bytes=int(max_peak_bytes),
        sliced_labels=slicing.sliced_labels,
        contraction_strategy=inner,
    )
    return result, slicing


def _cost_for_sliced_labels(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    labels: Sequence[int],
    *,
    contraction_strategy: str = "greedy",
    beam_width: int = 8,
) -> dict[str, int]:
    subnodes = _slice_nodes(nodes, dict.fromkeys(labels, 0))
    dims = _label_dims(subnodes)
    output_size = _product(dims[label] for label in output_labels)
    if contraction_strategy == "beam":
        _, steps = _contract_nodes_beam(
            subnodes, output_labels, dry_run=True, beam_width=beam_width
        )
    elif contraction_strategy == "quality_multistart":
        steps = _contract_nodes_quality_multistart(subnodes, output_labels)
    else:
        _, steps = _contract_nodes_greedy(subnodes, output_labels, dry_run=True)
    return {
        "estimated_cost": sum(step.estimated_cost for step in steps),
        "peak_size": max(
            (step.intermediate_size for step in steps),
            default=output_size,
        ),
    }


def _pair_steps_from_dynamic_path(
    nodes: Sequence[_Node],
    output_labels: Sequence[int],
    path: Sequence[Sequence[int]],
) -> tuple[PairContractionStep, ...]:
    """Convert a dynamic pair-position path into stable FlagQuantum steps."""

    return _pair_steps(nodes, output_labels, path, fixed_slots=False)


def _pair_steps(
    nodes: Sequence[_Node],
    output_labels: Sequence[int],
    path: Sequence[Sequence[int]],
    *,
    fixed_slots: bool,
) -> tuple[PairContractionStep, ...]:
    """Read either live positions or append-only tree slots in merge order."""
    consumed = bytearray(len(nodes) + len(path)) if fixed_slots else None
    dims: dict[int, int] = {}
    counts: dict[int, int] = {}
    for node in nodes:
        labels = node.labels
        shape = node.tensor.shape
        if len(labels) != len(shape):
            raise ValueError(
                f"Tensor-network node {node.name!r} has {len(labels)} labels "
                f"for {len(shape)} dimensions."
            )
        for label, dim in zip(labels, shape, strict=True):
            dim = int(dim)
            if label in dims and dims[label] != dim:
                raise ValueError(
                    f"Inconsistent dimension for tensor-network label {label}."
                )
            dims[label] = dim
            counts[label] = counts.get(label, 0) + 1
    active = [(node.labels, node.name) for node in nodes]
    final_outputs = set(int(label) for label in output_labels)
    steps: list[PairContractionStep] = []
    append_step = steps.append
    dims_get = dims.__getitem__
    for step_index, pair in enumerate(path):
        if len(pair) != 2:
            raise ValueError("contraction path entries require exactly two positions")
        left_index, right_index = (int(pair[0]), int(pair[1]))
        if not (
            0 <= left_index < len(active)
            and 0 <= right_index < len(active)
            and left_index != right_index
        ):
            raise ValueError("contraction path position is out of range")
        if consumed is not None:
            if consumed[left_index] or consumed[right_index]:
                raise ValueError("contraction requires two live operands")
            consumed[left_index] = consumed[right_index] = 1
        left_labels, left_name = active[left_index]
        right_labels, right_name = active[right_index]
        union_labels = tuple(dict.fromkeys(left_labels + right_labels))
        outputs: list[int] = []
        append_output = outputs.append
        for label in union_labels:
            if label in final_outputs:
                append_output(label)
                continue
            count = counts[label]
            if count != 1 and (
                count != 2 or label not in left_labels or label not in right_labels
            ):
                append_output(label)
        pair_outputs = tuple(outputs)
        output_shape = tuple(map(dims_get, pair_outputs))
        cost = prod(map(dims_get, union_labels))
        intermediate = prod(output_shape)
        # Pair outputs keep the original extents. Only the two operands and
        # their replacement change the live label counts.
        step = object.__new__(PairContractionStep)
        object.__setattr__(
            step,
            "__dict__",
            {
                "step": step_index,
                "left": left_name,
                "right": right_name,
                "left_labels": left_labels,
                "right_labels": right_labels,
                "output_labels": pair_outputs,
                "output_shape": output_shape,
                "estimated_cost": cost,
                "intermediate_size": intermediate,
            },
        )
        append_step(step)
        for label in left_labels:
            counts[label] -= 1
        for label in right_labels:
            counts[label] -= 1
        for label in pair_outputs:
            counts[label] += 1
        if consumed is None:
            high, low = (
                (left_index, right_index)
                if left_index > right_index
                else (right_index, left_index)
            )
            active.pop(high)
            active.pop(low)
        active.append((pair_outputs, f"({left_name},{right_name})"))
    if len(nodes) - len(steps) != 1:
        raise ValueError("contraction path did not reduce the network to one value")
    return tuple(steps)


def _dynamic_path_from_pair_steps(
    nodes: Sequence[TensorNetworkNode],
    steps: Sequence[PairContractionStep],
) -> tuple[tuple[int, int], ...]:
    active: list[_Node] = list(nodes)
    path: list[tuple[int, int]] = []
    for step in steps:
        left_index = next(
            (
                index
                for index, node in enumerate(active)
                if node.name == step.left and node.labels == step.left_labels
            ),
            None,
        )
        right_index = next(
            (
                index
                for index, node in enumerate(active)
                if index != left_index
                and node.name == step.right
                and node.labels == step.right_labels
            ),
            None,
        )
        if left_index is None or right_index is None:
            raise ValueError(
                "external contraction path does not match its source graph"
            )
        path.append((left_index, right_index))
        for index in sorted((left_index, right_index), reverse=True):
            active.pop(index)
        active.append(
            _SearchNode(
                tensor=_dry_run_tensor(step.output_shape, nodes[0].tensor),
                labels=step.output_labels,
                name=f"({step.left},{step.right})",
            )
        )
    return tuple(path)


def _reslice_external_slicing_plan(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    slicing: TensorNetworkSlicingPlan,
    *,
    target_slices: int,
) -> TensorNetworkSlicingPlan:
    """Increase path parallelism while retaining the imported contraction order."""

    if target_slices < 1:
        raise ValueError("target_slices must be positive")
    if not slicing.contraction_path:
        raise ValueError("external reslicing requires an embedded contraction path")
    if slicing.n_slices >= int(target_slices):
        return slicing
    if slicing.canonicalize_unit_extent_labels:
        nodes, output_labels = _canonicalize_unit_extent_nodes(nodes, output_labels)
    dims = _label_dims(nodes)
    selected = list(slicing.sliced_labels)
    initial_subnodes = _slice_nodes(nodes, dict.fromkeys(selected, 0))
    dynamic_path = _dynamic_path_from_pair_steps(
        initial_subnodes,
        slicing.contraction_path,
    )
    candidates = set(_internal_slice_candidates(nodes, output_labels)) - set(selected)
    best_steps = slicing.contraction_path
    while candidates and _product(dims[label] for label in selected) < int(
        target_slices
    ):
        best: (
            tuple[tuple[int, int, int], int, tuple[PairContractionStep, ...]] | None
        ) = None
        for label in candidates:
            trial_labels = selected + [label]
            subnodes = _slice_nodes(nodes, dict.fromkeys(trial_labels, 0))
            trial_steps = _pair_steps_from_dynamic_path(
                subnodes,
                output_labels,
                dynamic_path,
            )
            trial_slices = _product(dims[item] for item in trial_labels)
            trial_cost = sum(step.estimated_cost for step in trial_steps) * trial_slices
            trial_peak = max(
                (step.intermediate_size for step in trial_steps),
                default=1,
            )
            score = (trial_cost, trial_peak, int(label))
            if best is None or score < best[0]:
                best = (score, int(label), trial_steps)
        if best is None:
            break
        _, chosen, best_steps = best
        selected.append(chosen)
        candidates.remove(chosen)
    slice_shape = tuple(dims[label] for label in selected)
    n_slices = _product(slice_shape)
    if n_slices < int(target_slices):
        raise ValueError(
            f"external path can expose only {n_slices} slices, below target {target_slices}"
        )
    per_slice_cost = sum(step.estimated_cost for step in best_steps)
    peak_size = max((step.intermediate_size for step in best_steps), default=1)
    return replace(
        slicing,
        sliced_labels=tuple(selected),
        slice_shape=slice_shape,
        n_slices=n_slices,
        per_slice_cost=per_slice_cost,
        total_estimated_cost=per_slice_cost * n_slices,
        peak_size=peak_size,
        recomputation_factor=(
            float(per_slice_cost * n_slices) / float(slicing.baseline_estimated_cost)
            if slicing.baseline_estimated_cost
            else 1.0
        ),
        peak_bytes=peak_size * slicing.element_size_bytes,
        contraction_path=best_steps,
        contraction_path_source=f"{slicing.contraction_path_source}+adaptive_reslice",
    )


def _cotengra_slicing_plan(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    target_peak_elements: int,
    max_repeats: int = 16,
    minimize: str = "write",
    parallel: bool | int | str = False,
    methods: Sequence[str] | str | None = None,
    seed: int = 0,
    target_slices: int | None = None,
    planner_backend: str | None = None,
) -> TensorNetworkSlicingPlan:
    """Jointly search a bounded contraction tree and slicing.

    The search is delegated to ``planner_backend`` (``"native"`` by
    default, or the ``FLAGQUANTUM_TN_PLANNER_BACKEND`` environment variable).
    With the native backend this function performs no cotengra import and no
    real tensor arithmetic while planning.
    """

    result = search_contraction_plan(
        nodes,
        output_labels,
        target_peak_elements=int(target_peak_elements),
        max_repeats=int(max_repeats),
        minimize=str(minimize),
        parallel=parallel,
        methods=methods,
        seed=int(seed),
        target_slices=target_slices,
        planner_backend=planner_backend,
    )
    output_labels = result.output_labels
    dims = _label_dims(result.nodes)
    sliced_labels = _normalize_sliced_labels(
        result.nodes,
        output_labels,
        result.sliced_labels,
    )
    slice_shape = tuple(dims[label] for label in sliced_labels)
    n_slices = _product(slice_shape) if slice_shape else 1
    subnodes = _slice_nodes(result.nodes, dict.fromkeys(sliced_labels, 0))
    steps = _pair_steps_from_dynamic_path(
        subnodes,
        output_labels,
        result.dynamic_path,
    )
    peak_size = max(
        (step.intermediate_size for step in steps),
        default=_product(dims[label] for label in output_labels),
    )
    per_slice_cost = sum(step.estimated_cost for step in steps)
    if peak_size > int(target_peak_elements):
        raise RuntimeError(
            "the planner returned a contraction path above the requested peak budget"
        )
    element_size = result.element_size
    baseline_cost = result.baseline_cost
    total_cost = per_slice_cost * n_slices
    return TensorNetworkSlicingPlan(
        sliced_labels=sliced_labels,
        slice_shape=slice_shape,
        n_slices=n_slices,
        per_slice_cost=per_slice_cost,
        total_estimated_cost=total_cost,
        peak_size=peak_size,
        target_peak_size=int(target_peak_elements),
        baseline_estimated_cost=baseline_cost,
        recomputation_factor=(
            float(total_cost) / float(baseline_cost) if baseline_cost else 1.0
        ),
        budget_satisfied=True,
        element_size_bytes=element_size,
        peak_bytes=peak_size * element_size,
        target_peak_bytes=int(target_peak_elements) * element_size,
        contraction_path=steps,
        contraction_path_source=result.contraction_path_source,
        canonicalize_unit_extent_labels=True,
    )


def _profile_from_steps(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    strategy: str,
    steps: Sequence[PairContractionStep],
    n_slices: int = 1,
    sliced_labels: Sequence[int] = (),
) -> TensorNetworkContractionProfile:
    dims = _label_dims(nodes)
    output_size = _product(dims[label] for label in output_labels)
    peak_size = max((step.intermediate_size for step in steps), default=output_size)
    return TensorNetworkContractionProfile(
        strategy=strategy,
        estimated_cost=sum(step.estimated_cost for step in steps) * int(n_slices),
        peak_size=peak_size,
        n_steps=len(steps),
        output_size=output_size,
        n_slices=int(n_slices),
        sliced_labels=tuple(int(label) for label in sliced_labels),
        total_intermediate_size=sum(step.intermediate_size for step in steps)
        * int(n_slices),
    )


def _contraction_profile(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    strategy: str = "greedy",
    max_intermediate_size: int | None = None,
    max_intermediate_bytes: int | None = None,
    sliced_labels: Sequence[int] | None = None,
    beam_width: int = 8,
) -> TensorNetworkContractionProfile:
    cache_key = _profile_cache_key(
        nodes,
        output_labels,
        strategy=strategy,
        max_intermediate_size=max_intermediate_size,
        max_intermediate_bytes=max_intermediate_bytes,
        sliced_labels=sliced_labels,
        beam_width=beam_width,
    )
    cached = _CONTRACTION_PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if strategy == "einsum":
        dims = _label_dims(nodes)
        profile = TensorNetworkContractionProfile(
            strategy="einsum",
            estimated_cost=_product(dims.values()),
            peak_size=max((node.tensor.numel() for node in nodes), default=0),
            n_steps=max(0, len(nodes) - 1),
            output_size=_product(dims[label] for label in output_labels),
        )
        _CONTRACTION_PROFILE_CACHE[cache_key] = profile
        return profile
    if strategy in {"sliced", "auto_sliced", "beam_sliced", "quality_sliced"}:
        sliced_strategy = {
            "beam_sliced": "beam",
            "quality_sliced": "quality_multistart",
        }.get(strategy, "greedy")
        slicing = _build_slicing_plan(
            nodes,
            output_labels,
            max_intermediate_size=max_intermediate_size,
            max_intermediate_bytes=max_intermediate_bytes,
            sliced_labels=sliced_labels,
            contraction_strategy=sliced_strategy,
            beam_width=beam_width,
        )
        profile = TensorNetworkContractionProfile(
            strategy=strategy,
            estimated_cost=slicing.total_estimated_cost,
            peak_size=slicing.peak_size,
            n_steps=max(0, len(nodes) - 1),
            output_size=_product(_label_dims(nodes)[label] for label in output_labels),
            n_slices=slicing.n_slices,
            sliced_labels=slicing.sliced_labels,
            total_intermediate_size=slicing.peak_size * slicing.n_slices,
            contraction_path_source=slicing.contraction_path_source,
        )
        _CONTRACTION_PROFILE_CACHE[cache_key] = profile
        return profile
    if strategy == "beam":
        _, steps = _contract_nodes_beam(
            nodes, output_labels, dry_run=True, beam_width=beam_width
        )
        profile = _profile_from_steps(
            nodes, output_labels, strategy=strategy, steps=steps
        )
        _CONTRACTION_PROFILE_CACHE[cache_key] = profile
        return profile
    if strategy == "quality_multistart":
        steps = _contract_nodes_quality_multistart(nodes, output_labels)
        profile = _profile_from_steps(
            nodes, output_labels, strategy=strategy, steps=steps
        )
        _CONTRACTION_PROFILE_CACHE[cache_key] = profile
        return profile
    if strategy == "quality_reconfigured":
        steps = _contract_nodes_quality_reconfigured(nodes, output_labels)
        profile = _profile_from_steps(
            nodes, output_labels, strategy=strategy, steps=steps
        )
        _CONTRACTION_PROFILE_CACHE[cache_key] = profile
        return profile
    if strategy == "optimal":
        _, steps = _contract_nodes_optimal(nodes, output_labels, dry_run=True)
        profile = _profile_from_steps(
            nodes, output_labels, strategy=strategy, steps=steps
        )
        _CONTRACTION_PROFILE_CACHE[cache_key] = profile
        return profile
    if strategy not in {"greedy", "memory_greedy", "quality_greedy"}:
        raise ValueError(
            "strategy must be 'greedy', 'memory_greedy', 'quality_greedy', 'quality_multistart', 'quality_reconfigured', 'beam', 'optimal', 'einsum', 'sliced', 'auto_sliced', or 'beam_sliced'."
        )
    objective = {
        "greedy": "balanced",
        "memory_greedy": "memory",
        "quality_greedy": "quality",
    }[strategy]
    _, steps = _contract_nodes_greedy(
        nodes, output_labels, dry_run=True, objective=objective
    )
    profile = _profile_from_steps(nodes, output_labels, strategy=strategy, steps=steps)
    _CONTRACTION_PROFILE_CACHE[cache_key] = profile
    return profile


def _normalize_sliced_labels(
    nodes: Sequence[_Node],
    output_labels: Sequence[int],
    sliced_labels: Sequence[int],
) -> tuple[int, ...]:
    dims = _label_dims(nodes)
    output_set = set(output_labels)
    normalized = tuple(dict.fromkeys(int(label) for label in sliced_labels))
    missing = [label for label in normalized if label not in dims]
    if missing:
        raise ValueError(f"Cannot slice unknown tensor-network labels: {missing}.")
    public = [label for label in normalized if label in output_set]
    if public:
        raise ValueError(f"Cannot slice output tensor-network labels: {public}.")
    return normalized


def _auto_slice_labels(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    max_intermediate_size: int,
    *,
    contraction_strategy: str = "greedy",
    beam_width: int = 8,
) -> tuple[int, ...]:
    if contraction_strategy == "quality_multistart":
        return _auto_slice_labels_from_peak(
            nodes,
            output_labels,
            max_intermediate_size,
        )
    selected: list[int] = []
    candidates = list(_internal_slice_candidates(nodes, output_labels))
    dims = _label_dims(nodes)
    current = _cost_for_sliced_labels(
        nodes,
        output_labels,
        selected,
        contraction_strategy=contraction_strategy,
        beam_width=beam_width,
    )
    while candidates and current["peak_size"] > max_intermediate_size:
        best: tuple[int, int, int] | None = None
        for label in candidates:
            trial_labels = selected + [label]
            trial = _cost_for_sliced_labels(
                nodes,
                output_labels,
                trial_labels,
                contraction_strategy=contraction_strategy,
                beam_width=beam_width,
            )
            n_slices = _product(dims[item] for item in trial_labels)
            score = (
                trial["peak_size"],
                trial["estimated_cost"] * n_slices,
                label,
            )
            if best is None or score < best:
                best = score
        if best is None:
            break
        chosen = best[-1]
        selected.append(chosen)
        candidates.remove(chosen)
        current = _cost_for_sliced_labels(
            nodes,
            output_labels,
            selected,
            contraction_strategy=contraction_strategy,
            beam_width=beam_width,
        )
    return tuple(selected)


def _parallel_slice_labels(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    world_size: int,
) -> tuple[int, ...]:
    """Choose slice axes that minimize rank-local contraction work."""

    target_slices = max(1, int(world_size))
    if target_slices == 1:
        return ()
    selected: list[int] = []
    candidates = set(_internal_slice_candidates(nodes, output_labels))
    dims = _label_dims(nodes)
    baseline_steps = _contract_nodes_quality_multistart(nodes, output_labels)
    contraction_tree = _tree_from_steps(nodes, baseline_steps)
    current_steps = baseline_steps
    n_slices = 1
    while candidates and n_slices < target_slices:
        best: tuple[tuple[int, int, int, int], int] | None = None
        for label in candidates:
            dimension = dims[label]
            per_slice_cost = sum(
                (
                    (step.estimated_cost + dimension - 1) // dimension
                    if label in step.left_labels or label in step.right_labels
                    else step.estimated_cost
                )
                for step in current_steps
            )
            peak_size = max(
                (
                    (
                        (step.intermediate_size + dimension - 1) // dimension
                        if label in step.output_labels
                        else step.intermediate_size
                    )
                    for step in current_steps
                ),
                default=1,
            )
            trial_slices = n_slices * dimension
            waves = (trial_slices + target_slices - 1) // target_slices
            rank_cost = per_slice_cost * waves
            total_cost = per_slice_cost * trial_slices
            score = (
                rank_cost,
                total_cost,
                peak_size,
                label,
            )
            candidate = (score, label)
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            break
        chosen = best[1]
        selected.append(chosen)
        candidates.remove(chosen)
        n_slices *= dims[chosen]
        subnodes = _slice_nodes(nodes, dict.fromkeys(selected, 0))
        current_steps = _linearize_contraction_tree(
            contraction_tree,
            subnodes,
            output_labels,
        )
    if n_slices < target_slices:
        raise ValueError(
            f"cannot create {target_slices} parallel slices from internal TN edges"
        )
    final_nodes = _slice_nodes(nodes, dict.fromkeys(selected, 0))
    _QUALITY_MULTISTART_PATH_CACHE[
        _quality_multistart_cache_key(final_nodes, output_labels)
    ] = current_steps
    return tuple(selected)


def _auto_slice_labels_from_peak(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    max_intermediate_size: int,
) -> tuple[int, ...]:
    """Choose a memory-feasible fixed-tree slice set with bounded overhead."""

    selected: list[int] = []
    internal = set(_internal_slice_candidates(nodes, output_labels))
    original_dims = _label_dims(nodes)
    baseline_steps = _contract_nodes_quality_multistart(nodes, output_labels)
    contraction_tree = _tree_from_steps(nodes, baseline_steps)
    max_sliced_labels = 64
    final_nodes: tuple[TensorNetworkNode, ...] = tuple(nodes)
    final_steps = baseline_steps
    for _ in range(max_sliced_labels + 1):
        subnodes = _slice_nodes(nodes, dict.fromkeys(selected, 0))
        steps = _linearize_contraction_tree(
            contraction_tree,
            subnodes,
            output_labels,
        )
        output_size = _product(_label_dims(subnodes)[label] for label in output_labels)
        peak_size = max(
            (step.intermediate_size for step in steps),
            default=output_size,
        )
        peak_size = max(output_size, peak_size)
        if peak_size <= max_intermediate_size:
            _QUALITY_MULTISTART_PATH_CACHE[
                _quality_multistart_cache_key(subnodes, output_labels)
            ] = steps
            return tuple(selected)

        # Only labels active in an oversized intermediate can improve the
        # current feasibility frontier.  Project each candidate through the
        # same tree, then minimize exact peak first and replicated FLOPs second.
        candidates = {
            label
            for step in steps
            if step.intermediate_size > int(max_intermediate_size)
            for label in step.output_labels
            if (
                label in internal and label not in selected and original_dims[label] > 1
            )
        }
        best: (
            tuple[
                tuple[int, int, int],
                int,
            ]
            | None
        ) = None
        for label in candidates:
            trial_labels = (*selected, label)
            dimension = original_dims[label]
            trial_peak = max(
                (
                    (
                        (step.intermediate_size + dimension - 1) // dimension
                        if label in step.output_labels
                        else step.intermediate_size
                    )
                    for step in steps
                ),
                default=output_size,
            )
            per_slice_cost = sum(
                (
                    (step.estimated_cost + dimension - 1) // dimension
                    if label in step.left_labels or label in step.right_labels
                    else step.estimated_cost
                )
                for step in steps
            )
            n_slices = _product(original_dims[item] for item in trial_labels)
            total_cost = per_slice_cost * n_slices
            candidate = (
                (trial_peak, total_cost, label),
                label,
            )
            if best is None or candidate[0] < best[0]:
                best = candidate
        if best is None:
            break
        _, chosen = best
        selected.append(chosen)
        final_nodes = _slice_nodes(nodes, dict.fromkeys(selected, 0))
        final_steps = _linearize_contraction_tree(
            contraction_tree,
            final_nodes,
            output_labels,
        )
    final_peak = max(
        (step.intermediate_size for step in final_steps),
        default=_product(_label_dims(final_nodes)[label] for label in output_labels),
    )
    if final_peak > max_intermediate_size:
        _QUALITY_MULTISTART_PATH_CACHE[
            _quality_multistart_cache_key(final_nodes, output_labels)
        ] = final_steps
        return tuple(selected)
    _QUALITY_MULTISTART_PATH_CACHE[
        _quality_multistart_cache_key(final_nodes, output_labels)
    ] = final_steps
    return tuple(selected)


def _build_slicing_plan(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    max_intermediate_size: int | None = None,
    max_intermediate_bytes: int | None = None,
    sliced_labels: Sequence[int] | None = None,
    contraction_strategy: str = "quality_multistart",
    beam_width: int = 8,
) -> TensorNetworkSlicingPlan:
    if contraction_strategy not in {"greedy", "beam", "quality_multistart"}:
        raise ValueError(
            "contraction_strategy must be 'greedy', 'beam', or 'quality_multistart'."
        )
    if max_intermediate_size is not None and int(max_intermediate_size) < 1:
        raise ValueError("max_intermediate_size must be >= 1 element.")
    if max_intermediate_bytes is not None and int(max_intermediate_bytes) < 1:
        raise ValueError("max_intermediate_bytes must be >= 1 byte.")
    element_size_bytes = max(
        (int(node.tensor.element_size()) for node in nodes),
        default=1,
    )
    byte_limited_size: int | None = None
    if max_intermediate_bytes is not None:
        byte_limited_size = int(max_intermediate_bytes) // element_size_bytes
        if byte_limited_size < 1:
            raise ValueError(
                f"max_intermediate_bytes={int(max_intermediate_bytes)} cannot hold "
                f"one {element_size_bytes}-byte tensor element."
            )
    effective_max_size = max_intermediate_size
    if byte_limited_size is not None:
        effective_max_size = (
            byte_limited_size
            if effective_max_size is None
            else min(int(effective_max_size), byte_limited_size)
        )
    dims = _label_dims(nodes)
    baseline = _cost_for_sliced_labels(
        nodes,
        output_labels,
        (),
        contraction_strategy=contraction_strategy,
        beam_width=beam_width,
    )
    if sliced_labels is None:
        labels: tuple[int, ...] = ()
        if effective_max_size is not None:
            labels = _auto_slice_labels(
                nodes,
                output_labels,
                int(effective_max_size),
                contraction_strategy=contraction_strategy,
                beam_width=beam_width,
            )
    else:
        labels = _normalize_sliced_labels(nodes, output_labels, sliced_labels)
    slice_shape = tuple(dims[label] for label in labels)
    n_slices = _product(slice_shape) if slice_shape else 1
    per_slice = _cost_for_sliced_labels(
        nodes,
        output_labels,
        labels,
        contraction_strategy=contraction_strategy,
        beam_width=beam_width,
    )
    total_estimated_cost = per_slice["estimated_cost"] * n_slices
    budget_satisfied = effective_max_size is None or per_slice["peak_size"] <= int(
        effective_max_size
    )
    if effective_max_size is not None and not budget_satisfied:
        mode = "automatic" if sliced_labels is None else "explicit"
        raise ValueError(
            f"{mode} tensor-network slicing cannot satisfy "
            f"effective peak budget={int(effective_max_size)} elements; "
            f"best planned peak is {per_slice['peak_size']} elements after "
            f"{n_slices} slices."
        )
    return TensorNetworkSlicingPlan(
        sliced_labels=labels,
        slice_shape=slice_shape,
        n_slices=n_slices,
        per_slice_cost=per_slice["estimated_cost"],
        total_estimated_cost=total_estimated_cost,
        peak_size=per_slice["peak_size"],
        target_peak_size=effective_max_size,
        baseline_estimated_cost=baseline["estimated_cost"],
        recomputation_factor=(
            float(total_estimated_cost) / float(baseline["estimated_cost"])
            if baseline["estimated_cost"]
            else 1.0
        ),
        budget_satisfied=budget_satisfied,
        element_size_bytes=element_size_bytes,
        peak_bytes=per_slice["peak_size"] * element_size_bytes,
        target_peak_bytes=max_intermediate_bytes,
    )


def _contract_nodes_sliced(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    max_intermediate_size: int | None = None,
    max_intermediate_bytes: int | None = None,
    sliced_labels: Sequence[int] | None = None,
    contraction_strategy: str = "greedy",
    beam_width: int = 8,
) -> tuple[torch.Tensor, TensorNetworkSlicingPlan]:
    slicing = _build_slicing_plan(
        nodes,
        output_labels,
        max_intermediate_size=max_intermediate_size,
        max_intermediate_bytes=max_intermediate_bytes,
        sliced_labels=sliced_labels,
        contraction_strategy=contraction_strategy,
        beam_width=beam_width,
    )
    result: torch.Tensor | None = None
    if not slicing.sliced_labels:
        if contraction_strategy == "beam":
            result, _ = _contract_nodes_beam(
                nodes, output_labels, beam_width=beam_width
            )
        elif contraction_strategy == "quality_multistart":
            steps = _contract_nodes_quality_multistart(nodes, output_labels)
            result = _execute_pair_steps(nodes, output_labels, steps)
        else:
            result, _ = _contract_nodes_greedy(nodes, output_labels)
        return result, slicing

    dims = _label_dims(nodes)
    compensation: torch.Tensor | None = None
    value_ranges = [range(dims[label]) for label in slicing.sliced_labels]
    for values in product(*value_ranges):
        assignments = dict(zip(slicing.sliced_labels, values, strict=True))
        subnodes = _slice_nodes(nodes, assignments)
        if contraction_strategy == "beam":
            subtotal, _ = _contract_nodes_beam(
                subnodes, output_labels, beam_width=beam_width
            )
        elif contraction_strategy == "quality_multistart":
            steps = _contract_nodes_quality_multistart(subnodes, output_labels)
            subtotal = _execute_pair_steps(subnodes, output_labels, steps)
        else:
            subtotal, _ = _contract_nodes_greedy(subnodes, output_labels)
        if result is None:
            result = subtotal
            compensation = torch.zeros_like(subtotal)
        else:
            if compensation is None:
                raise RuntimeError("slice reduction compensation is unavailable")
            corrected = subtotal - compensation
            updated = result + corrected
            compensation = (updated - result) - corrected
            result = updated
    if result is None:
        raise ValueError("Sliced tensor network did not produce any slices.")
    return result, slicing


def _contract_nodes_with_slicing_plan(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    slicing: TensorNetworkSlicingPlan,
    *,
    assigned_values: Sequence[tuple[int, ...]] | None = None,
) -> torch.Tensor:
    """Execute an already planned native or external sliced contraction."""

    if not slicing.budget_satisfied:
        raise ValueError("cannot execute a slicing plan with an unsatisfied budget")
    source_nodes = tuple(nodes)
    source_outputs = tuple(output_labels)
    original_dims = _label_dims(source_nodes)
    original_output_shape = tuple(original_dims[label] for label in source_outputs)
    if slicing.canonicalize_unit_extent_labels:
        source_nodes, source_outputs = _canonicalize_unit_extent_nodes(
            source_nodes, source_outputs
        )
    dims = _label_dims(source_nodes)
    expected_shape = tuple(dims[label] for label in slicing.sliced_labels)
    if expected_shape != slicing.slice_shape:
        raise ValueError("slicing plan shape does not match the tensor network")
    value_ranges = [range(dims[label]) for label in slicing.sliced_labels]
    if assigned_values is not None:
        if (
            _normalize_sliced_labels(
                source_nodes, source_outputs, slicing.sliced_labels
            )
            != slicing.sliced_labels
        ):
            raise ValueError("duplicate slice labels")
        first = _slice_nodes(source_nodes, dict.fromkeys(slicing.sliced_labels, 0))
        path = _dynamic_path_from_pair_steps(first, slicing.contraction_path)
        if (
            _pair_steps_from_dynamic_path(first, source_outputs, path)
            != slicing.contraction_path
        ):
            raise ValueError("slicing plan steps do not match the tensor network")
    assignments = product(*value_ranges) if assigned_values is None else assigned_values
    result: torch.Tensor | None = None
    compensation: torch.Tensor | None = None
    for values in assignments:
        subnodes = _slice_nodes(
            source_nodes, dict(zip(slicing.sliced_labels, values, strict=True))
        )
        if slicing.contraction_path:
            subtotal = _execute_pair_steps(
                subnodes, source_outputs, slicing.contraction_path
            )
        else:
            subtotal, _ = _contract_nodes_greedy(subnodes, source_outputs)
        if result is None:
            result = subtotal
            compensation = torch.zeros_like(subtotal)
        else:
            if compensation is None:
                raise RuntimeError("slice reduction compensation is unavailable")
            corrected = subtotal - compensation
            updated = result + corrected
            compensation = (updated - result) - corrected
            result = updated
    if result is None:
        raise ValueError("sliced tensor-network contraction produced no slices")
    return result.reshape(original_output_shape)


def _clone_nodes_with_offset(
    nodes: Sequence[TensorNetworkNode],
    *,
    offset: int,
    conjugate: bool = False,
) -> tuple[TensorNetworkNode, ...]:
    out = []
    for node in nodes:
        out.append(
            TensorNetworkNode(
                tensor=torch.conj(node.tensor) if conjugate else node.tensor,
                labels=tuple(label + offset for label in node.labels),
                name=("bra:" if conjugate else "ket:") + node.name,
                metadata=node.metadata,
            )
        )
    return tuple(out)
