"""Fusion-aware topological ordering for a fixed binary contraction tree."""

from __future__ import annotations

import heapq
from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

from ._binary_search import _path_cost as _binary_path_cost
from .plan_builder import (
    GATE_PAIR_MIN_ELEMENTS,
    PairStepMeta,
    build_fused_pair_plan,
    gate_pair_launch_configuration,
)

Path = tuple[tuple[int, int], ...]

# Deterministic randomized trees that improve wavefront fusion can trade a
# bounded amount of scalar contraction work for fewer kernel launches. Peak
# memory and the number of sliced contractions remain hard constraints.
FUSION_TREE_PRODUCT_BUDGET_PERCENT = 108
FUSION_TREE_WRITE_BUDGET_PERCENT = 130

# Paired-kernel measurements on FP32 W20 show that an ordinary group-2 pair
# saves more time than a packed group-4 pair. The matching therefore uses a
# lexicographic objective: maximum cardinality first, then measured savings.
FUSION_GROUP2_GAIN = 1024
FUSION_GROUP4_PACKED_GAIN = 896
FUSION_OTHER_GAIN = 768


@dataclass(frozen=True)
class FusionEdge:
    """One parent-child interior edge eligible for wavefront pair fusion."""

    child: int
    parent: int
    c1: int
    c2: int
    n1: int
    n2: int
    group: int
    packed_n2: bool
    mid_size: int
    out_size: int


def fusion_configuration_gain(group: int, packed_n2: bool) -> int:
    """Return the empirical savings rank of one fused-pair configuration."""
    if group == 2 and not packed_n2:
        return FUSION_GROUP2_GAIN
    if group == 4 and packed_n2:
        return FUSION_GROUP4_PACKED_GAIN
    return FUSION_OTHER_GAIN


def fusion_edge_gain(edge: FusionEdge) -> int:
    """Return the empirical savings rank of one eligible fusion edge."""
    return fusion_configuration_gain(edge.group, edge.packed_n2)


def fusion_tree_within_budget(
    candidate: tuple[int, int, int],
    baseline: tuple[int, int, int],
) -> bool:
    """Apply explicit scalar-work and hard-peak budgets to a binary tree."""
    products, writes, peak = candidate
    baseline_products, baseline_writes, baseline_peak = baseline
    return (
        peak <= baseline_peak
        and products * 100 <= baseline_products * FUSION_TREE_PRODUCT_BUDGET_PERCENT
        and writes * 100 <= baseline_writes * FUSION_TREE_WRITE_BUDGET_PERCENT
    )


def tree_from_path(
    input_count: int, path: Path
) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    """Return internal-node children and every node's parent."""
    active = list(range(input_count))
    children: dict[int, tuple[int, int]] = {}
    parent: dict[int, int] = {}
    for step, (left_index, right_index) in enumerate(path):
        left = active[left_index]
        right = active[right_index]
        out = input_count + step
        children[out] = (left, right)
        parent[left] = out
        parent[right] = out
        active.pop(max(left_index, right_index))
        active.pop(min(left_index, right_index))
        active.append(out)
    return children, parent


def dynamic_path_from_tree_order(
    input_count: int,
    children: dict[int, tuple[int, int]],
    ordered_internal: list[int],
) -> Path:
    """Encode a topological internal-node order using live-list pair indices."""
    active = list(range(input_count))
    path: list[tuple[int, int]] = []
    for internal in ordered_internal:
        left, right = children[internal]
        left_index = active.index(left)
        right_index = active.index(right)
        path.append((left_index, right_index))
        active.pop(max(left_index, right_index))
        active.pop(min(left_index, right_index))
        active.append(internal)
    if len(active) != 1:
        raise RuntimeError("topological order did not contract the full tree")
    return tuple(path)


def eligible_fusion_edges(
    plan: Any,
    schedule: Any,
    metas: dict[int, PairStepMeta],
    children: dict[int, tuple[int, int]],
    parent: dict[int, int],
) -> dict[int, FusionEdge]:
    """Find exact wavefront-eligible child-to-parent fusion edges."""
    offset = len(plan.nodes)
    dtype = plan.nodes[0].tensor.dtype
    hints = schedule.output_layouts
    eligible: dict[int, FusionEdge] = {}
    for child, up in parent.items():
        if child < offset:
            continue
        first = metas[child - offset]
        second = metas[up - offset]
        big_is_left = prod(first.left_shape) >= prod(first.right_shape)
        big_size = prod(first.left_shape if big_is_left else first.right_shape)
        if big_size < GATE_PAIR_MIN_ELEMENTS:
            continue
        try:
            fused = build_fused_pair_plan(
                first,
                second,
                min_big_elements=GATE_PAIR_MIN_ELEMENTS,
            )
        except ValueError:
            continue
        if fused.c2 > 4:
            continue
        if hints[child - offset] is not None or hints[up - offset] is not None:
            continue
        launch = gate_pair_launch_configuration(fused, dtype)
        if launch.group == 0:
            continue
        eligible[child] = FusionEdge(
            child=child,
            parent=up,
            c1=fused.c1,
            c2=fused.c2,
            n1=fused.n1,
            n2=fused.n2,
            group=launch.group,
            packed_n2=launch.packed_n2,
            mid_size=prod(first.output_shape),
            out_size=prod(second.output_shape),
        )
    return eligible


def weighted_matching(
    children: dict[int, tuple[int, int]],
    eligible: dict[int, FusionEdge],
    weight: Callable[[FusionEdge], int] | None = None,
) -> set[tuple[int, int]]:
    """Return a max-cardinality, max-gain matching on the internal tree."""
    if weight is None:
        weight = fusion_edge_gain
    internal_nodes = sorted(children)
    zero = (0, 0)
    free: dict[int, tuple[int, int]] = dict.fromkeys(internal_nodes, zero)
    matched_to_parent: dict[int, tuple[int, int]] = dict.fromkeys(internal_nodes, zero)
    choice: dict[int, int | None] = dict.fromkeys(internal_nodes)
    for node in internal_nodes:
        internal_children = [item for item in children[node] if item in children]
        base = (
            sum(free[item][0] for item in internal_children),
            sum(free[item][1] for item in internal_children),
        )
        matched_to_parent[node] = base
        best = base
        selected: int | None = None
        for item in internal_children:
            edge = eligible.get(item)
            if edge is None or edge.parent != node:
                continue
            candidate = (
                matched_to_parent[item][0] + base[0] - free[item][0] + 1,
                matched_to_parent[item][1]
                + base[1]
                - free[item][1]
                + int(weight(edge)),
            )
            if candidate > best:
                best = candidate
                selected = item
        free[node] = best
        choice[node] = selected

    chosen: set[tuple[int, int]] = set()

    def walk(node: int, matched_up: bool) -> None:
        internal_children = [item for item in children[node] if item in children]
        selected = None if matched_up else choice[node]
        if selected is not None:
            chosen.add((selected, node))
        for item in internal_children:
            walk(item, item == selected)

    walk(internal_nodes[-1], False)
    return chosen


def maximum_matching(
    children: dict[int, tuple[int, int]],
    eligible: dict[int, FusionEdge],
) -> set[tuple[int, int]]:
    """Return a maximum-cardinality matching on the internal binary tree."""
    return weighted_matching(children, eligible, lambda _edge: 0)


def _fusion_tree_proxy(
    masks: tuple[int, ...],
    path: Path,
) -> tuple[int, int]:
    """Estimate eligible edges and matching size without exact lowering.

    The mask arithmetic mirrors the label invariants enforced when a pair of
    gates is fused. It rejects overlapping gate outputs and fused-contraction
    sets larger than four before the exact matcher runs.
    """
    input_count = len(masks)
    if not path or len(path) != input_count - 1:
        return (0, 0)
    node_masks = list(masks) + [0] * len(path)
    live = list(masks)
    for step, (left_index, right_index) in enumerate(path):
        left = live[left_index]
        right = live[right_index]
        merged = left ^ right
        node_masks[input_count + step] = merged
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(merged)

    children, parent = tree_from_path(input_count, path)
    proxy_edges: dict[int, FusionEdge] = {}
    for child, up in parent.items():
        if child < input_count or up < input_count:
            continue
        first_left, first_right = children[child]
        first_mask = node_masks[first_left]
        second_mask = node_masks[first_right]
        sizes = sorted((first_mask.bit_count(), second_mask.bit_count()))
        if sizes[1] < 16 or sizes[0] > 6:
            continue
        parent_children = children[up]
        other = (
            parent_children[0] if parent_children[1] == child else parent_children[1]
        )
        other_mask = node_masks[other]
        if other_mask.bit_count() > 6:
            continue
        small_mask, big_mask = (
            (first_mask, second_mask)
            if first_mask.bit_count() <= second_mask.bit_count()
            else (second_mask, first_mask)
        )
        mid_mask = node_masks[child]
        c1_mask = small_mask & big_mask
        c2_mask = other_mask & mid_mask
        outer_mask = big_mask & ~(c1_mask | c2_mask)
        n1_mask = small_mask & ~big_mask
        n2_mask = other_mask & ~mid_mask
        # Consecutive gates must be disjoint and introduce no output label
        # that the second contraction already consumed or left untouched.
        if (outer_mask | n1_mask | n2_mask) != node_masks[up]:
            continue
        if c2_mask.bit_count() > 2:
            continue
        proxy_edges[child] = FusionEdge(
            child=child,
            parent=up,
            c1=1 << c1_mask.bit_count(),
            c2=1 << c2_mask.bit_count(),
            n1=1 << n1_mask.bit_count(),
            n2=1 << n2_mask.bit_count(),
            group=2 if n1_mask else 1,
            packed_n2=False,
            mid_size=1 << node_masks[child].bit_count(),
            out_size=1 << node_masks[up].bit_count(),
        )
    matching = maximum_matching(children, proxy_edges)
    return (len(proxy_edges), len(matching))


def rank_fusion_tree_paths(
    masks: tuple[int, ...],
    paths: list[Path] | tuple[Path, ...],
    *,
    limit: int,
) -> tuple[Path, ...]:
    """Shortlist binary trees by cheap matching and scalar-cost estimates.

    Eligible-edge count is too coarse to break ties once trees reach the same
    matching cardinality. Scalar products and writes separate those trees more
    reliably and keep the expensive exact lowering to a small shortlist.
    """
    if limit <= 0:
        return ()
    unique = list(dict.fromkeys(path for path in paths if path))
    ranked: list[tuple[tuple[int, int, int, int], Path]] = []
    for path in unique:
        _, matched = _fusion_tree_proxy(masks, path)
        products, writes, peak = _binary_path_cost(masks, path)
        rank = (-matched, products + writes, writes, peak)
        ranked.append((rank, path))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return tuple(path for _, path in ranked[:limit])


def order_matched_blocks(
    input_count: int,
    children: dict[int, tuple[int, int]],
    matching: set[tuple[int, int]],
    *,
    priority_mode: str = "min_original",
) -> list[int]:
    """Order matched child-parent pairs with a deterministic topological heap."""
    internal_nodes = sorted(children)
    paired_nodes = {node for edge in matching for node in edge}
    blocks: list[tuple[int, ...]] = []
    node_block: dict[int, int] = {}
    for node in internal_nodes:
        if node in paired_nodes:
            continue
        blocks.append((node,))
        node_block[node] = len(blocks) - 1
    for child, up in sorted(matching):
        blocks.append((child, up))
        node_block[child] = len(blocks) - 1
        node_block[up] = len(blocks) - 1

    dependencies: list[set[int]] = [set() for _ in blocks]
    consumers: list[set[int]] = [set() for _ in blocks]
    for node, pair in children.items():
        target = node_block[node]
        for child in pair:
            if child not in node_block:
                continue
            source = node_block[child]
            if source == target:
                continue
            dependencies[target].add(source)
            consumers[source].add(target)

    original_index = {node: node - input_count for node in internal_nodes}
    block_min = [min(original_index[node] for node in block) for block in blocks]
    block_max = [max(original_index[node] for node in block) for block in blocks]

    def priority(
        block_id: int,
    ) -> tuple[int, int, tuple[int, ...]] | tuple[int, int, int, tuple[int, ...]]:
        block = blocks[block_id]
        if priority_mode == "min_original":
            return (block_min[block_id], block_max[block_id], block)
        if priority_mode == "late_block":
            return (
                0 if len(block) > 1 else 1,
                block_max[block_id],
                block_min[block_id],
                block,
            )
        raise ValueError(f"unsupported priority mode: {priority_mode}")

    indegree = [len(items) for items in dependencies]
    ready = [
        (priority(index), index) for index, value in enumerate(indegree) if value == 0
    ]
    heapq.heapify(ready)
    result: list[int] = []
    while ready:
        _, block_id = heapq.heappop(ready)
        result.extend(blocks[block_id])
        for target in consumers[block_id]:
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(ready, (priority(target), target))
    if len(result) != len(internal_nodes):
        raise RuntimeError("block dependency graph contains a cycle")
    if result[-1] != internal_nodes[-1]:
        raise RuntimeError("root is not the final internal node")
    return result


def fusion_order_candidates(
    plan: Any,
    path: Path,
    schedule: Any,
    metas: dict[int, PairStepMeta],
) -> tuple[Path, ...]:
    """Return a fusion-maximizing topological reorder of ``path`` if useful."""
    input_count = len(plan.nodes)
    children, parent = tree_from_path(input_count, path)
    eligible = eligible_fusion_edges(plan, schedule, metas, children, parent)
    candidates: list[Path] = []
    seen: set[Path] = {path}
    for matching in (
        weighted_matching(children, eligible),
        maximum_matching(children, eligible),
    ):
        if not matching:
            continue
        ordered = order_matched_blocks(input_count, children, matching)
        candidate = dynamic_path_from_tree_order(input_count, children, ordered)
        if candidate not in seen:
            seen.add(candidate)
            candidates.append(candidate)
    return tuple(candidates)
