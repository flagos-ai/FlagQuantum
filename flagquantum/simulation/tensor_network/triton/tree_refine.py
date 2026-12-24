"""Peak-preserving local tree rotations for binary-bond contraction paths."""

from __future__ import annotations

from functools import lru_cache

from ..models import TensorNetworkContractionPlan

Path = tuple[tuple[int, int], ...]

# H800 FP64 replay measures a written element at roughly 1.7 products. Weights
# from 1 to 4 select the same trees on the brickwall family while 8 over-penalizes
# writes and raises the multiply count enough to slow the schedule down.
DEFAULT_ROTATION_WRITE_WEIGHT = 2
# Replay at W8 (peak 2**8 elements) was slightly slower because launch and
# scheduling dominate at that size. W10 is the smallest width where both FP32
# and FP64 improved.
MIN_ROTATION_PEAK_ELEMENTS = 1 << 10


class _TreeNode:
    __slots__ = ("mask", "left", "right", "leaf")

    def __init__(
        self,
        mask: int,
        left: _TreeNode | None = None,
        right: _TreeNode | None = None,
        leaf: int | None = None,
    ) -> None:
        self.mask = mask
        self.left = left
        self.right = right
        self.leaf = leaf

    def is_leaf(self) -> bool:
        return self.left is None


def _binary_masks(plan: TensorNetworkContractionPlan) -> tuple[int, ...] | None:
    """Return one active-edge mask per node, or None for a non-binary graph."""
    dims: dict[int, int] = {}
    counts: dict[int, int] = {}
    for node in plan.nodes:
        if len(set(node.labels)) != len(node.labels):
            return None
        for label, size in zip(node.labels, node.tensor.shape, strict=True):
            size = int(size)
            previous = dims.setdefault(label, size)
            if previous != size:
                raise ValueError("inconsistent label dimension")
            counts[label] = counts.get(label, 0) + 1
    active = [label for label, size in dims.items() if size > 1]
    if not active or any(dims[label] != 2 for label in active):
        return None
    outputs = set(int(label) for label in plan.output_labels)
    if any(counts[label] != (1 if label in outputs else 2) for label in active):
        return None
    bit = {label: 1 << index for index, label in enumerate(active)}
    masks = []
    for node in plan.nodes:
        mask = 0
        for label, size in zip(node.labels, node.tensor.shape, strict=True):
            if int(size) > 1:
                mask |= bit[label]
        masks.append(mask)
    return tuple(masks)


def refine_binary_path(
    plan: TensorNetworkContractionPlan,
    path: Path,
    *,
    write_weight: int = DEFAULT_ROTATION_WRITE_WEIGHT,
) -> tuple[Path, bool]:
    """Improve a binary contraction tree without increasing writes or peak memory.

    Each pass considers the three parenthesizations below an internal node and
    accepts strict reductions of ``products + write_weight * written_elements``.
    Binary labels make a subtree boundary the XOR of its leaf masks. The input
    peak and written-element total are hard ceilings. If the primary weight
    proposes more writes, a small set of write-sensitive weights is tried for a
    path that reduces both products and writes. Small networks skip the pass
    because replay showed launch overhead can outweigh the path improvement.
    """
    if int(write_weight) < 0:
        raise ValueError("write_weight must be non-negative")
    if len(path) < 2:
        return path, False
    masks = _binary_masks(plan)
    if masks is None:
        return path, False
    original = _path_cost(masks, path)
    if original[2] < MIN_ROTATION_PEAK_ELEMENTS:
        return path, False
    return _refine_masks(masks, path, original, int(write_weight))


def _refine_masks(
    masks: tuple[int, ...],
    path: Path,
    original: tuple[int, int, int] | None = None,
    write_weight: int = DEFAULT_ROTATION_WRITE_WEIGHT,
) -> tuple[Path, bool]:
    """Refine already validated binary masks while preserving their peak."""
    if original is None:
        original = _path_cost(masks, path)
    refined = _refine_cached(masks, path, int(write_weight))
    if _safe_improvement(masks, path, refined, original):
        return refined, refined != path

    # A write-heavier candidate is never adopted. Retry a few more
    # write-sensitive Pareto weights before giving up on refinement.
    if int(write_weight) == DEFAULT_ROTATION_WRITE_WEIGHT:
        for fallback in (4, 8):
            refined = _refine_cached(masks, path, fallback)
            products, writes, peak = _path_cost(masks, refined)
            if (
                refined != path
                and peak <= original[2]
                and writes <= original[1]
                and products <= original[0]
            ):
                return refined, True
    return path, False


@lru_cache(maxsize=64)
def _refine_cached(masks: tuple[int, ...], path: Path, write_weight: int) -> Path:
    """Cache only immutable topology and pair indices, never tensors or plans."""
    node_masks = list(masks)
    max_bits = max((mask.bit_length() for mask in masks), default=0)
    powers = [1 << index for index in range(max_bits + 1)]
    node_sizes = [powers[mask.bit_count()] for mask in masks]
    node_costs = [0] * len(masks)
    left_child = [-1] * len(masks)
    right_child = [-1] * len(masks)
    node_parent = [-1] * len(masks)
    # Every node is visited during the first pass. Later passes traverse only
    # the ancestors and replacement subtrees marked by the preceding pass.
    pending_token = [1] * len(masks)
    dirty = [True] * len(masks)
    live = list(range(len(masks)))
    original_products = original_writes = 0
    peak_limit = 1
    for left_index, right_index in path:
        left = live[left_index]
        right = live[right_index]
        merged = len(node_masks)
        merged_mask = node_masks[left] ^ node_masks[right]
        merged_size = powers[merged_mask.bit_count()]
        merged_cost = powers[(node_masks[left] | node_masks[right]).bit_count()]
        node_masks.append(merged_mask)
        node_sizes.append(merged_size)
        node_costs.append(merged_cost)
        left_child.append(left)
        right_child.append(right)
        node_parent.append(-1)
        pending_token.append(1)
        dirty.append(True)
        node_parent[left] = merged
        node_parent[right] = merged
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(merged)
        original_products += merged_cost
        original_writes += merged_size
        if merged_size > peak_limit:
            peak_limit = merged_size
    if len(live) != 1:
        raise ValueError("path did not reduce the network to one tensor")
    root = live[0]
    products = original_products
    writes = original_writes

    changed = True
    passes = 0
    while changed and passes < 32:
        changed = False
        passes += 1
        token = passes
        next_token = passes + 1
        order: list[int] = []
        stack = [root]
        while stack:
            node = stack.pop()
            if node < 0:
                order.append(~node)
                continue
            left = left_child[node]
            if left < 0:
                continue
            stack.append(~node)
            right = right_child[node]
            if pending_token[right] == token:
                stack.append(right)
            if pending_token[left] == token:
                stack.append(left)

        for parent in order:
            x = left_child[parent]
            y = right_child[parent]
            if not dirty[parent]:
                continue
            parent_cost = node_costs[parent]
            x_left = left_child[x]
            y_left = left_child[y]
            if x_left < 0 and y_left < 0:
                dirty[parent] = False
                continue
            x_root_cost = 0 if x_left < 0 else node_costs[x]
            y_root_cost = 0 if y_left < 0 else node_costs[y]
            x_size = node_sizes[x]
            y_size = node_sizes[y]
            best_delta = 0
            best: tuple[int, ...] | None = None
            if x_left >= 0:
                x_right = right_child[x]
                for u, v, third in (
                    (x_left, y, x_right),
                    (x_right, y, x_left),
                ):
                    first_mask = node_masks[u] ^ node_masks[v]
                    first_size = powers[first_mask.bit_count()]
                    if first_size > peak_limit:
                        continue
                    first_cost = powers[(node_masks[u] | node_masks[v]).bit_count()]
                    new_parent_cost = powers[
                        (first_mask | node_masks[third]).bit_count()
                    ]
                    delta = new_parent_cost - parent_cost + first_cost - x_root_cost
                    delta_writes = first_size - x_size
                    objective_delta = delta + write_weight * delta_writes
                    if objective_delta < best_delta:
                        best_delta = objective_delta
                        best = (
                            u,
                            v,
                            third,
                            first_mask,
                            first_size,
                            first_cost,
                            new_parent_cost,
                            delta,
                            delta_writes,
                        )
            if y_left >= 0:
                y_right = right_child[y]
                for u, v, third in (
                    (x, y_left, y_right),
                    (x, y_right, y_left),
                ):
                    first_mask = node_masks[u] ^ node_masks[v]
                    first_size = powers[first_mask.bit_count()]
                    if first_size > peak_limit:
                        continue
                    first_cost = powers[(node_masks[u] | node_masks[v]).bit_count()]
                    new_parent_cost = powers[
                        (first_mask | node_masks[third]).bit_count()
                    ]
                    delta = new_parent_cost - parent_cost + first_cost - y_root_cost
                    delta_writes = first_size - y_size
                    objective_delta = delta + write_weight * delta_writes
                    if objective_delta < best_delta:
                        best_delta = objective_delta
                        best = (
                            u,
                            v,
                            third,
                            first_mask,
                            first_size,
                            first_cost,
                            new_parent_cost,
                            delta,
                            delta_writes,
                        )
            if best is None:
                dirty[parent] = False
                continue
            (
                u,
                v,
                third,
                first_mask,
                first_size,
                first_cost,
                new_parent_cost,
                delta,
                delta_writes,
            ) = best
            merged = len(node_masks)
            node_masks.append(first_mask)
            node_sizes.append(first_size)
            node_costs.append(first_cost)
            left_child.append(u)
            right_child.append(v)
            node_parent.append(parent)
            pending_token.append(-1)
            dirty.append(True)
            node_parent[u] = merged
            node_parent[v] = merged
            node_parent[third] = parent
            left_child[parent] = merged
            right_child[parent] = third
            node_costs[parent] = new_parent_cost
            dirty[parent] = True
            parent_parent = node_parent[parent]
            if parent_parent >= 0:
                dirty[parent_parent] = True
            products += delta
            writes += delta_writes
            changed = True
            node = parent
            while node >= 0 and pending_token[node] != next_token:
                pending_token[node] = next_token
                node = node_parent[node]
            node = merged
            while node >= 0 and pending_token[node] != next_token:
                pending_token[node] = next_token
                node = node_parent[node]

    if products + write_weight * writes >= (
        original_products + write_weight * original_writes
    ):
        return path

    # Replay the optimized tree as dynamic live-list positions.
    result: list[tuple[int, int]] = []
    values: list[int] = []
    live_tokens = (1 << len(masks)) - 1
    next_token = len(masks)
    stack = [root]
    while stack:
        node = stack.pop()
        if node < 0:
            node = ~node
            right = values.pop()
            left = values.pop()
            left_index = (live_tokens & ((1 << left) - 1)).bit_count()
            right_index = (live_tokens & ((1 << right) - 1)).bit_count()
            if right_index < left_index:
                left_index, right_index = right_index, left_index
            result.append((left_index, right_index))
            live_tokens &= ~((1 << left) | (1 << right))
            live_tokens |= 1 << next_token
            values.append(next_token)
            next_token += 1
            continue
        left = left_child[node]
        if left < 0:
            values.append(node)
            continue
        stack.append(~node)
        stack.append(right_child[node])
        stack.append(left)
    return tuple(result)


def _tree_cost(root: _TreeNode) -> tuple[int, int, int]:
    """Return products, written elements and peak output for a contraction tree."""
    products = writes = peak = 0
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_leaf():
            continue
        assert node.left is not None and node.right is not None
        products += 1 << (node.left.mask | node.right.mask).bit_count()
        size = 1 << node.mask.bit_count()
        writes += size
        peak = max(peak, size)
        stack.append(node.left)
        stack.append(node.right)
    return products, writes, peak


@lru_cache(maxsize=256)
def _path_cost(masks: tuple[int, ...], path: Path) -> tuple[int, int, int]:
    live = list(masks)
    products = writes = peak = 0
    for left_index, right_index in path:
        left = live[left_index]
        right = live[right_index]
        merged = left ^ right
        products += 1 << (left | right).bit_count()
        size = 1 << merged.bit_count()
        writes += size
        if size > peak:
            peak = size
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(merged)
    if len(live) != 1:
        raise ValueError("path did not reduce the network to one tensor")
    return products, writes, peak


def _safe_improvement(
    masks: tuple[int, ...],
    original_path: Path,
    refined: Path,
    original: tuple[int, int, int],
) -> bool:
    if refined == original_path:
        return False
    _, writes, peak = _path_cost(masks, refined)
    return peak <= original[2] and writes <= original[1]
