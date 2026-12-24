"""Peak-preserving local tree rotations for binary-bond contraction paths."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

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
    live = [_TreeNode(mask, leaf=index) for index, mask in enumerate(masks)]
    peak = 1
    for left_index, right_index in path:
        left = live[left_index]
        right = live[right_index]
        merged = _TreeNode(left.mask ^ right.mask, left, right)
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(merged)
        peak = max(peak, 1 << merged.mask.bit_count())
    if len(live) != 1:
        raise ValueError("path did not reduce the network to one tensor")
    root = live[0]
    peak_limit = peak
    original_products, original_writes, _ = _tree_cost(root)

    def product_cost(left: _TreeNode, right: _TreeNode) -> int:
        return 1 << (left.mask | right.mask).bit_count()

    changed = True
    passes = 0
    while changed and passes < 32:
        changed = False
        passes += 1
        order: list[_TreeNode] = []
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node.is_leaf():
                continue
            assert node.left is not None and node.right is not None
            if expanded:
                order.append(node)
                continue
            stack.append((node, True))
            stack.append((node.right, False))
            stack.append((node.left, False))

        for parent in order:
            x, y = parent.left, parent.right
            assert x is not None and y is not None
            parent_cost = product_cost(x, y)
            x_root_cost = (
                0
                if x.is_leaf()
                else product_cost(x.left, x.right)  # type: ignore[arg-type]
            )
            y_root_cost = (
                0
                if y.is_leaf()
                else product_cost(y.left, y.right)  # type: ignore[arg-type]
            )
            x_size = 1 << x.mask.bit_count()
            y_size = 1 << y.mask.bit_count()
            options: list[tuple[_TreeNode, _TreeNode, _TreeNode | None]] = [
                (x, y, None)
            ]
            if not x.is_leaf():
                options.append((x.left, y, x.right))  # type: ignore[arg-type]
                options.append((x.right, y, x.left))  # type: ignore[arg-type]
            if not y.is_leaf():
                options.append((x, y.left, y.right))  # type: ignore[arg-type]
                options.append((x, y.right, y.left))  # type: ignore[arg-type]
            best_delta = 0
            best: tuple[_TreeNode, _TreeNode, _TreeNode] | None = None
            for u, v, third in options:
                if third is None:
                    continue
                first_mask = u.mask ^ v.mask
                first_size = 1 << first_mask.bit_count()
                if first_size > peak_limit:
                    continue
                first_cost = product_cost(u, v)
                new_parent_cost = 1 << ((first_mask | third.mask).bit_count())
                delta = new_parent_cost - parent_cost + first_cost
                delta_writes = first_size
                if x is not u and x is not v and x is not third:
                    delta -= x_root_cost
                    delta_writes -= x_size
                if y is not u and y is not v and y is not third:
                    delta -= y_root_cost
                    delta_writes -= y_size
                objective_delta = delta + write_weight * delta_writes
                if objective_delta < best_delta:
                    best_delta = objective_delta
                    best = (u, v, third)
            if best is not None:
                u, v, third = best
                parent.left = _TreeNode(u.mask ^ v.mask, u, v)
                parent.right = third
                changed = True

    products, writes, refined_peak = _tree_cost(root)
    if (
        refined_peak > peak_limit
        or products + write_weight * writes
        >= original_products + write_weight * original_writes
    ):
        return path

    # Replay the optimized tree as dynamic live-list positions.
    active: list[Any] = list(range(len(masks)))
    result: list[tuple[int, int]] = []
    values: list[Any] = []
    next_token = -1
    stack = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if node.is_leaf():
            assert node.leaf is not None
            values.append(node.leaf)
            continue
        if not expanded:
            stack.append((node, True))
            stack.append((node.right, False))  # type: ignore[arg-type]
            stack.append((node.left, False))  # type: ignore[arg-type]
            continue
        right = values.pop()
        left = values.pop()
        left_index = active.index(left)
        right_index = active.index(right)
        result.append((min(left_index, right_index), max(left_index, right_index)))
        active.pop(max(left_index, right_index))
        active.pop(min(left_index, right_index))
        token = next_token
        next_token -= 1
        active.append(token)
        values.append(token)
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


def _path_cost(masks: tuple[int, ...], path: Path) -> tuple[int, int, int]:
    live = [_TreeNode(mask, leaf=index) for index, mask in enumerate(masks)]
    for left_index, right_index in path:
        left = live[left_index]
        right = live[right_index]
        merged = _TreeNode(left.mask ^ right.mask, left, right)
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(merged)
    if len(live) != 1:
        raise ValueError("path did not reduce the network to one tensor")
    return _tree_cost(live[0])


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
