"""Peak-preserving local tree rotations for binary-bond contraction paths."""

from __future__ import annotations

from ..models import TensorNetworkContractionPlan
from ._binary_search import (
    DEFAULT_ROTATION_WRITE_WEIGHT as DEFAULT_ROTATION_WRITE_WEIGHT,
)
from ._binary_search import MIN_ROTATION_PEAK_ELEMENTS as MIN_ROTATION_PEAK_ELEMENTS
from ._binary_search import Path as Path
from ._binary_search import _below_powers as _below_powers
from ._binary_search import _path_cost as _path_cost
from ._binary_search import _powers_of_two as _powers_of_two
from ._binary_search import _refine_cached as _refine_cached
from ._binary_search import _refine_masks as _refine_masks
from ._binary_search import _refine_masks_with_cost as _refine_masks_with_cost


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
