"""Physical stride layouts for direct Triton tensor-network contractions."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from operator import ge

import torch

from flagquantum.simulation.kernels.real_imag import _CanonicalBMMLayout

Path = tuple[tuple[int, int], ...]
_PairLayoutKey = tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
]
_MAX_DIRECT_LAYOUT_AXES = 32


@dataclass(frozen=True)
class _OutputLayout:
    """Physical layout of a large outer product consumed by the next pair."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    order: tuple[int, ...]
    packed: tuple[int, ...]


def _pack_stride_layout(
    shape: tuple[int, ...], strides: tuple[int, ...]
) -> tuple[int, ...] | None:
    """Pack a logical axis group for direct Triton address generation."""
    merged: list[tuple[int, int]] = []
    for dimension, stride in zip(shape, strides, strict=True):
        dimension, stride = int(dimension), int(stride)
        if dimension == 1:
            continue
        if merged and dimension * stride == merged[-1][1]:
            merged[-1] = (merged[-1][0] * dimension, stride)
        else:
            merged.append((dimension, stride))
    if len(merged) > _MAX_DIRECT_LAYOUT_AXES:
        return None
    # The kernel peels the least-significant logical axis first.
    return tuple((stride << 32) | dimension for dimension, stride in reversed(merged))


def _pair_layout_descriptors(
    left: torch.Tensor,
    right: torch.Tensor,
    layout: _CanonicalBMMLayout,
) -> tuple[tuple[int, ...], ...] | None:
    """Describe grouped strides directly for an unsliced inference pair."""
    left_permutation, right_permutation, _, _, _, groups = layout
    batch_shape, left_shape, reduction_shape, right_shape = groups
    if prod(batch_shape) != 1:
        return None
    batch_rank = len(batch_shape)
    left_rank = len(left_shape)
    reduction_rank = len(reduction_shape)
    left_axes = left_permutation[batch_rank : batch_rank + left_rank]
    left_reduction_axes = left_permutation[batch_rank + left_rank :]
    right_reduction_axes = right_permutation[batch_rank : batch_rank + reduction_rank]
    right_axes = right_permutation[batch_rank + reduction_rank :]
    descriptors = (
        _pack_stride_layout(left_shape, tuple(left.stride(axis) for axis in left_axes)),
        _pack_stride_layout(
            reduction_shape,
            tuple(left.stride(axis) for axis in left_reduction_axes),
        ),
        _pack_stride_layout(
            reduction_shape,
            tuple(right.stride(axis) for axis in right_reduction_axes),
        ),
        _pack_stride_layout(
            right_shape, tuple(right.stride(axis) for axis in right_axes)
        ),
    )
    if any(descriptor is None for descriptor in descriptors):
        return None
    return descriptors  # type: ignore[return-value]


def _reorder_free_axes_by_strides(
    layout: _CanonicalBMMLayout,
    left_strides: tuple[int, ...],
    right_strides: tuple[int, ...],
) -> _CanonicalBMMLayout:
    (
        left_permutation,
        right_permutation,
        (batch, rows, columns),
        _,
        output_order,
        (batch_shape, left_shape, contracted_shape, right_shape),
    ) = layout
    batch_rank = len(batch_shape)
    left_rank = len(left_shape)
    contracted_rank = len(contracted_shape)
    right_rank = len(right_shape)

    left_axes = left_permutation[batch_rank : batch_rank + left_rank]
    right_axes = right_permutation[batch_rank + contracted_rank :]
    left_free_strides = tuple(map(left_strides.__getitem__, left_axes))
    right_free_strides = tuple(map(right_strides.__getitem__, right_axes))
    # Almost every pair already receives its free axes from major to minor
    # strides. Checking monotonicity avoids two sorts on that common path.
    if all(map(ge, left_free_strides, left_free_strides[1:])) and all(
        map(ge, right_free_strides, right_free_strides[1:])
    ):
        return layout

    left_order = sorted(
        range(left_rank), key=left_free_strides.__getitem__, reverse=True
    )
    right_order = sorted(
        range(right_rank), key=right_free_strides.__getitem__, reverse=True
    )
    identity_left = list(range(left_rank))
    identity_right = list(range(right_rank))
    left_reordered = left_order != identity_left
    right_reordered = right_order != identity_right
    if left_reordered:
        inverse_left = [0] * left_rank
        for new_index, old_index in enumerate(left_order):
            inverse_left[old_index] = new_index
        ordered_left_axes = tuple(left_axes[index] for index in left_order)
        new_left_shape = tuple(left_shape[index] for index in left_order)
    else:
        inverse_left = identity_left
        ordered_left_axes = left_axes
        new_left_shape = left_shape
    if right_reordered:
        inverse_right = [0] * right_rank
        for new_index, old_index in enumerate(right_order):
            inverse_right[old_index] = new_index
        ordered_right_axes = tuple(right_axes[index] for index in right_order)
        new_right_shape = tuple(right_shape[index] for index in right_order)
    else:
        inverse_right = identity_right
        ordered_right_axes = right_axes
        new_right_shape = right_shape
    old_to_new = (
        tuple(range(batch_rank))
        + tuple(batch_rank + inverse_left[index] for index in range(left_rank))
        + tuple(
            batch_rank + left_rank + inverse_right[index] for index in range(right_rank)
        )
    )
    new_left_permutation = (
        left_permutation[:batch_rank]
        + ordered_left_axes
        + left_permutation[batch_rank + left_rank :]
    )
    new_right_permutation = (
        right_permutation[: batch_rank + contracted_rank] + ordered_right_axes
    )
    return (
        new_left_permutation,
        new_right_permutation,
        (batch, rows, columns),
        (*batch_shape, *new_left_shape, *new_right_shape),
        tuple(old_to_new[index] for index in output_order),
        (batch_shape, new_left_shape, contracted_shape, new_right_shape),
    )


def _reorder_free_axes_by_stride(
    layout: _CanonicalBMMLayout,
    left: torch.Tensor,
    right: torch.Tensor,
) -> _CanonicalBMMLayout:
    """Order output groups from major to minor physical strides.

    The canonical output order is private to a pair contraction: its final
    permutation restores the logical tensor axes. Ordering free axes by
    decreasing source stride makes adjacent rows and columns contiguous in
    storage, which both increases transaction utilization and lets the direct
    Triton address decoder merge adjacent axes.
    """
    return _reorder_free_axes_by_strides(layout, left.stride(), right.stride())


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for axis in range(len(shape) - 2, -1, -1):
        strides[axis] = strides[axis + 1] * shape[axis + 1]
    return tuple(strides)


def _pair_layout_cache_key(
    left_labels: tuple[int, ...],
    right_labels: tuple[int, ...],
    output_labels: tuple[int, ...],
    left_shape: tuple[int, ...],
    right_shape: tuple[int, ...],
) -> _PairLayoutKey:
    """Map a pair's labels to first-occurrence ids so renamed steps share a layout."""
    mapping: dict[int, int] = {}
    normalized: list[tuple[int, ...]] = []
    for labels in (left_labels, right_labels, output_labels):
        pattern = []
        for label in labels:
            index = mapping.get(label)
            if index is None:
                index = len(mapping)
                mapping[label] = index
            pattern.append(index)
        normalized.append(tuple(pattern))
    return (
        normalized[0],
        normalized[1],
        normalized[2],
        left_shape,
        right_shape,
    )


def _outer_output_layouts(
    layouts: tuple[_CanonicalBMMLayout, ...],
    path: Path,
    input_count: int,
) -> tuple[_OutputLayout | None, ...]:
    """Aim large outer products at the physical layout of their next pair."""
    hints: list[_OutputLayout | None] = [None] * len(layouts)
    live = list(range(input_count))
    uses: dict[int, tuple[int, int]] = {}
    for step, (i, j) in enumerate(path):
        for side, position in enumerate((i, j)):
            producer = live[position]
            if producer >= input_count:
                uses[producer - input_count] = (step, side)
        first, second = sorted((i, j))
        live.pop(second)
        live.pop(first)
        live.append(input_count + step)

    for producer, (consumer, side) in uses.items():
        source = layouts[producer]
        groups = source[5]
        x_shape = source[3]
        order = source[4]
        if prod(groups[2]) != 1 or prod(x_shape) < 2**20:
            continue
        left_permutation, right_permutation, *_ = layouts[consumer]
        permutation = left_permutation if side == 0 else right_permutation
        semantic_shape = tuple(x_shape[axis] for axis in order)
        normal_x_strides = _contiguous_strides(x_shape)
        normal_semantic_strides = tuple(normal_x_strides[axis] for axis in order)
        q_shape = tuple(semantic_shape[axis] for axis in permutation)
        q_normal_strides = tuple(normal_semantic_strides[axis] for axis in permutation)
        if q_normal_strides == _contiguous_strides(q_shape):
            continue
        q_strides = _contiguous_strides(q_shape)
        x_strides = [0] * len(x_shape)
        for q_axis, semantic_axis in enumerate(permutation):
            x_strides[order[semantic_axis]] = q_strides[q_axis]
        packed = _pack_stride_layout(x_shape, tuple(x_strides))
        if packed is None:
            continue
        hints[producer] = _OutputLayout(x_shape, tuple(x_strides), order, packed)
    return tuple(hints)
