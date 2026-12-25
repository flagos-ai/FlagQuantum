"""Exact CUDA contraction of a fixed, optionally sliced circuit tensor network."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from heapq import heapify, heappop, heappush
from math import prod
from operator import ge

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import CapabilityError
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.kernels.real_imag import (
    _canonical_bmm_layout_by_labels,
    _canonical_layout_requires_materialization,
    _CanonicalBMMLayout,
    _group_axes,
)

from ..contraction import _dynamic_path_from_pair_steps, _pair_steps_from_dynamic_path
from ..models import PairContractionStep, TensorNetworkContractionPlan
from .fusion_order import (
    fusion_configuration_gain,
    fusion_order_candidates,
    fusion_tree_within_budget,
)
from .path_search import (
    finish_binary_search_prewarm,
    prewarm_binary_search_from_plan,
    search_binary_path,
    search_fusion_candidates,
)
from .plan_builder import (
    GATE_PAIR_MIN_ELEMENTS as _GATE_PAIR_MIN_ELEMENTS,
)
from .plan_builder import (
    GATE_PAIR_TILE as _GATE_PAIR_TILE,
)
from .plan_builder import (
    FusedPairPlan,
    PairStepMeta,
    build_fused_pair_plan,
    canonical_output_view,
    collect_step_meta,
    fused_pair_prefers_packed_n2,
    gate_pair_configuration,
)
from .tail import select_tail
from .tree_refine import _binary_masks, _path_cost, refine_binary_path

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


def _multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import tn_matmul

    return tn_matmul(left, right)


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


def _pair(
    left: torch.Tensor,
    right: torch.Tensor,
    layout: _CanonicalBMMLayout,
    output_layout: _OutputLayout | None = None,
) -> torch.Tensor:
    lp, rp, (batch, rows, cols), shape, order, groups = layout
    reduction = prod(groups[2])
    a = None
    b = None
    if output_layout is not None:
        a = _group_axes(left, lp, (batch, rows, reduction))
        b = _group_axes(right, rp, (batch, reduction, cols))
        from flagquantum.simulation.kernels.triton.numerics.complex_bmm import (
            tn_matmul_outer_layout,
        )

        fused = tn_matmul_outer_layout(
            a.resolve_conj().resolve_neg(),
            b.resolve_conj().resolve_neg(),
            shape=output_layout.shape,
            strides=output_layout.strides,
            order=output_layout.order,
            packed_layout=output_layout.packed,
        )
        if fused is not None:
            return fused
    if (
        left.is_cuda
        and right.is_cuda
        and left.device == right.device
        and left.dtype == right.dtype
        and left.dtype in (torch.complex64, torch.complex128)
        and not (left.requires_grad or right.requires_grad)
        and not (left.is_conj() or left.is_neg() or right.is_conj() or right.is_neg())
        and _canonical_layout_requires_materialization(left, right, layout)
    ):
        descriptors = _pair_layout_descriptors(left, right, layout)
        if descriptors is not None:
            from flagquantum.simulation.kernels.triton.numerics.complex_bmm import (
                tn_matmul_layout,
            )

            direct = tn_matmul_layout(left, right, layout, descriptors)
            if direct is not None:
                return direct
    if a is None or b is None:
        a = _group_axes(left, lp, (batch, rows, reduction))
        b = _group_axes(right, rp, (batch, reduction, cols))
    out = _multiply(a.resolve_conj().resolve_neg(), b.resolve_conj().resolve_neg())
    return out.reshape(shape).permute(order)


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


# Stable tensor IDs let each disjoint subtree run at its own frequency.
_Op = tuple[int, int, int]


@dataclass(frozen=True)
class SliceWork:
    shared: tuple[_Op, ...]
    packed: tuple[_Op, ...]
    serial: tuple[_Op, ...]
    lanes: int
    packed_inputs: frozenset[int]
    packed_outputs: frozenset[int]


def _slice_work(
    path: Path,
    layouts: tuple[_CanonicalBMMLayout, ...],
    axes: tuple[tuple[int, int, int], ...],
    slices: int,
    limit: int,
    lanes: int,
) -> SliceWork:
    """Partition a binary tree into reusable, batchable and per-slice work."""
    if lanes < 1 or slices % lanes:
        raise ValueError("slice batch must divide the slice count")
    live = list(range(len(path) + 1))
    dependent = {node for node, _, _ in axes}
    serial_nodes = set()
    shared, packed, serial = [], [], []
    packed_inputs: set[int] = set()
    packed_outputs = set()
    for step, ((i, j), layout) in enumerate(zip(path, layouts, strict=True)):
        a, b = live[i], live[j]
        result = len(path) + 1 + step
        op = (a, b, result)
        live.pop(max(i, j))
        live.pop(min(i, j))
        live.append(result)
        if a not in dependent and b not in dependent:
            shared.append(op)
            continue
        dependent.add(result)
        batch, m, n = layout[2]
        k = prod(layout[5][2])
        # Keep packed inputs, copies and outputs inside the pair budget.
        size = lanes * batch * max(m * k, k * n, m * n)
        if (
            step < len(path) - 1
            and lanes > 1
            and a not in serial_nodes
            and b not in serial_nodes
            and size <= min(limit, 2**16)
            and lanes * batch <= 65535
        ):
            packed.append(op)
            packed_inputs.update((a, b))
            packed_outputs.add(result)
        else:
            serial.append(op)
            serial_nodes.add(result)
    return SliceWork(
        tuple(shared),
        tuple(packed),
        tuple(serial),
        lanes,
        frozenset(packed_inputs - packed_outputs),
        frozenset(packed_outputs - packed_inputs),
    )


def _batched_pair(
    left: torch.Tensor, right: torch.Tensor, layout: _CanonicalBMMLayout, lanes: int
) -> torch.Tensor:
    lp, rp, (batch, m, n), shape, order, groups = layout
    k = prod(groups[2])
    a = _group_axes(left, (0, *(i + 1 for i in lp)), (lanes * batch, m, k))
    b = _group_axes(right, (0, *(i + 1 for i in rp)), (lanes * batch, k, n))
    result = _multiply(a.resolve_conj().resolve_neg(), b.resolve_conj().resolve_neg())
    return result.reshape(lanes, *shape).permute(0, *(i + 1 for i in order))


@dataclass(frozen=True)
class _WaveSingle:
    step: int
    left: int
    right: int
    out: int


@dataclass(frozen=True)
class _WaveFusedPair:
    first_step: int
    second_step: int
    big: int
    gate1: int
    gate2: int
    out: int
    plan: FusedPairPlan
    packed_n2: bool
    group: int
    tile: int
    warps: int


@dataclass(frozen=True)
class _WaveBatch:
    steps: tuple[int, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    out: tuple[int, ...]
    left_permutation: tuple[int, ...]
    right_permutation: tuple[int, ...]
    rows: int
    cols: int
    reduction: int
    shape: tuple[int, ...]
    order: tuple[int, ...]


_WaveOp = _WaveSingle | _WaveFusedPair | _WaveBatch
_WAVEFRONT_BATCH_MIN = 4
_WAVEFRONT_REDUCTIONS = frozenset((1, 2, 4, 8, 16))
_WAVEFRONT_MAX_LOCAL_ELEMENTS = 64
_WAVEFRONT_MAX_BATCH_ELEMENTS = 2**28
_WAVEFRONT_MIN_PEAK_SLACK = 512
_FUSION_ORDER_LIVE_PEAK_SLACK = 512


def _fused_pair_prefers_packed_n2(plan: FusedPairPlan) -> bool:
    return fused_pair_prefers_packed_n2(plan)


def _gate_pair_configuration(
    plan: FusedPairPlan, dtype: torch.dtype | None
) -> tuple[bool, int]:
    return gate_pair_configuration(plan, dtype)


@dataclass(frozen=True)
class _WavefrontPlan:
    stages: tuple[tuple[_WaveOp, ...], ...]
    original_peak_elements: int
    peak_elements: int
    batch_count: int
    batched_ops: int
    fused_pairs: int
    _indices_cache: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )


@dataclass(frozen=True)
class _DirectBatchSource:
    tensor: torch.Tensor
    indices: torch.Tensor
    batch_stride: int
    layout: tuple[int, ...]


def _cached_batch_indices(
    plan: _WavefrontPlan,
    device: torch.device,
    indices: tuple[int, ...],
) -> torch.Tensor | None:
    """Return a persistent device table safe to capture in a CUDA graph."""
    key = (device, indices)
    cached = plan._indices_cache.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return None
    table = torch.tensor(indices, dtype=torch.int32, device=device)
    plan._indices_cache[key] = table
    return table


def _direct_batch_source(
    plan: _WavefrontPlan,
    values: dict[int, torch.Tensor],
    batch_sources: dict[int, tuple[torch.Tensor, int]],
    nodes: tuple[int, ...],
    permutation: tuple[int, ...],
    expected_elements: int,
) -> _DirectBatchSource | None:
    """Describe one uncontracted side without stacking its input views."""
    tensors = [values[node] for node in nodes]
    first = tensors[0]
    if any(
        tensor.is_conj()
        or tensor.is_neg()
        or tensor.requires_grad
        or tensor.device != first.device
        or tensor.dtype != first.dtype
        for tensor in tensors
    ):
        return None

    producers = [batch_sources.get(node) for node in nodes]
    first_producer = producers[0]
    if first_producer is not None:
        root = first_producer[0]
        concrete_producers: list[tuple[torch.Tensor, int]] = []
        for producer in producers:
            if producer is None or producer[0] is not root:
                break
            concrete_producers.append(producer)
        else:
            if root.is_contiguous() and root.dtype == first.dtype:
                row_elements = prod(root.shape[1:])
                source_indices = tuple(int(source[1]) for source in concrete_producers)
                valid_offsets = all(
                    tensor.shape == first.shape
                    and tensor.stride() == first.stride()
                    and tensor.storage_offset()
                    == root.storage_offset() + index * row_elements
                    for tensor, index in zip(tensors, source_indices, strict=True)
                )
                view = first.permute(permutation)
                layout = _pack_stride_layout(tuple(view.shape), tuple(view.stride()))
                if (
                    valid_offsets
                    and view.numel() == expected_elements
                    and layout is not None
                ):
                    indices = _cached_batch_indices(plan, root.device, source_indices)
                    if indices is not None:
                        return _DirectBatchSource(root, indices, row_elements, layout)

    if all(
        tensor.data_ptr() == first.data_ptr()
        and tensor.shape == first.shape
        and tensor.stride() == first.stride()
        for tensor in tensors
    ):
        view = first.permute(permutation)
        layout = _pack_stride_layout(tuple(view.shape), tuple(view.stride()))
        if (
            first.is_contiguous()
            and first.stride(-1) == 1
            and view.numel() == expected_elements
            and layout is not None
        ):
            indices = _cached_batch_indices(plan, first.device, (0,) * len(nodes))
            if indices is not None:
                return _DirectBatchSource(first, indices, 0, layout)
    return None


def _live_peak_elements(
    path: Path,
    layouts: tuple[_CanonicalBMMLayout, ...],
    shapes: tuple[tuple[int, ...], ...],
) -> int:
    """Return total live elements for the exact execution order."""
    offset = len(shapes)
    sizes = {index: prod(shape) for index, shape in enumerate(shapes)}
    live = list(range(offset))
    base_elements = sum(sizes.values())
    live_mid: set[int] = set()
    live_total = 0
    peak = base_elements
    for step, ((left_index, right_index), layout) in enumerate(
        zip(path, layouts, strict=True)
    ):
        left = live[left_index]
        right = live[right_index]
        out = offset + step
        out_size = prod(layout[3])
        sizes[out] = out_size
        peak = max(peak, base_elements + live_total + out_size)
        if left >= offset:
            live_mid.remove(left)
            live_total -= sizes[left]
        if right >= offset:
            live_mid.remove(right)
            live_total -= sizes[right]
        live_mid.add(out)
        live_total += out_size
        live.pop(max(left_index, right_index))
        live.pop(min(left_index, right_index))
        live.append(out)
    return peak


def _build_wavefront_plan(
    path: Path,
    layouts: tuple[_CanonicalBMMLayout, ...],
    shapes: tuple[tuple[int, ...], ...],
    hints: tuple[_OutputLayout | None, ...],
    metas: dict[int, PairStepMeta] | None = None,
    dtype: torch.dtype | None = None,
) -> _WavefrontPlan | None:
    """Group independent tiny contractions without increasing live memory."""
    offset = len(shapes)
    if len(path) < 2 or offset < 2:
        return None

    sizes = {index: prod(shape) for index, shape in enumerate(shapes)}
    semantic_shapes = {index: shape for index, shape in enumerate(shapes)}
    live_nodes = list(range(offset))
    depths: list[int] = []
    records: list[
        tuple[
            int,
            int,
            int,
            int,
            int,
            tuple[object, ...],
            int,
        ]
    ] = []

    for step, ((i, j), layout) in enumerate(zip(path, layouts, strict=True)):
        left, right = live_nodes[i], live_nodes[j]
        out = offset + step
        lp, rp, bmr, shape, order, groups = layout
        out_shape = tuple(shape[axis] for axis in order)
        out_size = prod(shape)
        sizes[out] = out_size
        semantic_shapes[out] = out_shape
        depth = 1 + max(
            -1 if left < offset else depths[left - offset],
            -1 if right < offset else depths[right - offset],
        )
        depths.append(depth)
        key = (
            tuple(lp),
            tuple(rp),
            tuple(bmr),
            tuple(shape),
            tuple(order),
            tuple(tuple(group) for group in groups),
            semantic_shapes[left],
            semantic_shapes[right],
        )
        records.append((step, left, right, out, depth, key, out_size))
        live_nodes.pop(max(i, j))
        live_nodes.pop(min(i, j))
        live_nodes.append(out)

    base_elements = sum(sizes[index] for index in range(offset))
    original_peak = _live_peak_elements(path, layouts, shapes)
    live_mid: set[int] = set()

    by_depth: dict[
        int,
        list[
            tuple[
                int,
                int,
                int,
                int,
                int,
                tuple[object, ...],
                int,
            ]
        ],
    ] = {}
    for record in records:
        by_depth.setdefault(record[4], []).append(record)

    fused_by_second: dict[int, _WaveFusedPair] = {}
    skipped_steps: set[int] = set()
    if metas is not None:
        consumers: dict[int, list[int]] = {}
        for step, left, right, out, _, _, _ in records:
            consumers.setdefault(left, []).append(step)
            consumers.setdefault(right, []).append(step)

        step = 0
        while step + 1 < len(records):
            first = records[step]
            second = records[step + 1]
            first_step, first_left, first_right, first_out, *_ = first
            second_step, second_left, second_right, second_out, *_ = second
            if consumers.get(first_out) != [second_step]:
                step += 1
                continue
            if second_left == first_out:
                gate2_node = second_right
            elif second_right == first_out:
                gate2_node = second_left
            else:
                step += 1
                continue

            first_meta = metas[first_step]
            second_meta = metas[second_step]
            big_is_left = prod(first_meta.left_shape) >= prod(first_meta.right_shape)
            big_size = prod(
                first_meta.left_shape if big_is_left else first_meta.right_shape
            )
            if big_size < _GATE_PAIR_MIN_ELEMENTS:
                step += 1
                continue
            try:
                fused_plan = build_fused_pair_plan(
                    first_meta,
                    second_meta,
                    min_big_elements=_GATE_PAIR_MIN_ELEMENTS,
                )
            except ValueError:
                step += 1
                continue
            if fused_plan.c2 > 4:
                step += 1
                continue
            if hints[first_step] is not None or hints[second_step] is not None:
                step += 1
                continue

            packed_n2, group = _gate_pair_configuration(fused_plan, dtype)
            if group == 0:
                step += 1
                continue

            fused_by_second[second_step] = _WaveFusedPair(
                first_step=first_step,
                second_step=second_step,
                big=first_left if big_is_left else first_right,
                gate1=first_right if big_is_left else first_left,
                gate2=gate2_node,
                out=second_out,
                plan=fused_plan,
                packed_n2=packed_n2,
                group=group,
                tile=_GATE_PAIR_TILE,
                warps=1,
            )
            skipped_steps.add(first_step)
            step += 2

    def assemble(
        fusions: dict[int, _WaveFusedPair],
        skipped: set[int],
    ) -> tuple[
        tuple[tuple[_WaveOp, ...], ...],
        int,
        int,
        int,
    ]:
        stages: list[tuple[_WaveOp, ...]] = []
        batch_count = 0
        batched_ops = 0
        for depth in sorted(by_depth):
            grouped: dict[
                tuple[object, ...],
                list[
                    tuple[
                        int,
                        int,
                        int,
                        int,
                        int,
                        tuple[object, ...],
                        int,
                    ]
                ],
            ] = {}
            for record in by_depth[depth]:
                grouped.setdefault(record[5], []).append(record)

            stage: list[_WaveOp] = []
            for members in grouped.values():
                remaining_members = []
                for record in members:
                    step = record[0]
                    fused = fusions.get(step)
                    if fused is not None:
                        stage.append(fused)
                        continue
                    if step in skipped:
                        continue
                    remaining_members.append(record)
                members = remaining_members
                if not members:
                    continue
                first_step = members[0][0]
                layout = layouts[first_step]
                lp, rp, (batch, rows, cols), shape, order, groups = layout
                reduction = prod(groups[2])
                local_size = max(rows * reduction, reduction * cols, rows * cols)
                eligible = (
                    len(members) >= _WAVEFRONT_BATCH_MIN
                    and hints[first_step] is None
                    and batch == 1
                    and reduction in _WAVEFRONT_REDUCTIONS
                    and local_size <= _WAVEFRONT_MAX_LOCAL_ELEMENTS
                    and len(members) * local_size <= _WAVEFRONT_MAX_BATCH_ELEMENTS
                    and all(hints[step] is None for step, *_ in members)
                )
                if eligible:
                    stage.append(
                        _WaveBatch(
                            tuple(record[0] for record in members),
                            tuple(record[1] for record in members),
                            tuple(record[2] for record in members),
                            tuple(record[3] for record in members),
                            tuple(lp),
                            tuple(rp),
                            rows,
                            cols,
                            reduction,
                            tuple(shape),
                            tuple(order),
                        )
                    )
                    batch_count += 1
                    batched_ops += len(members)
                else:
                    stage.extend(
                        _WaveSingle(step, left, right, out)
                        for step, left, right, out, *_ in members
                    )
            stages.append(tuple(stage))

        live_mid.clear()
        live_total = 0
        wave_peak = base_elements
        for wave in stages:
            for op in wave:
                if isinstance(op, _WaveSingle):
                    out_size = sizes[op.out]
                    wave_peak = max(wave_peak, base_elements + live_total + out_size)
                    if op.left >= offset:
                        live_mid.remove(op.left)
                        live_total -= sizes[op.left]
                    if op.right >= offset:
                        live_mid.remove(op.right)
                        live_total -= sizes[op.right]
                    live_mid.add(op.out)
                    live_total += out_size
                    continue
                if isinstance(op, _WaveFusedPair):
                    out_size = sizes[op.out]
                    wave_peak = max(wave_peak, base_elements + live_total + out_size)
                    for node in (op.big, op.gate1, op.gate2):
                        if node >= offset:
                            live_mid.remove(node)
                            live_total -= sizes[node]
                    live_mid.add(op.out)
                    live_total += out_size
                    continue
                in_size = sum(sizes[node] for node in (*op.left, *op.right))
                out_size = sum(sizes[node] for node in op.out)
                wave_peak = max(
                    wave_peak, base_elements + live_total + in_size + out_size
                )
                for node in (*op.left, *op.right):
                    if node >= offset:
                        live_mid.remove(node)
                        live_total -= sizes[node]
                for node in op.out:
                    live_mid.add(node)
                    live_total += sizes[node]
        return tuple(stages), batch_count, batched_ops, wave_peak

    stages, batch_count, batched_ops, wave_peak = assemble(
        fused_by_second, skipped_steps
    )
    fused_pairs = len(fused_by_second)
    if fused_pairs:
        with_fusion_peak = wave_peak
        pure_stages, pure_batches, pure_ops, pure_peak = assemble({}, set())
        if with_fusion_peak > pure_peak:
            stages = pure_stages
            batch_count = pure_batches
            batched_ops = pure_ops
            wave_peak = pure_peak
            fused_pairs = 0

    if batch_count == 0 and fused_pairs == 0:
        return None

    peak_slack = max(_WAVEFRONT_MIN_PEAK_SLACK, original_peak // 2048)
    if wave_peak > original_peak + peak_slack:
        return None
    return _WavefrontPlan(
        stages,
        original_peak,
        wave_peak,
        batch_count,
        batched_ops,
        fused_pairs,
    )


@dataclass(frozen=True)
class Schedule:
    """Pair positions index the live operands before removal and append."""

    path: Path
    layouts: tuple[_CanonicalBMMLayout, ...]
    order: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    peak_elements: int
    estimated_cost: int
    strategy: str
    cuts: tuple[int, ...] = ()
    axes: tuple[tuple[int, int, int], ...] = ()
    unsliced_peak: int = 0
    work: SliceWork | None = None
    output_layouts: tuple[_OutputLayout | None, ...] = ()
    wavefront: _WavefrontPlan | None = None

    @property
    def pair_calls(self) -> int:
        if self.work is None:
            return len(self.path)
        w = self.work
        return (
            len(w.shared)
            + len(w.packed) * (self.slices // w.lanes)
            + len(w.serial) * self.slices
        )

    @property
    def slices(self) -> int:
        return 1 << len(self.cuts)

    def contract(self, operands: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if tuple(tuple(x.shape) for x in operands) != self.shapes:
            raise ValueError("operands do not match the scheduled shapes")
        device = operands[0].device
        dtype = operands[0].dtype
        if (
            device.type != "cuda"
            or dtype not in (torch.complex64, torch.complex128)
            or any(x.device != device or x.dtype != dtype for x in operands)
        ):
            raise CapabilityError(
                "Triton TN requires uniform complex64 or complex128 operands on one CUDA device"
            )
        with torch.get_device_module(device).device(device):
            return self._replay(operands)

    def _replay(self, operands: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if not self.cuts:
            if (
                self.wavefront is not None
                and operands[0].is_cuda
                and not any(
                    tensor.requires_grad or tensor.is_conj() or tensor.is_neg()
                    for tensor in operands
                )
            ):
                return self._wavefront_replay(operands)
            return self._single(operands)
        w = self.work
        assert w is not None
        offset = len(operands)
        common = dict(enumerate(operands))
        for a, b, out in w.shared:
            common[out] = _pair(
                common.pop(a), common.pop(b), self.layouts[out - offset]
            )
        # Only numerical results from this invocation are shared. No values
        # or autograd graphs are stored on the cached schedule.
        total = None
        for start in range(0, self.slices, w.lanes):
            views = []
            for index in range(start, start + w.lanes):
                live = common.copy()
                for node, axis, bit in self.axes:
                    live[node] = live[node].narrow(axis, (index >> bit) & 1, 1)
                views.append(live)
            packed = {}
            for key in w.packed_inputs:
                parts = [v.pop(key) for v in views]
                packed[key] = (
                    parts[0].expand(w.lanes, *parts[0].shape)
                    if all(t is parts[0] for t in parts)
                    else torch.stack(parts)
                )
                del parts
            for a, b, out in w.packed:
                packed[out] = _batched_pair(
                    packed.pop(a), packed.pop(b), self.layouts[out - offset], w.lanes
                )
            for key in w.packed_outputs:
                for live, tensor in zip(views, packed.pop(key).unbind(), strict=True):
                    live[key] = tensor
                del tensor
            for live in views:
                for a, b, out in w.serial:
                    live[out] = _pair(
                        live.pop(a), live.pop(b), self.layouts[out - offset]
                    )
                part = live.pop(2 * offset - 2).permute(self.order)
                if total is None:
                    total = part
                elif total.requires_grad or part.requires_grad:
                    # Custom autograd functions may return views. In-place
                    # addition would invalidate their backward rule.
                    total = total + part
                else:
                    total.add_(part)
                del part
        assert total is not None
        return total

    def _wavefront_replay(self, operands: tuple[torch.Tensor, ...]) -> torch.Tensor:
        plan = self.wavefront
        assert plan is not None
        from .gate_pair_kernel import launch_fused_disjoint_pair
        from .wavefront_batch_kernel import (
            launch_batched_narrow_direct_product,
            launch_batched_narrow_product,
        )

        values = dict(enumerate(operands))
        batch_sources: dict[int, tuple[torch.Tensor, int]] = {}
        for stage in plan.stages:
            for op in stage:
                if isinstance(op, _WaveSingle):
                    values[op.out] = _pair(
                        values.pop(op.left),
                        values.pop(op.right),
                        self.layouts[op.step],
                        self.output_layouts[op.step] if self.output_layouts else None,
                    )
                    batch_sources.pop(op.left, None)
                    batch_sources.pop(op.right, None)
                    continue
                if isinstance(op, _WaveFusedPair):
                    big = values[op.big]
                    gate1 = values[op.gate1]
                    gate2 = values[op.gate2]
                    out = canonical_output_view(
                        self.layouts[op.second_step],
                        big.dtype,
                        big.device,
                    )
                    style = "n2packed" if op.packed_n2 else "fma"
                    arithmetic = "f64" if big.dtype == torch.complex128 else "u64"
                    launch_fused_disjoint_pair(
                        big,
                        gate1,
                        gate2,
                        out,
                        op.plan,
                        block=op.tile,
                        num_warps=op.warps,
                        variant=f"n1x{op.group}_{style}_{arithmetic}",
                    )
                    values.pop(op.big)
                    values.pop(op.gate1)
                    values.pop(op.gate2)
                    batch_sources.pop(op.big, None)
                    batch_sources.pop(op.gate1, None)
                    batch_sources.pop(op.gate2, None)
                    values[op.out] = out
                    continue
                left_direct = _direct_batch_source(
                    plan,
                    values,
                    batch_sources,
                    op.left,
                    op.left_permutation,
                    op.rows * op.reduction,
                )
                right_direct = _direct_batch_source(
                    plan,
                    values,
                    batch_sources,
                    op.right,
                    op.right_permutation,
                    op.reduction * op.cols,
                )
                left = (
                    left_direct.tensor
                    if left_direct is not None
                    else torch.stack(
                        [values[node].permute(op.left_permutation) for node in op.left]
                    ).contiguous()
                )
                right = (
                    right_direct.tensor
                    if right_direct is not None
                    else torch.stack(
                        [
                            values[node].permute(op.right_permutation)
                            for node in op.right
                        ]
                    ).contiguous()
                )
                batch_out = torch.empty(
                    (len(op.out), op.rows, op.cols),
                    dtype=left.dtype,
                    device=left.device,
                )
                if left_direct is None and right_direct is None:
                    launch_batched_narrow_product(
                        torch.view_as_real(left),
                        torch.view_as_real(right),
                        torch.view_as_real(batch_out),
                        len(op.out),
                        op.rows,
                        op.cols,
                        op.reduction,
                    )
                else:
                    if left_direct is None:
                        assert right_direct is not None
                        left_indices = right_direct.indices
                        left_batch_stride = 0
                        left_layout = right_direct.layout
                    else:
                        left_indices = left_direct.indices
                        left_batch_stride = left_direct.batch_stride
                        left_layout = left_direct.layout
                    if right_direct is None:
                        assert left_direct is not None
                        right_indices = left_direct.indices
                        right_batch_stride = 0
                        right_layout = left_direct.layout
                    else:
                        right_indices = right_direct.indices
                        right_batch_stride = right_direct.batch_stride
                        right_layout = right_direct.layout
                    launch_batched_narrow_direct_product(
                        left,
                        right,
                        batch_out,
                        left_indices,
                        right_indices,
                        len(op.out),
                        op.rows,
                        op.cols,
                        op.reduction,
                        left_batch_stride,
                        right_batch_stride,
                        left_layout,
                        right_layout,
                        left_direct is not None,
                        right_direct is not None,
                    )
                del left, right, left_direct, right_direct
                for node in op.left:
                    values.pop(node)
                    batch_sources.pop(node, None)
                for node in op.right:
                    values.pop(node)
                    batch_sources.pop(node, None)
                for index, node in enumerate(op.out):
                    values[node] = batch_out[index].reshape(op.shape).permute(op.order)
                    batch_sources[node] = (batch_out, index)
                del batch_out
        final = len(operands) + len(self.path) - 1
        return values[final].permute(self.order)

    def _single(self, operands: tuple[torch.Tensor, ...]) -> torch.Tensor:
        live = list(operands)
        hints = self.output_layouts or (None,) * len(self.path)
        for (i, j), layout, hint in zip(self.path, self.layouts, hints, strict=True):
            out = _pair(live[i], live[j], layout, hint)
            live.pop(max(i, j))
            live.pop(min(i, j))
            live.append(out)
        return live[0].permute(self.order)


def _cuts(
    steps: tuple[PairContractionStep, ...], outputs: tuple[int, ...], limit: int
) -> tuple[int, ...]:
    """Cover oversized pair outputs with binary internal edges on a fixed path."""
    sizes = [step.intermediate_size for step in steps]
    if sizes and sizes[-1] > limit:
        raise CapabilityError("Triton TN full output exceeds memory limit")
    edges = [
        {
            label
            for label, dim in zip(step.output_labels, step.output_shape, strict=True)
            if dim == 2 and label not in outputs
        }
        for step in steps
    ]
    selected: list[int] = []
    while max(sizes, default=0) > limit:
        largest = max(range(len(sizes)), key=sizes.__getitem__)
        candidates = edges[largest].difference(selected)
        if not candidates or len(selected) >= 8:
            raise CapabilityError(
                "Triton TN memory limit requires unsupported cuts or more than 256 slices"
            )
        # Prefer edges shared by several oversized intermediates.
        label = max(
            sorted(candidates),
            key=lambda k: sum(
                size
                for size, labels in zip(sizes, edges, strict=True)
                if size > limit and k in labels
            ),
        )
        selected.append(label)
        for i, labels in enumerate(edges):
            if label in labels:
                sizes[i] //= 2
    return tuple(selected)


def _greedy_path(plan: TensorNetworkContractionPlan) -> Path:
    """Match quality_greedy for ordinary circuit edges. Keep general plans intact."""
    masks = []
    bits: dict[int, int] = {}
    counts: dict[int, int] = {}
    outputs = set(plan.output_labels)

    def general() -> Path:
        return _dynamic_path_from_pair_steps(plan.nodes, plan.quality_greedy_path())

    for node in plan.nodes:
        mask = 0
        if len(set(node.labels)) != len(node.labels):
            return general()
        for label, dim in zip(node.labels, node.tensor.shape, strict=True):
            if dim == 1 and label in outputs:
                continue
            if dim != 2:
                return general()
            mask |= bits.setdefault(label, 1 << len(bits))
            counts[label] = counts.get(label, 0) + 1
        masks.append(mask)
    if any(count != (1 if label in outputs else 2) for label, count in counts.items()):
        return general()
    return _binary_path(masks)


def _binary_path(masks: list[int]) -> Path:
    """Return the exact quality-greedy path while scanning only live neighbours."""
    node_count = len(masks)
    if node_count < 2:
        return ()
    max_bits = max(masks).bit_length()
    if max_bits > 4 * node_count + 64:
        return _binary_path_scan(masks)

    # Every ordinary binary bond belongs to at most two live tensors. Keep the
    # owners once so adding a merged tensor visits its real neighbours instead
    # of scanning every active tensor at every contraction.
    owner0 = [-1] * max_bits
    owner1 = [-1] * max_bits
    for key, mask in enumerate(masks):
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            index = bit.bit_length() - 1
            remaining ^= bit
            if owner0[index] < 0:
                owner0[index] = key
            elif owner1[index] < 0:
                owner1[index] = key
            else:
                return _binary_path_scan(masks)

    values = list(masks)
    neighbours: list[set[int]] = [set() for _ in range(node_count)]
    seen = [-1] * node_count
    heap: list[tuple[int, int, int, int]] = []
    for key, mask in enumerate(masks):
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            index = bit.bit_length() - 1
            remaining ^= bit
            other = owner0[index]
            if other == key:
                other = owner1[index]
            if other >= 0 and seen[other] != key:
                seen[other] = key
                neighbours[key].add(other)
                neighbours[other].add(key)
                other_mask = masks[other]
                heap.append(
                    (
                        -(other_mask & mask).bit_count(),
                        (other_mask ^ mask).bit_count(),
                        other,
                        key,
                    )
                )
    heapify(heap)

    active_bits = (1 << node_count) - 1
    path: list[tuple[int, int]] = []
    next_node = node_count
    while active_bits & (active_bits - 1):
        while heap:
            _, _, a, b = heappop(heap)
            if (active_bits >> a) & 1 and (active_bits >> b) & 1:
                break
        else:
            ordered = sorted(
                (values[key].bit_count(), key)
                for key in range(next_node)
                if (active_bits >> key) & 1
            )
            a, b = sorted((ordered[0][1], ordered[1][1]))
        a_position = (active_bits & ((1 << a) - 1)).bit_count()
        b_position = (active_bits & ((1 << b) - 1)).bit_count()
        path.append((a_position, b_position))
        merged = values[a] ^ values[b]
        merged_neighbours = (neighbours[a] | neighbours[b]) - {a, b}
        for other in merged_neighbours:
            other_neighbours = neighbours[other]
            other_neighbours.discard(a)
            other_neighbours.discard(b)
            other_neighbours.add(next_node)
            other_mask = values[other]
            heappush(
                heap,
                (
                    -(other_mask & merged).bit_count(),
                    (other_mask ^ merged).bit_count(),
                    other,
                    next_node,
                ),
            )
        active_bits &= ~((1 << a) | (1 << b))
        active_bits |= 1 << next_node
        values.append(merged)
        neighbours.append(merged_neighbours)
        next_node += 1
    return tuple(path)


def _binary_path_scan(masks: list[int]) -> Path:
    # Stable IDs increase in live-list order, preserving the planner's tie break.
    # Every non-output bit occurs twice. A merge cancels shared indices, so
    # scores between untouched operands cannot change.
    active: dict[int, int] = {}
    heap: list[tuple[int, int, int, int]] = []
    path = []

    def add(key: int, mask: int) -> None:
        for other, x in active.items():
            common = (x & mask).bit_count()
            if common:
                # Cost width is output width + common, hence redundant.
                heappush(heap, (-common, (x ^ mask).bit_count(), other, key))
        active[key] = mask

    for index, mask in enumerate(masks):
        add(index, mask)
    while len(active) > 1:
        while heap:
            _, _, a, b = heappop(heap)
            if a in active and b in active:
                break
        else:
            # Disconnected components only have outer products left.
            a, b = sorted(sorted(active, key=lambda i: active[i].bit_count())[:2])
        order = list(active)
        path.append((order.index(a), order.index(b)))
        add(len(masks) + len(path) - 1, active.pop(a) ^ active.pop(b))
    return tuple(path)


def _lower_path(
    plan: TensorNetworkContractionPlan,
    path: Path,
    strategy: str,
    *,
    memory_limit: int | None = None,
) -> Schedule:
    """Lower one fixed path, including output permutations, without launches."""
    steps = _pair_steps_from_dynamic_path(plan.nodes, plan.output_labels, path)
    shapes = tuple(tuple(node.tensor.shape) for node in plan.nodes)
    peak = max((step.intermediate_size for step in steps), default=prod(shapes[0]))
    cuts: tuple[int, ...] = ()
    axes: tuple[tuple[int, int, int], ...] = ()
    itemsize = plan.nodes[0].tensor.element_size()
    limit = 2**30 if memory_limit is None else min(2**30, memory_limit // itemsize)
    if peak > limit:
        if not steps:
            raise CapabilityError("Triton TN full output exceeds memory limit")
        cuts = _cuts(steps, plan.output_labels, limit)
        axes = tuple(
            (i, axis, cuts.index(label))
            for i, node in enumerate(plan.nodes)
            for axis, label in enumerate(node.labels)
            if label in cuts
        )
        nodes = list(plan.nodes)
        for i, axis, _ in axes:
            node = nodes[i]
            nodes[i] = replace(node, tensor=node.tensor.narrow(axis, 0, 1))
        steps = _pair_steps_from_dynamic_path(nodes, plan.output_labels, path)
        if max(step.intermediate_size for step in steps) > limit:
            raise CapabilityError("Triton TN sliced intermediate exceeds memory limit")
        strategy += "_sliced"
    live = [(shape, _contiguous_strides(shape), prod(shape)) for shape in shapes]
    for i, axis, _ in axes:
        shape, strides, numel = live[i]
        live[i] = (
            (*shape[:axis], 1, *shape[axis + 1 :]),
            strides,
            numel // shape[axis],
        )
    layouts = []
    labels = plan.nodes[0].labels
    layout_cache: dict[
        _PairLayoutKey,
        tuple[
            _CanonicalBMMLayout,
            tuple[int, ...],
            tuple[int, ...],
            _CanonicalBMMLayout,
            tuple[tuple[int, ...], tuple[int, ...], int],
        ],
    ] = {}
    offset_limit = 2**30
    for (i, j), step in zip(path, steps, strict=True):
        # Reorder the smaller operands before the last product when possible.
        labels = plan.output_labels if step is steps[-1] else step.output_labels
        left_live = live[i]
        right_live = live[j]
        cache_key = _pair_layout_cache_key(
            step.left_labels,
            step.right_labels,
            labels,
            left_live[0],
            right_live[0],
        )
        entry = layout_cache.get(cache_key)
        if entry is not None and entry[1] == left_live[1] and entry[2] == right_live[1]:
            layout = entry[3]
            next_live = entry[4]
        else:
            if entry is None:
                canonical = _canonical_bmm_layout_by_labels(
                    step.left_labels,
                    step.right_labels,
                    labels,
                    left_live[0],
                    right_live[0],
                )
                if canonical is None or canonical[2][0] > 65535:
                    raise CapabilityError("pair cannot be lowered to a Triton CUDA BMM")
            else:
                canonical = entry[0]
            layout = _reorder_free_axes_by_strides(
                canonical, left_live[1], right_live[1]
            )
            # Pair kernels write the canonical buffer contiguously and return a
            # permuted view. Preserve those physical strides for the next pair.
            _, _, _, canonical_shape, output_order, _ = layout
            canonical_strides = _contiguous_strides(canonical_shape)
            next_live = (
                tuple(map(canonical_shape.__getitem__, output_order)),
                tuple(map(canonical_strides.__getitem__, output_order)),
                prod(canonical_shape),
            )
            layout_cache[cache_key] = (
                canonical,
                left_live[1],
                right_live[1],
                layout,
                next_live,
            )
        # The real/imag kernel uses signed 32-bit float offsets.
        if max(left_live[2], right_live[2], step.intermediate_size) > offset_limit:
            raise CapabilityError("complex BMM exceeds the 32-bit offset range")
        layouts.append(layout)
        live.pop(max(i, j))
        live.pop(min(i, j))
        live.append(next_live)
    slices = 1 << len(cuts)
    # For short runs the cost of stacking and splitting exceeds the launch savings.
    lanes = 8 if slices >= 8 else 1
    work = (
        _slice_work(path, tuple(layouts), axes, slices, limit, lanes) if cuts else None
    )
    cost = sum(step.estimated_cost for step in steps) * slices
    if work:
        cost -= (slices - 1) * sum(
            steps[out - len(shapes)].estimated_cost for _, _, out in work.shared
        )
    output_layouts = (
        (None,) * len(layouts)
        if cuts
        else _outer_output_layouts(tuple(layouts), path, len(shapes))
    )
    step_meta = None if cuts else collect_step_meta(plan, tuple(layouts), path, steps)
    wavefront = (
        None
        if cuts
        else _build_wavefront_plan(
            path,
            tuple(layouts),
            shapes,
            output_layouts,
            step_meta,
            plan.nodes[0].tensor.dtype,
        )
    )
    return Schedule(
        path,
        tuple(layouts),
        tuple(labels.index(k) for k in plan.output_labels),
        shapes,
        max((step.intermediate_size for step in steps), default=prod(shapes[0])),
        cost,
        strategy,
        cuts,
        axes,
        peak,
        work,
        output_layouts,
        wavefront,
    )


def _fusion_order_is_better(
    plan: TensorNetworkContractionPlan,
    baseline: Schedule,
    candidate: Schedule,
) -> bool:
    """Accept a reorder only under exact execution and memory guardrails."""
    if candidate.cuts or candidate.wavefront is None:
        return False
    baseline_wavefront = baseline.wavefront
    baseline_fused = 0 if baseline_wavefront is None else baseline_wavefront.fused_pairs
    baseline_batched = (
        0 if baseline_wavefront is None else baseline_wavefront.batched_ops
    )
    candidate_wavefront = candidate.wavefront
    if candidate_wavefront.fused_pairs <= baseline_fused:
        return False
    if candidate_wavefront.batched_ops < baseline_batched:
        return False
    if candidate.estimated_cost > baseline.estimated_cost:
        return False
    if candidate.peak_elements > baseline.peak_elements:
        return False
    masks = _binary_masks(plan)
    if masks is not None:
        original_cost = _path_cost(masks, baseline.path)
        candidate_cost = _path_cost(masks, candidate.path)
        if any(
            after > before
            for before, after in zip(original_cost, candidate_cost, strict=True)
        ):
            return False
    baseline_live = _live_peak_elements(
        baseline.path, baseline.layouts, baseline.shapes
    )
    candidate_live = _live_peak_elements(
        candidate.path, candidate.layouts, candidate.shapes
    )
    # A reordered tree can keep every intermediate and the total below one
    # extra 4 KiB cache line of temporary storage while enabling many more
    # fusions. Larger live-memory growth is rejected outright.
    return candidate_live <= baseline_live + _FUSION_ORDER_LIVE_PEAK_SLACK


def _fusion_tree_is_admissible(
    plan: TensorNetworkContractionPlan,
    baseline: Schedule,
    candidate: Schedule,
) -> bool:
    """Guard alternative contraction trees without requiring equal scalar cost."""
    if candidate.cuts or candidate.wavefront is None:
        return False
    if candidate.peak_elements > baseline.peak_elements:
        return False
    masks = _binary_masks(plan)
    if masks is not None and not fusion_tree_within_budget(
        _path_cost(masks, candidate.path),
        _path_cost(masks, baseline.path),
    ):
        return False
    baseline_live = _live_peak_elements(
        baseline.path, baseline.layouts, baseline.shapes
    )
    candidate_live = _live_peak_elements(
        candidate.path, candidate.layouts, candidate.shapes
    )
    return candidate_live <= baseline_live + _FUSION_ORDER_LIVE_PEAK_SLACK


def _fusion_schedule_gain(schedule: Schedule) -> int:
    """Estimate kernel-launch savings from exact fused-pair configurations."""
    wavefront = schedule.wavefront
    if wavefront is None:
        return 0
    return sum(
        fusion_configuration_gain(operation.group, operation.packed_n2)
        for stage in wavefront.stages
        for operation in stage
        if isinstance(operation, _WaveFusedPair)
    )


def _fusion_schedule_key(schedule: Schedule) -> tuple[int, int, int, int, int]:
    """Rank exact schedules by measured fusion gain, then lower overhead."""
    wavefront = schedule.wavefront
    fused = 0 if wavefront is None else wavefront.fused_pairs
    batched = 0 if wavefront is None else wavefront.batched_ops
    live = _live_peak_elements(schedule.path, schedule.layouts, schedule.shapes)
    return (
        _fusion_schedule_gain(schedule),
        fused,
        batched,
        -live,
        -schedule.estimated_cost,
    )


def prepare(
    plan: TensorNetworkContractionPlan,
    path: Path | None = None,
    *,
    memory_limit: int | None = None,
) -> Schedule:
    """Lower all pairs once, including output permutations, without launching kernels."""
    if not plan.nodes:
        raise CapabilityError("Triton TN requires at least one operand")
    if path is not None:
        return _lower_path(plan, path, "explicit", memory_limit=memory_limit)

    prewarmed = prewarm_binary_search_from_plan(plan)
    path = _greedy_path(plan)
    finish_binary_search_prewarm(plan, path, prewarmed)
    path, strategy = select_tail(plan, path)
    path, refined = refine_binary_path(plan, path)
    if refined:
        strategy += "_rotated"
    search_incumbent = path
    path, searched = search_binary_path(plan, path)
    if searched:
        strategy += "_searched"
    baseline = _lower_path(plan, path, strategy, memory_limit=memory_limit)
    if (
        baseline.cuts
        or len(baseline.path) < 2
        or baseline.peak_elements < _GATE_PAIR_MIN_ELEMENTS
    ):
        return baseline

    best = baseline
    best_key = _fusion_schedule_key(baseline)
    tree_paths = [baseline.path]
    tree_paths.extend(
        candidate_path
        for candidate_path in search_fusion_candidates(plan, search_incumbent)
        if candidate_path != baseline.path
    )
    seen_trees = {baseline.path}
    for tree_index, tree_path in enumerate(tree_paths):
        if tree_path == baseline.path:
            tree_schedule = baseline
            tree_strategy = strategy
        else:
            if tree_path in seen_trees:
                continue
            seen_trees.add(tree_path)
            tree_strategy = f"{strategy}_fusion_tree_{tree_index}"
            try:
                tree_schedule = _lower_path(
                    plan,
                    tree_path,
                    tree_strategy,
                    memory_limit=memory_limit,
                )
            except CapabilityError:
                continue
            if not _fusion_tree_is_admissible(plan, baseline, tree_schedule):
                continue
            tree_key = _fusion_schedule_key(tree_schedule)
            if tree_key > best_key:
                best = tree_schedule
                best_key = tree_key

        tree_steps = _pair_steps_from_dynamic_path(
            plan.nodes,
            plan.output_labels,
            tree_schedule.path,
        )
        tree_metas = collect_step_meta(
            plan,
            tree_schedule.layouts,
            tree_schedule.path,
            tree_steps,
        )
        for candidate_path in fusion_order_candidates(
            plan,
            tree_schedule.path,
            tree_schedule,
            tree_metas,
        ):
            try:
                candidate = _lower_path(
                    plan,
                    candidate_path,
                    f"{tree_strategy}_fusion_ordered",
                    memory_limit=memory_limit,
                )
            except CapabilityError:
                continue
            if not _fusion_order_is_better(plan, tree_schedule, candidate):
                continue
            candidate_key = _fusion_schedule_key(candidate)
            if candidate_key > best_key:
                best = candidate
                best_key = candidate_key
    return best


def refresh_inputs(
    program: CircuitIR, slots: tuple[tuple[int, torch.Tensor], ...]
) -> bool:
    """Update only symbolic gates in a private packed copy of a sealed circuit."""
    for index, target in slots:
        matrix = gate_matrix(
            program.instructions[index],
            bsz=1,
            device=target.device,
            dtype=target.dtype,
        )
        if matrix.requires_grad or matrix.numel() != target.numel():
            return False
        target.copy_(matrix.reshape_as(target))
    return True
