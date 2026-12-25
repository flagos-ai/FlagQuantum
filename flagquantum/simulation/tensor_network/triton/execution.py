"""Exact CUDA contraction of a fixed, optionally sliced circuit tensor network."""

from __future__ import annotations

from dataclasses import dataclass, replace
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
from .path_search import (
    finish_binary_search_prewarm,
    prewarm_binary_search_from_plan,
    search_binary_path,
)
from .tail import select_tail
from .tree_refine import refine_binary_path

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


def prepare(
    plan: TensorNetworkContractionPlan,
    path: Path | None = None,
    *,
    memory_limit: int | None = None,
) -> Schedule:
    """Lower all pairs once, including output permutations, without launching kernels."""
    if not plan.nodes:
        raise CapabilityError("Triton TN requires at least one operand")
    strategy = "explicit"
    if path is None:
        prewarmed = prewarm_binary_search_from_plan(plan)
        path = _greedy_path(plan)
        finish_binary_search_prewarm(plan, path, prewarmed)
        path, strategy = select_tail(plan, path)
        path, refined = refine_binary_path(plan, path)
        if refined:
            strategy += "_rotated"
        path, searched = search_binary_path(plan, path)
        if searched:
            strategy += "_searched"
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
    )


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
