"""Exact CUDA contraction of a fixed, optionally sliced circuit tensor network."""

from __future__ import annotations

from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush
from math import prod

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
    canonical_output_view,
    collect_step_meta,
)
from .slicing import SliceWork, _slice_work
from .stride_layout import (
    _contiguous_strides,
    _outer_output_layouts,
    _OutputLayout,
    _pair_layout_cache_key,
    _pair_layout_descriptors,
    _PairLayoutKey,
    _reorder_free_axes_by_strides,
)
from .stride_layout import (
    _pack_stride_layout as _pack_stride_layout,
)
from .stride_layout import (
    _reorder_free_axes_by_stride as _reorder_free_axes_by_stride,
)
from .tail import select_tail
from .tree_refine import _binary_masks, _path_cost, refine_binary_path
from .wavefront import (
    _DirectBatchSource,
    _FUSION_ORDER_LIVE_PEAK_SLACK,
    _build_wavefront_plan,
    _direct_batch_source,
    _live_peak_elements,
    _WavefrontPlan,
    _WaveBatch,
    _WaveFusedNetwork,
    _WaveFusedPair,
    _WaveSingle,
)
from .wavefront import (
    _MAX_BATCH_ADDRESS_TABLES as _MAX_BATCH_ADDRESS_TABLES,
)
from .wavefront import (
    _cached_batch_addresses as _cached_batch_addresses,
)
from .wavefront import (
    _gate_pair_configuration as _gate_pair_configuration,
)

Path = tuple[tuple[int, int], ...]

# FP64 schedule costs use integer weights in units of 1e-12 ms.  The weights
# come from a relative-error fit to A800 complex128 CUDA-graph timings, with a
# 2 us floor for each lowered kernel.
_FP64_SINGLE_TRAFFIC_WORK = 9_562
_FP64_FUSED_PAIR_COMPUTE_WORK = 1_179
_FP64_FUSED_NETWORK_COMPUTE_WORK = 731
_FP64_KERNEL_LAUNCH_WORK = 2_000_000_000


def _multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    from flagquantum.simulation.kernels.triton.numerics.complex_bmm import tn_matmul

    return tn_matmul(left, right)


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


def _batched_pair(
    left: torch.Tensor, right: torch.Tensor, layout: _CanonicalBMMLayout, lanes: int
) -> torch.Tensor:
    lp, rp, (batch, m, n), shape, order, groups = layout
    k = prod(groups[2])
    a = _group_axes(left, (0, *(i + 1 for i in lp)), (lanes * batch, m, k))
    b = _group_axes(right, (0, *(i + 1 for i in rp)), (lanes * batch, k, n))
    result = _multiply(a.resolve_conj().resolve_neg(), b.resolve_conj().resolve_neg())
    return result.reshape(lanes, *shape).permute(0, *(i + 1 for i in order))


def _batch_member_groups(
    batch_sources: dict[int, tuple[torch.Tensor, int]],
    left: tuple[int, ...],
    right: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    """Partition batched contractions by their producer allocations.

    A batch assembled from several earlier batch outputs needs an address
    table when represented by one direct launch.  CUDA-graph capture cannot
    create that table because the producer addresses are dynamic.  Keeping
    each shared producer allocation in its own subgroup instead turns the
    addresses into compile-time row indices, which are cached before capture.
    """

    grouped: dict[tuple[tuple[int, int], tuple[int, int]], list[int]] = {}
    for position, (left_node, right_node) in enumerate(
        zip(left, right, strict=True)
    ):
        left_producer = batch_sources.get(left_node)
        right_producer = batch_sources.get(right_node)
        left_key = (
            (1, id(left_producer[0]))
            if left_producer is not None
            else (0, 0)
        )
        right_key = (
            (1, id(right_producer[0]))
            if right_producer is not None
            else (0, 0)
        )
        grouped.setdefault((left_key, right_key), []).append(position)
    return tuple(tuple(positions) for positions in grouped.values())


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
    step_costs: tuple[int, ...] = ()
    dtype: torch.dtype | None = None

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
        from .network_kernel import launch_fused_network_f64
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
                if isinstance(op, _WaveFusedNetwork):
                    big = values[op.big]
                    gates = (
                        values[op.gate0],
                        values[op.gate1],
                        values[op.gate2],
                        values[op.gate3],
                    )
                    out = canonical_output_view(
                        self.layouts[op.fourth_step],
                        big.dtype,
                        big.device,
                    )
                    launch_fused_network_f64(
                        big,
                        gates,
                        out,
                        op.plan,
                        tile=op.tile,
                        num_warps=op.warps,
                    )
                    for node in (
                        op.big,
                        op.gate0,
                        op.gate1,
                        op.gate2,
                        op.gate3,
                    ):
                        values.pop(node)
                        batch_sources.pop(node, None)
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
                runs: list[
                    tuple[
                        tuple[int, ...],
                        _DirectBatchSource | None,
                        _DirectBatchSource | None,
                    ]
                ] = []
                member_groups = _batch_member_groups(
                    batch_sources,
                    op.left,
                    op.right,
                )
                if left_direct is not None and right_direct is not None:
                    runs.append(
                        (
                            tuple(range(len(op.out))),
                            left_direct,
                            right_direct,
                        )
                    )
                    if (
                        len(member_groups) > 1
                        and not torch.cuda.is_current_stream_capturing()
                    ):
                        # Graph capture cannot create new row-index tables.
                        # Seed the allocation-local tables while the original
                        # whole-batch address-table path is still available.
                        for positions in member_groups:
                            left_nodes = tuple(
                                op.left[index] for index in positions
                            )
                            right_nodes = tuple(
                                op.right[index] for index in positions
                            )
                            if all(
                                node in batch_sources for node in left_nodes
                            ):
                                _direct_batch_source(
                                    plan,
                                    values,
                                    batch_sources,
                                    left_nodes,
                                    op.left_permutation,
                                    op.rows * op.reduction,
                                )
                            if all(
                                node in batch_sources
                                for node in right_nodes
                            ):
                                _direct_batch_source(
                                    plan,
                                    values,
                                    batch_sources,
                                    right_nodes,
                                    op.right_permutation,
                                    op.reduction * op.cols,
                                )
                else:
                    for positions in member_groups:
                        left_nodes = tuple(op.left[index] for index in positions)
                        right_nodes = tuple(
                            op.right[index] for index in positions
                        )
                        runs.append(
                            (
                                positions,
                                _direct_batch_source(
                                    plan,
                                    values,
                                    batch_sources,
                                    left_nodes,
                                    op.left_permutation,
                                    op.rows * op.reduction,
                                ),
                                _direct_batch_source(
                                    plan,
                                    values,
                                    batch_sources,
                                    right_nodes,
                                    op.right_permutation,
                                    op.reduction * op.cols,
                                ),
                            )
                        )
                for positions, left_direct, right_direct in runs:
                    left = (
                        left_direct.tensor
                        if left_direct is not None
                        else torch.stack(
                            [
                                values[op.left[index]].permute(
                                    op.left_permutation
                                )
                                for index in positions
                            ]
                        ).contiguous()
                    )
                    right = (
                        right_direct.tensor
                        if right_direct is not None
                        else torch.stack(
                            [
                                values[op.right[index]].permute(
                                    op.right_permutation
                                )
                                for index in positions
                            ]
                        ).contiguous()
                    )
                    batch_out = torch.empty(
                        (len(positions), op.rows, op.cols),
                        dtype=left.dtype,
                        device=left.device,
                    )
                    if left_direct is None and right_direct is None:
                        launch_batched_narrow_product(
                            torch.view_as_real(left),
                            torch.view_as_real(right),
                            torch.view_as_real(batch_out),
                            len(positions),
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
                            len(positions),
                            op.rows,
                            op.cols,
                            op.reduction,
                            left_batch_stride,
                            right_batch_stride,
                            left_layout,
                            right_layout,
                            left_direct is not None,
                            right_direct is not None,
                            left_direct is not None
                            and left_direct.address_table,
                            right_direct is not None
                            and right_direct.address_table,
                        )
                    for local_index, position in enumerate(positions):
                        node = op.out[position]
                        values[node] = (
                            batch_out[local_index]
                            .reshape(op.shape)
                            .permute(op.order)
                        )
                        batch_sources[node] = (batch_out, local_index)
                    del left, right, batch_out, left_direct, right_direct
                for node in op.left:
                    values.pop(node)
                    batch_sources.pop(node, None)
                for node in op.right:
                    values.pop(node)
                    batch_sources.pop(node, None)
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
        tuple(step.estimated_cost for step in steps),
        plan.nodes[0].tensor.dtype,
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
    gain = 0
    for stage in wavefront.stages:
        for operation in stage:
            if isinstance(operation, _WaveFusedPair):
                gain += fusion_configuration_gain(
                    operation.group,
                    operation.packed_n2,
                )
            elif isinstance(operation, _WaveFusedNetwork):
                gain += operation.gain
    return gain


def _generic_contraction_traffic(layout: _CanonicalBMMLayout) -> int:
    """Return complex elements read and written by a generic contraction."""
    batch, rows, cols = layout[2]
    reduction = prod(layout[5][2])
    return batch * (rows * reduction + reduction * cols + rows * cols)


def _generic_contraction_work(layout: _CanonicalBMMLayout) -> int:
    """Estimate the calibrated cost of one un-fused FP64 contraction."""
    return (
        _FP64_SINGLE_TRAFFIC_WORK * _generic_contraction_traffic(layout)
        + _FP64_KERNEL_LAUNCH_WORK
    )


def _estimated_schedule_work(schedule: Schedule) -> int:
    """Estimate relative kernel time from exact schedule-lowering metadata."""
    if not schedule.step_costs or schedule.cuts:
        return schedule.estimated_cost

    wavefront = schedule.wavefront
    if wavefront is None:
        return sum(
            _generic_contraction_work(layout) for layout in schedule.layouts
        )

    work = 0
    for stage in wavefront.stages:
        for operation in stage:
            if isinstance(operation, _WaveSingle):
                layout = schedule.layouts[operation.step]
                work += _generic_contraction_work(layout)
                continue
            if isinstance(operation, _WaveBatch):
                layout = schedule.layouts[operation.steps[0]]
                traffic = len(operation.steps) * (
                    _generic_contraction_traffic(layout)
                )
                work += (
                    _FP64_SINGLE_TRAFFIC_WORK * traffic
                    + _FP64_KERNEL_LAUNCH_WORK
                )
                continue
            if isinstance(operation, _WaveFusedPair):
                cost = (
                    schedule.step_costs[operation.first_step]
                    + schedule.step_costs[operation.second_step]
                )
                work += (
                    _FP64_FUSED_PAIR_COMPUTE_WORK * (2 * cost)
                    + _FP64_KERNEL_LAUNCH_WORK
                )
                continue
            if isinstance(operation, _WaveFusedNetwork):
                cost = sum(
                    schedule.step_costs[step]
                    for step in (
                        operation.first_step,
                        operation.second_step,
                        operation.third_step,
                        operation.fourth_step,
                    )
                )
                work += (
                    _FP64_FUSED_NETWORK_COMPUTE_WORK * (2 * cost)
                    + _FP64_KERNEL_LAUNCH_WORK
                )
                continue
            raise TypeError(f"unexpected wavefront operation {operation!r}")
    return work


def _fusion_schedule_key(
    schedule: Schedule,
) -> tuple[int, ...]:
    """Rank exact schedules, using calibrated costs for FP64 only."""
    wavefront = schedule.wavefront
    fused = 0 if wavefront is None else wavefront.fused_pairs
    fused_networks = 0 if wavefront is None else wavefront.fused_networks
    batched = 0 if wavefront is None else wavefront.batched_ops
    live = _live_peak_elements(schedule.path, schedule.layouts, schedule.shapes)
    if schedule.dtype == torch.complex128:
        return (
            -_estimated_schedule_work(schedule),
            _fusion_schedule_gain(schedule),
            fused,
            batched,
            -live,
            -schedule.estimated_cost,
        )
    saved_launches = fused + fused_networks
    return (
        saved_launches,
        fused_networks,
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
