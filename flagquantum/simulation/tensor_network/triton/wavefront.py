"""Wavefront planning for batched and fused Triton tensor-network pairs."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod

import torch

from flagquantum.simulation.kernels.real_imag import _CanonicalBMMLayout

from .fusion_order import fusion_configuration_gain
from .network_plan_builder import (
    FusedNetworkPlan,
    build_fused_network_plan,
    fused_network_launch_configuration,
)
from .plan_builder import (
    GATE_PAIR_MIN_ELEMENTS as _GATE_PAIR_MIN_ELEMENTS,
)
from .plan_builder import (
    FusedPairPlan,
    PairStepMeta,
    build_fused_pair_plan,
    gate_pair_configuration,
    gate_pair_launch_configuration,
)
from .stride_layout import _OutputLayout, _pack_stride_layout

Path = tuple[tuple[int, int], ...]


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
class _WaveFusedNetwork:
    first_step: int
    second_step: int
    third_step: int
    fourth_step: int
    big: int
    gate0: int
    gate1: int
    gate2: int
    gate3: int
    out: int
    plan: FusedNetworkPlan
    tile: int
    warps: int
    gain: int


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


_WaveOp = _WaveSingle | _WaveFusedPair | _WaveFusedNetwork | _WaveBatch
_WAVEFRONT_BATCH_MIN = 4
_WAVEFRONT_REDUCTIONS = frozenset((1, 2, 4, 8, 16))
_WAVEFRONT_MAX_LOCAL_ELEMENTS = 64
_WAVEFRONT_MAX_BATCH_ELEMENTS = 2**28
_WAVEFRONT_MIN_PEAK_SLACK = 512
_FUSION_ORDER_LIVE_PEAK_SLACK = 512
_MAX_BATCH_ADDRESS_TABLES = 64
# Fixed-path A800 FP64 measurements put the crossover between 2**18 and
# 2**20 elements: the cross-step network was 4.0% slower at 2**18 and 0.56%
# faster at 2**20.  Keep contiguous networks enabled at both sizes and gate
# only the non-adjacent variant at the measured crossover.
_CROSS_STEP_FUSION_MIN_ELEMENTS = 1 << 20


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
    fused_networks: int = 0
    _indices_cache: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _address_cache: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )


@dataclass(frozen=True)
class _DirectBatchSource:
    tensor: torch.Tensor
    indices: torch.Tensor
    batch_stride: int
    layout: tuple[int, ...]
    address_table: bool = False


def _is_current_stream_capturing(device: torch.device) -> bool:
    backend = torch.get_device_module(device)
    check = getattr(backend, "is_current_stream_capturing", None)
    if check is None:
        return False
    context = getattr(backend, "device", None)
    if context is None:
        return bool(check())
    with context(device):
        return bool(check())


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
    for position, (left_node, right_node) in enumerate(zip(left, right, strict=True)):
        left_producer = batch_sources.get(left_node)
        right_producer = batch_sources.get(right_node)
        left_key = (1, id(left_producer[0])) if left_producer is not None else (0, 0)
        right_key = (1, id(right_producer[0])) if right_producer is not None else (0, 0)
        grouped.setdefault((left_key, right_key), []).append(position)
    return tuple(tuple(positions) for positions in grouped.values())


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
    if _is_current_stream_capturing(device):
        return None
    table = torch.tensor(indices, dtype=torch.int32, device=device)
    plan._indices_cache[key] = table
    return table


def _cached_batch_addresses(
    plan: _WavefrontPlan,
    device: torch.device,
    addresses: tuple[int, ...],
) -> torch.Tensor | None:
    """Return a persistent device pointer table safe to capture in a graph."""
    key = (device, addresses)
    cached = plan._address_cache.get(key)
    if cached is not None:
        return cached
    if _is_current_stream_capturing(device):
        return None
    if len(plan._address_cache) >= _MAX_BATCH_ADDRESS_TABLES:
        return None
    table = torch.tensor(addresses, dtype=torch.int64, device=device)
    plan._address_cache[key] = table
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
        tensor.shape == first.shape and tensor.stride() == first.stride()
        for tensor in tensors
    ):
        view = first.permute(permutation)
        layout = _pack_stride_layout(tuple(view.shape), tuple(view.stride()))
        if view.numel() == expected_elements and layout is not None:
            storage_ptr = first.untyped_storage().data_ptr()
            same_storage = all(
                tensor.untyped_storage().data_ptr() == storage_ptr for tensor in tensors
            )
            if same_storage:
                if (
                    all(tensor.data_ptr() == first.data_ptr() for tensor in tensors)
                    and first.is_contiguous()
                    and first.stride(-1) == 1
                ):
                    indices = _cached_batch_indices(
                        plan, first.device, (0,) * len(nodes)
                    )
                    if indices is not None:
                        return _DirectBatchSource(first, indices, 0, layout)
            else:
                addresses = _cached_batch_addresses(
                    plan,
                    first.device,
                    tuple(tensor.data_ptr() for tensor in tensors),
                )
                if addresses is not None:
                    return _DirectBatchSource(
                        first,
                        addresses,
                        0,
                        layout,
                        address_table=True,
                    )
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

            launch = gate_pair_launch_configuration(fused_plan, dtype)
            if launch.group == 0:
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
                packed_n2=launch.packed_n2,
                group=launch.group,
                tile=launch.tile,
                warps=launch.warps,
            )
            step += 2

    fused_operations: dict[int, _WaveFusedPair | _WaveFusedNetwork] = dict(
        fused_by_second
    )
    fused_networks = 0
    ordered_pairs = sorted(
        fused_by_second.items(),
        key=lambda item: item[1].first_step,
    )

    def fuse_network(
        producer: _WaveFusedPair,
        consumer: _WaveFusedPair,
        *,
        min_tile: int = 0,
        min_big_elements: int = 0,
    ) -> _WaveFusedNetwork | None:
        big_elements = sizes[producer.big]
        if big_elements < max(16, min_big_elements) or big_elements & (
            big_elements - 1
        ):
            return None
        try:
            network_plan = build_fused_network_plan(
                producer.plan,
                consumer.plan,
                state_bits=big_elements.bit_length() - 1,
            )
        except ValueError:
            return None
        network_launch = fused_network_launch_configuration(network_plan, dtype)
        if network_launch is None or network_launch[0] < min_tile:
            return None
        return _WaveFusedNetwork(
            first_step=producer.first_step,
            second_step=producer.second_step,
            third_step=consumer.first_step,
            fourth_step=consumer.second_step,
            big=producer.big,
            gate0=producer.gate1,
            gate1=producer.gate2,
            gate2=consumer.gate1,
            gate3=consumer.gate2,
            out=consumer.out,
            plan=network_plan,
            tile=network_launch[0],
            warps=network_launch[1],
            gain=(
                fusion_configuration_gain(
                    producer.group,
                    producer.packed_n2,
                )
                + fusion_configuration_gain(
                    consumer.group,
                    consumer.packed_n2,
                )
            ),
        )

    merged_pairs: set[int] = set()
    pair_index = 0
    while pair_index + 1 < len(ordered_pairs):
        _, producer = ordered_pairs[pair_index]
        _, consumer = ordered_pairs[pair_index + 1]
        if (
            consumer.first_step != producer.second_step + 1
            or consumer.big != producer.out
        ):
            pair_index += 1
            continue
        fused_network = fuse_network(producer, consumer)
        if fused_network is None:
            pair_index += 1
            continue
        fused_operations.pop(producer.second_step)
        fused_operations[consumer.second_step] = fused_network
        fused_networks += 1
        merged_pairs.update((producer.second_step, consumer.second_step))
        pair_index += 2

    pairs_by_first = {pair.first_step: pair for _, pair in ordered_pairs}
    for _, producer in ordered_pairs:
        if producer.second_step in merged_pairs:
            continue
        producer_consumers = consumers.get(producer.out, ())
        if len(producer_consumers) != 1:
            continue
        cross_consumer = pairs_by_first.get(producer_consumers[0])
        if (
            cross_consumer is None
            or cross_consumer is producer
            or cross_consumer.second_step in merged_pairs
            or cross_consumer.big != producer.out
            or cross_consumer.first_step == producer.second_step + 1
        ):
            continue
        fused_network = fuse_network(
            producer,
            cross_consumer,
            min_tile=4,
            min_big_elements=_CROSS_STEP_FUSION_MIN_ELEMENTS,
        )
        if fused_network is None:
            continue
        fused_operations.pop(producer.second_step)
        fused_operations[cross_consumer.second_step] = fused_network
        fused_networks += 1
        merged_pairs.update((producer.second_step, cross_consumer.second_step))

    def fusion_steps(
        operation: _WaveFusedPair | _WaveFusedNetwork,
    ) -> tuple[int, ...]:
        if isinstance(operation, _WaveFusedNetwork):
            return (
                operation.first_step,
                operation.second_step,
                operation.third_step,
                operation.fourth_step,
            )
        return operation.first_step, operation.second_step

    def stage_peak(stages: tuple[tuple[_WaveOp, ...], ...]) -> int:
        """Measure live elements for one operation order."""
        live_mid.clear()
        live_total = 0
        wave_peak = base_elements
        for stage in stages:
            for op in stage:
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
                if isinstance(op, _WaveFusedNetwork):
                    out_size = sizes[op.out]
                    wave_peak = max(wave_peak, base_elements + live_total + out_size)
                    for node in (
                        op.big,
                        op.gate0,
                        op.gate1,
                        op.gate2,
                        op.gate3,
                    ):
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
        return wave_peak

    def assemble(
        fusions: dict[int, _WaveFusedPair | _WaveFusedNetwork],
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
        result = tuple(stages)
        return result, batch_count, batched_ops, stage_peak(result)

    def skipped_steps_for(
        fusions: dict[int, _WaveFusedPair | _WaveFusedNetwork],
    ) -> set[int]:
        return {
            step
            for operation in fusions.values()
            for step in fusion_steps(operation)
            if step not in fusions
        }

    def assemble_fusions(
        fusions: dict[int, _WaveFusedPair | _WaveFusedNetwork],
    ) -> tuple[
        tuple[tuple[_WaveOp, ...], ...],
        int,
        int,
        int,
    ]:
        return assemble(fusions, skipped_steps_for(fusions))

    def fusion_pair_count(
        fusions: dict[int, _WaveFusedPair | _WaveFusedNetwork],
    ) -> int:
        return sum(
            2 if isinstance(operation, _WaveFusedNetwork) else 1
            for operation in fusions.values()
        )

    def schedule_rank(
        stages: tuple[tuple[_WaveOp, ...], ...],
    ) -> tuple[int, int, int]:
        kernels = 0
        fusion_gain = 0
        batched_ops = 0
        for stage in stages:
            kernels += len(stage)
            for operation in stage:
                if isinstance(operation, _WaveFusedPair):
                    fusion_gain += fusion_configuration_gain(
                        operation.group,
                        operation.packed_n2,
                    )
                elif isinstance(operation, _WaveFusedNetwork):
                    fusion_gain += operation.gain
                elif isinstance(operation, _WaveBatch):
                    batched_ops += len(operation.steps)
        return kernels, -fusion_gain, -batched_ops

    def select_fusions(peak_budget: int) -> tuple[
        dict[int, _WaveFusedPair | _WaveFusedNetwork],
        tuple[tuple[_WaveOp, ...], ...],
        int,
        int,
        int,
    ]:
        def improve(
            initial: dict[int, _WaveFusedPair | _WaveFusedNetwork],
        ) -> tuple[
            dict[int, _WaveFusedPair | _WaveFusedNetwork],
            tuple[tuple[_WaveOp, ...], ...],
            int,
            int,
            int,
        ]:
            selected = dict(initial)
            stages, batches, batched, peak = assemble_fusions(selected)
            rank = schedule_rank(stages)
            remaining = [step for step in fused_operations if step not in selected]
            while remaining:
                choice = None
                for step in remaining:
                    trial = dict(selected)
                    trial[step] = fused_operations[step]
                    trial_result = assemble_fusions(trial)
                    trial_stages, _, _, trial_peak = trial_result
                    if trial_peak > peak_budget:
                        continue
                    trial_rank = schedule_rank(trial_stages)
                    if trial_rank >= rank:
                        continue
                    candidate = (trial_rank, step, trial, trial_result)
                    if choice is None or candidate[:2] < choice[:2]:
                        choice = candidate
                if choice is None:
                    break
                rank, step, selected, trial_result = choice
                stages, batches, batched, peak = trial_result
                remaining.remove(step)
            return selected, stages, batches, batched, peak

        # Try both directions because a fusion can change the live range of
        # its neighbours. Keep every intermediate schedule within the same
        # peak as the batching-only schedule.
        feasible = dict(fused_operations)
        while feasible:
            stages, _, _, peak = assemble_fusions(feasible)
            if peak <= peak_budget:
                break
            choice = None
            for step in feasible:
                trial = dict(feasible)
                del trial[step]
                trial_result = assemble_fusions(trial)
                trial_stages, _, _, trial_peak = trial_result
                candidate = (
                    trial_peak,
                    schedule_rank(trial_stages),
                    step,
                    trial,
                    trial_result,
                )
                if choice is None or candidate[:3] < choice[:3]:
                    choice = candidate
            assert choice is not None
            _, _, _, feasible, trial_result = choice

        from_all = improve(feasible)
        from_empty = improve({})
        if (
            schedule_rank(from_all[1]),
            from_all[4],
        ) <= (
            schedule_rank(from_empty[1]),
            from_empty[4],
        ):
            return from_all
        return from_empty

    def ordered_operations(
        fusions: dict[int, _WaveFusedPair | _WaveFusedNetwork],
    ) -> list[_WaveSingle | _WaveFusedPair | _WaveFusedNetwork]:
        """Emit each fusion after all unrelated intervening path steps."""
        fused_by_last = {
            fusion_steps(operation)[-1]: operation for operation in fusions.values()
        }
        covered = {
            step for operation in fusions.values() for step in fusion_steps(operation)
        }
        operations: list[_WaveSingle | _WaveFusedPair | _WaveFusedNetwork] = []
        for step in range(len(records)):
            fused = fused_by_last.get(step)
            if fused is not None:
                operations.append(fused)
            elif step not in covered:
                _, left, right, out, *_ = records[step]
                operations.append(_WaveSingle(step, left, right, out))
        return operations

    def original_order_stages() -> tuple[tuple[_WaveOp, ...], ...]:
        """Keep path order and emit each fusion before its covered steps."""
        return tuple((operation,) for operation in ordered_operations(fused_operations))

    def topological_batch_stages(
        peak_budget: int,
    ) -> (
        tuple[
            tuple[tuple[_WaveOp, ...], ...],
            int,
            int,
            int,
        ]
        | None
    ):
        """Batch ready contractions without reordering future dependencies.

        Depth barriers can move every shallow contraction ahead of deep
        chains, increasing live memory even though each batch is small.  Keep
        the exact path order as the priority and only pull forward later
        single-step contractions whose inputs are already live.
        """

        def signature(
            operation: _WaveSingle,
        ) -> tuple[object, ...] | None:
            if hints[operation.step] is not None:
                return None
            layout = layouts[operation.step]
            batch, rows, columns = layout[2]
            reduction = prod(layout[5][2])
            local_size = max(
                rows * reduction,
                reduction * columns,
                rows * columns,
            )
            if (
                batch != 1
                or reduction not in _WAVEFRONT_REDUCTIONS
                or local_size > _WAVEFRONT_MAX_LOCAL_ELEMENTS
            ):
                return None
            return records[operation.step][5]

        def operation_inputs(
            operation: _WaveSingle | _WaveFusedPair | _WaveFusedNetwork,
        ) -> tuple[int, ...]:
            if isinstance(operation, _WaveSingle):
                return operation.left, operation.right
            if isinstance(operation, _WaveFusedPair):
                return operation.big, operation.gate1, operation.gate2
            return (
                operation.big,
                operation.gate0,
                operation.gate1,
                operation.gate2,
                operation.gate3,
            )

        pending = ordered_operations(fused_operations)
        pending_live: set[int] = set()
        live_total = 0
        peak = base_elements
        stages: list[tuple[_WaveOp, ...]] = []
        batch_count = 0
        batched_ops = 0

        def ready(operation: _WaveSingle) -> bool:
            return all(
                node < offset or node in pending_live
                for node in (operation.left, operation.right)
            )

        while pending:
            first = pending[0]
            chosen: list[_WaveSingle] = []
            chosen_signature = (
                signature(first) if isinstance(first, _WaveSingle) else None
            )
            if isinstance(first, _WaveSingle) and chosen_signature is not None:
                chosen.append(first)
                input_size = sizes[first.left] + sizes[first.right]
                output_size = sizes[first.out]
                layout = layouts[first.step]
                rows = layout[2][1]
                columns = layout[2][2]
                reduction = prod(layout[5][2])
                local_size = max(
                    rows * reduction,
                    reduction * columns,
                    rows * columns,
                )
                candidates = []
                for position, candidate in enumerate(pending[1:], 1):
                    if not isinstance(candidate, _WaveSingle):
                        continue
                    if signature(candidate) == chosen_signature and ready(candidate):
                        cost = (
                            sizes[candidate.left]
                            + sizes[candidate.right]
                            + sizes[candidate.out]
                        )
                        candidates.append((cost, position, candidate))
                candidates.sort(key=lambda item: (item[0], item[1]))
                for cost, _, selected in candidates:
                    if (len(chosen) + 1) * local_size > _WAVEFRONT_MAX_BATCH_ELEMENTS:
                        break
                    trial_input = (
                        input_size + sizes[selected.left] + sizes[selected.right]
                    )
                    trial_output = output_size + sizes[selected.out]
                    if (
                        base_elements + live_total + trial_input + trial_output
                        > peak_budget
                    ):
                        continue
                    chosen.append(selected)
                    input_size = trial_input
                    output_size = trial_output
                if len(chosen) < _WAVEFRONT_BATCH_MIN:
                    chosen.clear()
            if chosen:
                chosen.sort(key=lambda operation: operation.step)
                first_single = chosen[0]
                layout = layouts[first_single.step]
                lp, rp, (_, rows, columns), shape, order, groups = layout
                wave_operation: _WaveOp = _WaveBatch(
                    tuple(step.step for step in chosen),
                    tuple(step.left for step in chosen),
                    tuple(step.right for step in chosen),
                    tuple(step.out for step in chosen),
                    tuple(lp),
                    tuple(rp),
                    rows,
                    columns,
                    prod(groups[2]),
                    tuple(shape),
                    tuple(order),
                )
                consumed = tuple(
                    node
                    for step in chosen
                    for node in (step.left, step.right)
                    if node >= offset
                )
                produced = tuple(step.out for step in chosen)
                batch_count += 1
                batched_ops += len(chosen)
                finished = {step.step for step in chosen}
                pending = [
                    step
                    for step in pending
                    if not (isinstance(step, _WaveSingle) and step.step in finished)
                ]
            else:
                wave_operation = first
                consumed = tuple(
                    node for node in operation_inputs(first) if node >= offset
                )
                produced = (first.out,)
                pending = pending[1:]

            if isinstance(wave_operation, _WaveBatch):
                input_size = sum(
                    sizes[node] for step in chosen for node in (step.left, step.right)
                )
                output_size = sum(sizes[step.out] for step in chosen)
                trial_peak = base_elements + live_total + input_size + output_size
            else:
                output_size = sum(sizes[node] for node in produced)
                trial_peak = base_elements + live_total + output_size
            if trial_peak > peak_budget:
                return None
            peak = max(peak, trial_peak)
            for node in consumed:
                pending_live.remove(node)
                live_total -= sizes[node]
            for node in produced:
                pending_live.add(node)
                live_total += sizes[node]
            stages.append((wave_operation,))

        result = tuple(stages)
        if stage_peak(result) > peak_budget:
            return None
        return result, batch_count, batched_ops, peak

    active_fusions = fused_operations
    stages, batch_count, batched_ops, wave_peak = assemble_fusions(active_fusions)
    if active_fusions:
        _, _, _, pure_peak = assemble_fusions({})
        if wave_peak > pure_peak:
            (
                active_fusions,
                stages,
                batch_count,
                batched_ops,
                wave_peak,
            ) = select_fusions(pure_peak)
    fused_pairs = fusion_pair_count(active_fusions)
    fused_networks = sum(
        isinstance(operation, _WaveFusedNetwork)
        for operation in active_fusions.values()
    )

    peak_slack = max(_WAVEFRONT_MIN_PEAK_SLACK, original_peak // 2048)
    peak_limit = original_peak + peak_slack
    if (batch_count == 0 and fused_pairs == 0) or wave_peak > peak_limit:
        fallback_stages = original_order_stages()
        fallback_peak = stage_peak(fallback_stages)
        if fallback_peak > peak_limit:
            return None
        topological = topological_batch_stages(peak_limit)
        if topological is not None and schedule_rank(topological[0]) < schedule_rank(
            fallback_stages
        ):
            stages, batch_count, batched_ops, wave_peak = topological
            fused_pairs = fusion_pair_count(fused_operations)
            fused_networks = sum(
                isinstance(operation, _WaveFusedNetwork)
                for operation in fused_operations.values()
            )
        elif fused_operations:
            stages = fallback_stages
            wave_peak = fallback_peak
            batch_count = 0
            batched_ops = 0
            fused_pairs = fusion_pair_count(fused_operations)
            fused_networks = sum(
                isinstance(operation, _WaveFusedNetwork)
                for operation in fused_operations.values()
            )
        else:
            return None
    return _WavefrontPlan(
        stages,
        original_peak,
        wave_peak,
        batch_count,
        batched_ops,
        fused_pairs,
        fused_networks,
    )
