"""Cross-node-first scheduling and fused codec planning for hierarchical exchange."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from . import hierarchical as transport

if TYPE_CHECKING:
    from flagquantum.simulation.statevector.triton.sharding import Batch

    from ...forward_sweep import _ShardedForwardSweep


def _fused_codec_plan(
    self: transport.HierarchicalExchange,
    state: torch.Tensor,
    packed_send: torch.Tensor,
    packed_receive: torch.Tensor,
    send_half: torch.Tensor,
    receive_half: torch.Tensor,
    quant_buffers: tuple[torch.Tensor, ...],
    half_elements: int,
    node_value: int,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        int,
    ]
    | None
):
    if not (
        self.dynamic_int8
        and self.cross_first
        and not self.direct
        and self.intra_dtype in (torch.float16, torch.int8)
        and self.int8_block_size == 256
    ):
        return None
    local_bits = state.numel().bit_length() - 1
    cross_qubit = self.q_by_bit[3]
    if (
        state.ndim != 2
        or state.shape[0] != 1
        or state.dtype != torch.complex64
        or not state.is_contiguous()
        or state.numel().bit_count() != 1
        or local_bits <= 0
        or not 0 <= cross_qubit < local_bits
        or len(self.half_labels) != local_bits - 1
        or len(self.half_labels) > 30
        or set(self.half_labels) != set(range(local_bits)) - {cross_qubit}
        or half_elements % (8 * 256)
        or (self.first_half is not None and self.first_half != node_value)
    ):
        return None
    expected_cross_shape = (state.shape[0], half_elements, 2)
    num_blocks = half_elements // 256
    if (
        packed_send.shape != state.shape
        or packed_receive.shape != state.shape
        or packed_send.dtype != state.dtype
        or packed_receive.dtype != state.dtype
        or send_half.shape != expected_cross_shape
        or receive_half.shape != expected_cross_shape
        or send_half.dtype != torch.int8
        or receive_half.dtype != torch.int8
        or len(quant_buffers) != 6
    ):
        return None
    cross_scale_send = quant_buffers[0]
    cross_scale_receive = quant_buffers[1]
    scale_shape = (num_blocks, 1)
    if any(
        tensor is None
        or tensor.device != state.device
        or not tensor.is_contiguous()
        or tensor.data_ptr() % 16
        for tensor in (
            state,
            packed_send,
            packed_receive,
            send_half,
            receive_half,
            cross_scale_send,
            cross_scale_receive,
            *quant_buffers,
        )
    ):
        return None
    if any(
        tensor.shape != scale_shape or tensor.dtype != torch.float32
        for tensor in quant_buffers[:5]
    ) or (
        quant_buffers[5].shape != (half_elements, 2)
        or quant_buffers[5].dtype != torch.float32
    ):
        return None
    shard_bytes = state.numel() * state.element_size()
    if (
        shard_bytes != self.shard_bytes
        or shard_bytes % 4
        or state.shape != packed_send.shape
        or state.shape != packed_receive.shape
    ):
        return None
    q_bytes = 2 * half_elements
    scale_bytes = 4 * num_blocks
    combined_bytes = q_bytes + scale_bytes
    combined_offset = 3 * (shard_bytes // 4)
    send_bytes = packed_send.view(torch.int8).view(-1)
    receive_bytes = packed_receive.view(torch.int8).view(-1)
    combined_end = combined_offset + combined_bytes
    if (
        combined_offset % 16
        or q_bytes % 4
        or combined_end > send_bytes.numel()
        or combined_end > receive_bytes.numel()
    ):
        return None
    combined_send = send_bytes[combined_offset:combined_end]
    combined_receive = receive_bytes[combined_offset:combined_end]
    if self.intra_dtype == torch.int8:
        send_mid = send_bytes.numel() // 2
        receive_mid = receive_bytes.numel() // 2
        if (
            send_bytes.numel() % 2
            or receive_bytes.numel() % 2
            or send_mid < q_bytes
            or receive_mid < q_bytes
            or send_mid + q_bytes > send_bytes.numel()
            or receive_mid + q_bytes > receive_bytes.numel()
        ):
            return None
        own_send = send_bytes[:q_bytes]
        incoming_send = send_bytes[send_mid : send_mid + q_bytes]
        own_receive = receive_bytes[:q_bytes]
        incoming_receive = receive_bytes[receive_mid : receive_mid + q_bytes]
    else:
        send_storage = packed_send.view(torch.float16).view(-1)
        receive_storage = packed_receive.view(torch.float16).view(-1)
        required = 2 * half_elements
        send_mid = send_storage.numel() // 2
        receive_mid = receive_storage.numel() // 2
        if (
            send_storage.numel() % 2
            or receive_storage.numel() % 2
            or send_mid < required
            or receive_mid < required
            or send_mid + required > send_storage.numel()
            or receive_mid + required > receive_storage.numel()
        ):
            return None
        own_send = send_storage[:required]
        incoming_send = send_storage[send_mid : send_mid + required]
        own_receive = receive_storage[:required]
        incoming_receive = receive_storage[receive_mid : receive_mid + required]
    if any(
        tensor.data_ptr() % 16
        for tensor in (
            own_send,
            incoming_send,
            own_receive,
            incoming_receive,
            combined_send,
            combined_receive,
        )
    ):
        return None
    if transport._overlaps(combined_send, own_send) or transport._overlaps(
        combined_send, incoming_send
    ):
        return None
    if transport._overlaps(combined_receive, own_receive) or transport._overlaps(
        combined_receive, incoming_receive
    ):
        return None
    cross_flat_bit = local_bits - 1 - cross_qubit
    return (
        own_send,
        incoming_send,
        own_receive,
        incoming_receive,
        combined_send,
        combined_receive,
        local_bits,
        cross_flat_bit,
    )


def submit_cross_first(
    self: transport.HierarchicalExchange,
    sweep: _ShardedForwardSweep,
    *,
    node_group: Any,
    batch: Batch | None,
    stream: int,
) -> None:
    state = sweep.shard_state.amplitudes
    packed_send = sweep.hierarchical_send_buffer
    packed_receive = sweep.hierarchical_receive_buffer
    send_half = sweep.layout_send_buffer
    receive_half = sweep.layout_receive_buffer
    if (
        packed_send is None
        or packed_receive is None
        or send_half is None
        or receive_half is None
    ):
        raise RuntimeError("cross-first exchange requires persistent buffers")
    half_shape = (1, *([2] * (len(self.view_shape) - 2)))
    half_elements = state.shape[1] // 2
    if (
        receive_half.dtype != self.cross_dtype
        or send_half.dtype != self.cross_dtype
        or packed_send.numel() != 2 * half_elements
        or packed_receive.numel() != 2 * half_elements
    ):
        raise RuntimeError("cross-first exchange buffer size mismatch")
    rank = sweep.rank
    node_value = (rank >> 3) & 1
    send_value = 1 - node_value
    state_view = state.view(self.view_shape)

    if self.dynamic_int8:
        quant_buffers = getattr(sweep, "hierarchical_quant_buffers", None)
        if quant_buffers is None or len(quant_buffers) != 6:
            raise RuntimeError(
                "dynamic int8 exchange requires persistent quant buffers"
            )
        (
            cross_scale_send,
            cross_scale_receive,
            own_scale_send,
            own_scale_receive,
            incoming_scale_receive,
            work,
        ) = quant_buffers
        fused_plan = _fused_codec_plan(
            self,
            state,
            packed_send,
            packed_receive,
            send_half,
            receive_half,
            quant_buffers,
            half_elements,
            node_value,
        )
        if fused_plan is not None and transport._fused_codec_available(state.device):
            (
                own_send_storage,
                incoming_send_storage,
                own_receive_storage,
                incoming_receive_storage,
                fused_combined_send,
                fused_combined_receive,
                local_bits,
                cross_flat_bit,
            ) = fused_plan
            q_bytes = 2 * half_elements
            fused_q_send = fused_combined_send[:q_bytes]
            fused_q_receive = fused_combined_receive[:q_bytes]
            fused_scale_send = fused_combined_send[q_bytes:].view(torch.float32)
            fused_scale_receive = fused_combined_receive[q_bytes:].view(torch.float32)
            fused_fp16_ready = (
                self.intra_dtype == torch.float16
                and transport._fused_codec_fused_encode(
                    state,
                    fused_q_send,
                    fused_scale_send,
                    own_send_storage,
                    labels=self.half_labels,
                    local_bits=local_bits,
                    cross_flat_bit=cross_flat_bit,
                    cross_value=send_value,
                )
            )
            cross_encoded = fused_fp16_ready or transport._fused_codec_int8_encode(
                state,
                fused_q_send,
                fused_scale_send,
                labels=self.half_labels,
                local_bits=local_bits,
                cross_flat_bit=cross_flat_bit,
                cross_value=send_value,
            )
            if cross_encoded:
                works = transport._post_cross_node(
                    fused_combined_send,
                    fused_combined_receive,
                    rank=rank,
                    tag=self.tag,
                )
                if self.intra_dtype == torch.int8:
                    if not transport._fused_codec_int8_encode(
                        state,
                        own_send_storage,
                        own_scale_send.view(-1),
                        labels=self.half_labels,
                        local_bits=local_bits,
                        cross_flat_bit=cross_flat_bit,
                        cross_value=node_value,
                    ):
                        raise RuntimeError(
                            "fused shard int8 encode failed after exchange start"
                        )
                    dist.all_to_all_single(
                        own_receive_storage.view(8, -1),
                        own_send_storage.view(8, -1),
                        group=node_group,
                    )
                    dist.all_to_all_single(
                        own_scale_receive.view(8, -1),
                        own_scale_send.view(8, -1),
                        group=node_group,
                    )
                    if not transport._fused_codec_int8_decode(
                        own_receive_storage,
                        own_scale_receive.view(-1),
                        state,
                        labels=self.half_labels,
                        local_bits=local_bits,
                        cross_flat_bit=cross_flat_bit,
                        cross_value=node_value,
                    ):
                        raise RuntimeError(
                            "fused shard int8 decode failed after exchange start"
                        )
                else:
                    if not fused_fp16_ready and not transport._fused_codec_fp16_encode(
                        state,
                        own_send_storage,
                        labels=self.half_labels,
                        local_bits=local_bits,
                        cross_flat_bit=cross_flat_bit,
                        cross_value=node_value,
                    ):
                        raise RuntimeError(
                            "fused shard FP16 encode failed after exchange start"
                        )
                    dist.all_to_all_single(
                        own_receive_storage.view(8, -1),
                        own_send_storage.view(8, -1),
                        group=node_group,
                    )
                    if not transport._fused_codec_fp16_decode(
                        own_receive_storage,
                        state,
                        labels=self.half_labels,
                        local_bits=local_bits,
                        cross_flat_bit=cross_flat_bit,
                        cross_value=node_value,
                    ):
                        raise RuntimeError(
                            "fused shard FP16 decode failed after exchange start"
                        )
                pipeline = batch is not None and self.first_half is not None
                if pipeline:
                    assert self.first_half is not None
                    assert batch is not None
                    self._submit_half(
                        sweep,
                        batch,
                        self.first_half,
                        stream,
                    )
                for item in works:
                    item.wait()
                if self.intra_dtype == torch.int8:
                    dist.all_to_all_single(
                        incoming_receive_storage.view(8, -1),
                        fused_q_receive.view(8, -1),
                        group=node_group,
                    )
                    dist.all_to_all_single(
                        incoming_scale_receive.view(8, -1),
                        fused_scale_receive.view(8, -1),
                        group=node_group,
                    )
                    if not transport._fused_codec_int8_decode(
                        incoming_receive_storage,
                        incoming_scale_receive.view(-1),
                        state,
                        labels=self.half_labels,
                        local_bits=local_bits,
                        cross_flat_bit=cross_flat_bit,
                        cross_value=send_value,
                    ):
                        raise RuntimeError(
                            "fused shard incoming int8 decode failed after exchange start"
                        )
                else:
                    if not transport._fused_codec_int8_to_fp16(
                        fused_q_receive,
                        fused_scale_receive,
                        incoming_send_storage,
                    ):
                        raise RuntimeError(
                            "fused shard int8-to-FP16 failed after exchange start"
                        )
                    dist.all_to_all_single(
                        incoming_receive_storage.view(8, -1),
                        incoming_send_storage.view(8, -1),
                        group=node_group,
                    )
                    if not transport._fused_codec_fp16_decode(
                        incoming_receive_storage,
                        state,
                        labels=self.half_labels,
                        local_bits=local_bits,
                        cross_flat_bit=cross_flat_bit,
                        cross_value=send_value,
                    ):
                        raise RuntimeError(
                            "fused shard incoming FP16 decode failed after exchange start"
                        )
                if pipeline:
                    assert self.first_half is not None
                    assert batch is not None
                    self._submit_half(
                        sweep,
                        batch,
                        1 - self.first_half,
                        stream,
                    )
                    workspace = getattr(sweep, "exchange_workspace", None)
                    if workspace is not None:
                        workspace.pipeline_prefetch_count += 1
                        workspace.pipelined_gate_count += 1
                self._finish_non_direct(sweep)
                return
        packed_source = state_view.permute(self.send_permute)
        remote_source = packed_source.select(self.cross_axis, send_value)
        transport._encode_dynamic_int8(
            remote_source,
            send_half.view(-1),
            cross_scale_send.view(-1),
            work,
            self.int8_block_size,
        )
        works = transport._post_cross_node(
            send_half.view(-1),
            receive_half.view(-1),
            rank=rank,
            tag=self.tag,
            send_scale=cross_scale_send.view(-1),
            receive_scale=cross_scale_receive.view(-1),
        )

        own_source = packed_source.select(self.cross_axis, node_value)
        if self.intra_dtype == torch.int8:
            (
                own_q_send,
                incoming_q_send,
                own_q_receive,
                incoming_q_receive,
            ) = transport._dynamic_q_views(packed_send, packed_receive, half_elements)
            transport._encode_dynamic_int8(
                own_source,
                own_q_send,
                own_scale_send.view(-1),
                work,
                self.int8_block_size,
            )
            dist.all_to_all_single(
                own_q_receive.view(8, -1),
                own_q_send.view(8, -1),
                group=node_group,
            )
            dist.all_to_all_single(
                own_scale_receive.view(8, -1),
                own_scale_send.view(8, -1),
                group=node_group,
            )
            transport._decode_dynamic_int8(
                own_q_receive,
                own_scale_receive.view(-1),
                work,
                state_view.select(1 + self.q_by_bit[3], node_value),
                half_shape=half_shape,
                half_permute=self.half_permute,
                block_size=self.int8_block_size,
            )
        elif self.intra_dtype == torch.complex64:
            flat_send = packed_send.view(-1)
            flat_receive = packed_receive.view(-1)
            own_send = flat_send[:half_elements]
            own_receive = flat_receive[:half_elements]
            incoming_send = flat_send[half_elements:]
            incoming_receive = flat_receive[half_elements:]
            own_send.view(half_shape).copy_(own_source)
            dist.all_to_all_single(
                torch.view_as_real(own_receive).view(8, -1),
                torch.view_as_real(own_send).view(8, -1),
                group=node_group,
            )
            own_packed = own_receive.view(half_shape)
            if self.half_permute:
                own_packed = own_packed.permute(self.half_permute)
            state_view.select(1 + self.q_by_bit[3], node_value).copy_(own_packed)
        else:
            required = half_elements * 2
            send_storage = packed_send.view(self.intra_dtype).view(-1)
            receive_storage = packed_receive.view(self.intra_dtype).view(-1)
            send_mid = send_storage.numel() // 2
            receive_mid = receive_storage.numel() // 2
            if (
                send_mid < required
                or receive_mid < required
                or send_storage.numel() % 2
                or receive_storage.numel() % 2
            ):
                raise RuntimeError(
                    "full-shard buffers are too small for intra transport"
                )
            own_send_storage = send_storage[:required]
            own_receive_storage = receive_storage[:required]
            incoming_send_storage = send_storage[send_mid : send_mid + required]
            incoming_receive_storage = receive_storage[
                receive_mid : receive_mid + required
            ]
            pair_shape = (*half_shape, 2)
            pair_permute = (
                (*self.half_permute, len(half_shape))
                if self.half_permute
                else tuple(range(len(half_shape) + 1))
            )
            own_send_pairs = own_send_storage.view(pair_shape)
            transport._encode_cross(
                own_source,
                own_send_pairs,
                transport._INTRA_REDUCED_SCALE,
            )
            dist.all_to_all_single(
                own_receive_storage.view(8, -1),
                own_send_storage.view(8, -1),
                group=node_group,
            )
            own_receive_pairs = own_receive_storage.view(pair_shape)
            if self.half_permute:
                own_receive_pairs = own_receive_pairs.permute(pair_permute)
            transport._decode_cross(
                own_receive_pairs,
                state_view.select(1 + self.q_by_bit[3], node_value),
                transport._INTRA_REDUCED_SCALE,
            )

        pipeline = batch is not None and self.first_half is not None
        if pipeline:
            if self.first_half != node_value:
                raise RuntimeError("hierarchical pipeline half does not match node bit")
            assert batch is not None
            self._submit_half(
                sweep,
                batch,
                self.first_half,
                stream,
            )

        for item in works:
            item.wait()

        if self.intra_dtype == torch.int8:
            dist.all_to_all_single(
                incoming_q_receive.view(8, -1),
                receive_half.view(-1).view(8, -1),
                group=node_group,
            )
            dist.all_to_all_single(
                incoming_scale_receive.view(8, -1),
                cross_scale_receive.view(8, -1),
                group=node_group,
            )
            transport._decode_dynamic_int8(
                incoming_q_receive,
                incoming_scale_receive.view(-1),
                work,
                state_view.select(1 + self.q_by_bit[3], send_value),
                half_shape=half_shape,
                half_permute=self.half_permute,
                block_size=self.int8_block_size,
            )
        elif self.intra_dtype == torch.complex64:
            incoming_target = incoming_send.view(half_shape)
            if self.half_permute:
                incoming_target = incoming_target.permute(self.half_permute)
            transport._decode_dynamic_int8(
                receive_half,
                cross_scale_receive.view(-1),
                work,
                incoming_target,
                half_shape=half_shape,
                half_permute=self.half_permute,
                block_size=self.int8_block_size,
            )
            dist.all_to_all_single(
                torch.view_as_real(incoming_receive).view(8, -1),
                torch.view_as_real(incoming_send).view(8, -1),
                group=node_group,
            )
            incoming_packed = incoming_receive.view(half_shape)
            if self.half_permute:
                incoming_packed = incoming_packed.permute(self.half_permute)
            state_view.select(1 + self.q_by_bit[3], send_value).copy_(incoming_packed)
        else:
            incoming_state = state_view.select(1 + self.q_by_bit[3], send_value)
            transport._decode_dynamic_int8(
                receive_half,
                cross_scale_receive.view(-1),
                work,
                incoming_state,
                half_shape=half_shape,
                half_permute=self.half_permute,
                block_size=self.int8_block_size,
            )
            incoming_send_target = incoming_send_storage.view(pair_shape)
            if self.half_permute:
                incoming_send_target = incoming_send_target.permute(pair_permute)
            transport._encode_cross(
                incoming_state,
                incoming_send_target,
                transport._INTRA_REDUCED_SCALE,
            )
            dist.all_to_all_single(
                incoming_receive_storage.view(8, -1),
                incoming_send_storage.view(8, -1),
                group=node_group,
            )
            incoming_receive_pairs = incoming_receive_storage.view(pair_shape)
            if self.half_permute:
                incoming_receive_pairs = incoming_receive_pairs.permute(pair_permute)
            transport._decode_cross(
                incoming_receive_pairs,
                incoming_state,
                transport._INTRA_REDUCED_SCALE,
            )
        if pipeline:
            assert self.first_half is not None
            assert batch is not None
            self._submit_half(
                sweep,
                batch,
                1 - self.first_half,
                stream,
            )
            workspace = getattr(sweep, "exchange_workspace", None)
            if workspace is not None:
                workspace.pipeline_prefetch_count += 1
                workspace.pipelined_gate_count += 1
        self._finish_non_direct(sweep)
        return

    # Launch the remote half first, then spend the network wait on the
    # first intra-node swap and its ready local gate batch.
    remote_source = state_view.select(1 + self.q_by_bit[3], send_value)
    if self.cross_dtype == self.state_dtype and self.cross_dtype.is_complex:
        send_half.view(half_shape).copy_(remote_source)
    else:
        transport._encode_cross(remote_source, send_half, self.cross_scale)
    works = transport._post_cross_node(
        send_half,
        receive_half,
        rank=rank,
        tag=self.tag,
    )

    flat_send = packed_send.view(-1)
    flat_receive = packed_receive.view(-1)
    own_send = flat_send[:half_elements]
    own_receive = flat_receive[:half_elements]
    incoming_send = flat_send[half_elements:]
    incoming_receive = flat_receive[half_elements:]
    own_send.view(half_shape).copy_(
        state_view.permute(self.send_permute).select(
            self.cross_axis,
            node_value,
        )
    )
    dist.all_to_all_single(
        torch.view_as_real(own_receive).view(8, -1),
        torch.view_as_real(own_send).view(8, -1),
        group=node_group,
    )
    own_packed = own_receive.view(half_shape)
    if self.half_permute:
        own_packed = own_packed.permute(self.half_permute)
    state_view.select(
        1 + self.q_by_bit[3],
        node_value,
    ).copy_(own_packed)

    pipeline = batch is not None and self.first_half is not None
    if pipeline:
        if self.first_half != node_value:
            raise RuntimeError("hierarchical pipeline half does not match node bit")
        assert batch is not None
        self._submit_half(sweep, batch, self.first_half, stream)

    for work in works:
        work.wait()

    incoming_target = incoming_send.view(half_shape)
    if self.half_permute:
        incoming_target = incoming_target.permute(self.half_permute)
    if self.cross_dtype == self.state_dtype and self.cross_dtype.is_complex:
        incoming_target.copy_(receive_half.view(half_shape))
    else:
        transport._decode_cross(receive_half, incoming_target, self.cross_scale)
    dist.all_to_all_single(
        torch.view_as_real(incoming_receive).view(8, -1),
        torch.view_as_real(incoming_send).view(8, -1),
        group=node_group,
    )
    incoming_packed = incoming_receive.view(half_shape)
    if self.half_permute:
        incoming_packed = incoming_packed.permute(self.half_permute)
    state_view.select(
        1 + self.q_by_bit[3],
        send_value,
    ).copy_(incoming_packed)
    if pipeline:
        assert self.first_half is not None
        assert batch is not None
        self._submit_half(
            sweep,
            batch,
            1 - self.first_half,
            stream,
        )
        workspace = getattr(sweep, "exchange_workspace", None)
        if workspace is not None:
            workspace.pipeline_prefetch_count += 1
            workspace.pipelined_gate_count += 1
    self._finish_non_direct(sweep)
