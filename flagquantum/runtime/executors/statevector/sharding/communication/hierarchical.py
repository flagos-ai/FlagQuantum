"""Rank exchange for two eight-GPU nodes."""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from ...environment import get_bool
from ...forward import _ket_checkpoint_mode
from ...layout import StatevectorLayoutSwap

if TYPE_CHECKING:
    from flagquantum.simulation.statevector.triton.sharding import Batch

    from ...forward_sweep import _ShardedForwardSweep


_NODE_GROUP_LOCK = threading.Lock()
_NODE_GROUP_STATE: tuple[object, tuple[Any, Any]] | None = None
_CROSS_DTYPES = {
    "complex64": torch.complex64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int8": torch.int8,
}
_INTRA_DTYPES = {
    "int8": torch.int8,
    "complex64": torch.complex64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_REDUCED_CROSS_DTYPES = {torch.float16, torch.bfloat16, torch.int8}
_INTRA_REDUCED_SCALE = 1024.0


def configured_cross_dtype() -> torch.dtype:
    """Return the optional cross-node transport dtype."""
    name = (
        os.getenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE", "complex64")
        .strip()
        .lower()
    )
    dtype = _CROSS_DTYPES.get(name)
    if dtype is None:
        raise ValueError(
            "FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE must be "
            "complex64, float16, bfloat16, or int8"
        )
    return dtype


def configured_cross_scale(dtype: torch.dtype | None = None) -> float:
    """Return the positive encode scale used for reduced precision transport."""
    if dtype is None:
        dtype = configured_cross_dtype()
    default = "1.0" if dtype == torch.complex64 else "1024.0"
    raw = os.getenv("FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE", default).strip()
    try:
        scale = float(raw)
    except ValueError as error:
        raise ValueError(
            "FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE must be a finite "
            "positive number"
        ) from error
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            "FQ_STATEVECTOR_HIERARCHICAL_CROSS_SCALE must be a finite "
            "positive number"
        )
    return scale


def configured_dynamic_int8() -> bool:
    """Return whether full half-shard dynamic int8 transport is enabled."""
    return get_bool("FQ_STATEVECTOR_HIERARCHICAL_DYNAMIC_INT8", False)


def configured_dynamic_int8_block_size() -> int:
    """Return the positive dynamic int8 quantization block size."""
    raw = os.getenv(
        "FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", "4096"
    ).strip()
    try:
        block_size = int(raw)
    except ValueError as error:
        raise ValueError(
            "FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE must be a "
            "positive integer"
        ) from error
    if block_size <= 0:
        raise ValueError(
            "FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE must be a "
            "positive integer"
        )
    return block_size


def configured_intra_dtype() -> torch.dtype:
    """Return the node-local dtype used with dynamic int8 cross transport."""
    name = (
        os.getenv("FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE", "int8")
        .strip()
        .lower()
    )
    dtype = _INTRA_DTYPES.get(name)
    if dtype is None:
        raise ValueError(
            "FQ_STATEVECTOR_HIERARCHICAL_INTRA_DTYPE must be "
            "int8, complex64, float16, or bfloat16"
        )
    return dtype


def _boundary_is_hierarchical(
    sweep: _ShardedForwardSweep,
    boundary: Any,
) -> bool:
    swaps = tuple(boundary)
    if len(swaps) != 4:
        return False
    n_qubits = sweep.ir.n_wires
    local_bits = n_qubits - sweep.plan.rank_address_bits
    if len({swap.local_physical_qubit for swap in swaps}) != 4:
        return False
    if any(
        not 0 <= swap.local_physical_qubit < local_bits
        or not local_bits <= swap.sharded_physical_qubit < n_qubits
        for swap in swaps
    ):
        return False
    return {
        n_qubits - 1 - swap.sharded_physical_qubit for swap in swaps
    } == {0, 1, 2, 3}


def _all_boundaries_hierarchical(sweep: _ShardedForwardSweep) -> bool:
    boundaries = tuple(getattr(sweep, "swaps_before", {}).values())
    return bool(boundaries) and all(
        _boundary_is_hierarchical(sweep, boundary) for boundary in boundaries
    )


def _dynamic_geometry_valid(state: torch.Tensor, block_size: int) -> bool:
    if (
        state.ndim != 2
        or state.shape[0] != 1
        or state.shape[1] % 2
        or block_size <= 0
    ):
        return False
    return (state.shape[1] // 2) % (8 * block_size) == 0


def _dynamic_int8_selected(sweep: _ShardedForwardSweep) -> bool:
    direct = get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False)
    return bool(
        configured_dynamic_int8()
        and (
            direct
            or get_bool("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", True)
        )
        and _all_boundaries_hierarchical(sweep)
    )


def hierarchical_dynamic_int8(sweep: _ShardedForwardSweep) -> bool:
    """Return whether every boundary can use the full half-shard int8 path."""
    if not _dynamic_int8_selected(sweep):
        return False
    state = sweep.shard_state.amplitudes
    return _dynamic_geometry_valid(
        state, configured_dynamic_int8_block_size()
    )


def hierarchical_cross_dtype(sweep: _ShardedForwardSweep) -> torch.dtype:
    """Use reduced precision only when every boundary uses this exchange."""
    if hierarchical_dynamic_int8(sweep):
        return torch.int8
    configured = configured_cross_dtype()
    if configured == torch.complex64:
        return configured
    if not _all_boundaries_hierarchical(sweep):
        return torch.complex64
    return configured


def hierarchical_cross_scale(sweep: _ShardedForwardSweep) -> float:
    dtype = hierarchical_cross_dtype(sweep)
    return configured_cross_scale(dtype)


def allocate_hierarchical_transport(
    state: torch.Tensor,
    cross_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate independent half-shard cross and full-shard intra buffers."""
    if cross_dtype == torch.complex64:
        half_shape = (state.shape[0], state.shape[1] // 2)
    else:
        half_shape = (state.shape[0], state.shape[1] // 2, 2)
    layout_send = torch.empty(
        half_shape, dtype=cross_dtype, device=state.device
    )
    layout_receive = torch.empty_like(layout_send)
    hierarchical_send = torch.empty_like(state)
    hierarchical_receive = torch.empty_like(state)
    return (
        layout_send,
        layout_receive,
        hierarchical_send,
        hierarchical_receive,
    )


def allocate_hierarchical_quant_buffers(
    state: torch.Tensor,
    block_size: int,
    *,
    full: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Allocate scale and float32 work buffers for dynamic int8 transport."""
    if (
        state.ndim != 2
        or state.shape[0] != 1
        or not _dynamic_geometry_valid(state, block_size)
    ):
        raise ValueError("invalid dynamic int8 transport geometry")
    elements = state.shape[1] if full else state.shape[1] // 2
    num_blocks = elements // block_size

    def scales() -> torch.Tensor:
        return torch.empty(
            (num_blocks, 1), dtype=torch.float32, device=state.device
        )

    return (
        scales(),
        scales(),
        scales(),
        scales(),
        scales(),
        torch.empty(
            (elements, 2), dtype=torch.float32, device=state.device
        ),
    )


def _dynamic_q_views(
    send_storage: torch.Tensor,
    receive_storage: torch.Tensor,
    half_elements: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Place the two int8 A2A halves in separate halves of the shard buffers."""
    q_bytes = 2 * half_elements
    send_bytes = send_storage.view(torch.int8).view(-1)
    receive_bytes = receive_storage.view(torch.int8).view(-1)
    send_mid = send_bytes.numel() // 2
    receive_mid = receive_bytes.numel() // 2
    if send_mid < q_bytes or receive_mid < q_bytes:
        raise ValueError("dynamic int8 shard buffers are too small")
    return (
        send_bytes[:q_bytes],
        send_bytes[send_mid : send_mid + q_bytes],
        receive_bytes[:q_bytes],
        receive_bytes[receive_mid : receive_mid + q_bytes],
    )


def _encode_dynamic_int8(
    source: torch.Tensor,
    out_q: torch.Tensor,
    out_scales: torch.Tensor,
    work: torch.Tensor,
    block_size: int,
) -> None:
    """Quantize one non-contiguous half shard into shared block scales."""
    if (
        source.dtype != torch.complex64
        or out_q.dtype != torch.int8
        or out_scales.dtype != torch.float32
        or work.dtype != torch.float32
        or source.numel() * 2 != out_q.numel()
        or work.numel() != source.numel() * 2
        or out_scales.numel() * block_size != source.numel()
        or out_q.numel() != out_scales.numel() * block_size * 2
    ):
        raise ValueError("dynamic int8 encode buffer mismatch")
    blocks = work.view(-1, block_size, 2)
    complex_work = torch.view_as_complex(work).view(source.shape)
    complex_work.copy_(source)
    scales = blocks.abs_().amax(dim=(1, 2))
    scales.div_(127.0).clamp_min_(1e-30)
    out_scales.copy_(scales.view_as(out_scales))
    # Reload from the non-contiguous source instead of retaining a float copy.
    complex_work.copy_(source)
    blocks.div_(scales[:, None, None])
    blocks.round_().clamp_(-127.0, 127.0)
    out_q.view(-1, block_size, 2).copy_(blocks)


def _decode_dynamic_int8(
    source_q: torch.Tensor,
    source_scales: torch.Tensor,
    work: torch.Tensor,
    destination: torch.Tensor,
    *,
    half_shape: tuple[int, ...],
    half_permute: tuple[int, ...],
    block_size: int,
) -> None:
    """Decode one received quantized half shard into a stateview slice."""
    if (
        source_q.dtype != torch.int8
        or source_scales.dtype != torch.float32
        or work.dtype != torch.float32
        or destination.dtype != torch.complex64
        or source_q.numel() != work.numel()
        or source_scales.numel() * block_size * 2 != source_q.numel()
        or destination.numel() * 2 != work.numel()
    ):
        raise ValueError("dynamic int8 decode buffer mismatch")
    blocks = work.view(-1, block_size, 2)
    blocks.copy_(source_q.view(-1, block_size, 2))
    blocks.mul_(source_scales.view(-1, 1, 1))
    decoded = torch.view_as_complex(work).view(half_shape)
    if half_permute:
        decoded = decoded.permute(half_permute)
    destination.copy_(decoded)


def _fused_codec_runtime() -> Any:
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        aot as shard_aot,
    )

    return shard_aot


def _fused_codec_available(device: torch.device) -> bool:
    try:
        runtime = _fused_codec_runtime()
    except ImportError:
        return False
    return bool(runtime.codec_available(device))


def _fused_codec_int8_encode(
    state: torch.Tensor,
    q: torch.Tensor,
    scales: torch.Tensor,
    *,
    labels: tuple[int, ...],
    local_bits: int,
    cross_flat_bit: int,
    cross_value: int,
) -> bool:
    return bool(
        _fused_codec_runtime().codec_int8_encode(
            state,
            q,
            scales,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=cross_value,
        )
    )


def _fused_codec_fused_encode(
    state: torch.Tensor,
    q: torch.Tensor,
    scales: torch.Tensor,
    fp16: torch.Tensor,
    *,
    labels: tuple[int, ...],
    local_bits: int,
    cross_flat_bit: int,
    cross_value: int,
) -> bool:
    return bool(
        _fused_codec_runtime().codec_fused_encode(
            state,
            q,
            scales,
            fp16,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=cross_value,
        )
    )


def _fused_codec_int8_decode(
    q: torch.Tensor,
    scales: torch.Tensor,
    state: torch.Tensor,
    *,
    labels: tuple[int, ...],
    local_bits: int,
    cross_flat_bit: int,
    cross_value: int,
) -> bool:
    return bool(
        _fused_codec_runtime().codec_int8_decode(
            q,
            scales,
            state,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=cross_value,
        )
    )


def _fused_codec_int8_to_fp16(
    q: torch.Tensor,
    scales: torch.Tensor,
    fp16: torch.Tensor,
) -> bool:
    return bool(
        _fused_codec_runtime().codec_int8_to_fp16(q, scales, fp16)
    )


def _fused_codec_fp16_encode(
    state: torch.Tensor,
    fp16: torch.Tensor,
    *,
    labels: tuple[int, ...],
    local_bits: int,
    cross_flat_bit: int,
    cross_value: int,
) -> bool:
    return bool(
        _fused_codec_runtime().codec_fp16_encode(
            state,
            fp16,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=cross_value,
        )
    )


def _fused_codec_fp16_decode(
    fp16: torch.Tensor,
    state: torch.Tensor,
    *,
    labels: tuple[int, ...],
    local_bits: int,
    cross_flat_bit: int,
    cross_value: int,
) -> bool:
    return bool(
        _fused_codec_runtime().codec_fp16_decode(
            fp16,
            state,
            labels=labels,
            local_bits=local_bits,
            cross_flat_bit=cross_flat_bit,
            cross_value=cross_value,
        )
    )


def _encode_cross(
    source: torch.Tensor,
    destination: torch.Tensor,
    scale: float,
) -> None:
    if source.numel() * 2 != destination.numel():
        raise ValueError("cross-node encode buffer size mismatch")
    values = torch.view_as_real(source)
    if destination.dtype == torch.complex64:
        flat = destination.view(-1)
        if scale == 1.0:
            flat.copy_(source.reshape(-1))
        else:
            flat.copy_(source.reshape(-1) * scale)
        return
    destination_view = (
        destination
        if destination.shape == values.shape
        else destination.view(values.shape)
    )
    if destination.dtype in (torch.float16, torch.bfloat16):
        torch.mul(values, scale, out=destination_view)
        return
    if destination.dtype == torch.int8:
        quantized = values * scale
        quantized.round_()
        quantized.clamp_(-127.0, 127.0)
        destination_view.copy_(quantized)
        return
    raise ValueError(
        "cross-node encode requires a complex64 or reduced-precision destination"
    )


def _decode_cross(
    source: torch.Tensor,
    destination: torch.Tensor,
    scale: float,
) -> None:
    if source.numel() != destination.numel() * 2:
        raise ValueError("cross-node decode buffer size mismatch")
    destination_values = torch.view_as_real(destination)
    if source.dtype in _REDUCED_CROSS_DTYPES:
        source_values = (
            source
            if source.shape == destination_values.shape
            else source.reshape(destination_values.shape)
        )
        if scale == 1.0:
            destination_values.copy_(source_values)
        else:
            torch.mul(source_values, 1.0 / scale, out=destination_values)
        return
    values = source.view(-1, 2).to(torch.float32)
    if scale != 1.0:
        values.mul_(1.0 / scale)
    destination.copy_(torch.view_as_complex(values).view(destination.shape))


def _reduced_full_buffer_views(
    send_storage: torch.Tensor,
    receive_storage: torch.Tensor,
    elements: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse full shard buffers for a reduced-precision direct exchange."""
    required = 2 * elements
    send = send_storage.view(dtype).view(-1)
    receive = receive_storage.view(dtype).view(-1)
    if send.numel() < required or receive.numel() < required:
        raise RuntimeError("full-shard buffers are too small for direct transport")
    return send[:required], receive[:required]


def prepare_node_groups() -> tuple[Any, Any]:
    """Create both node subgroups in one deterministic order, then cache them."""
    global _NODE_GROUP_STATE

    world = dist.group.WORLD
    if world is None:
        raise RuntimeError("hierarchical exchange requires an initialized world group")
    cached = _NODE_GROUP_STATE
    if cached is not None and cached[0] is world:
        groups = cached[1]
    else:
        with _NODE_GROUP_LOCK:
            cached = _NODE_GROUP_STATE
            if cached is not None and cached[0] is world:
                groups = cached[1]
            else:
                first = dist.new_group(list(range(8)))
                second = dist.new_group(list(range(8, 16)))
                groups = (first, second)
                _NODE_GROUP_STATE = (world, groups)
    return groups


def _node_group(rank: int) -> Any:
    """Return this rank's cached eight-GPU node subgroup."""
    return prepare_node_groups()[int(rank) // 8]


def _is_cuda_state(state: torch.Tensor) -> bool:
    return bool(state.is_cuda)


def _overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    left_start = left.data_ptr()
    right_start = right.data_ptr()
    return (
        left_start < right_start + right.numel() * right.element_size()
        and right_start < left_start + left.numel() * left.element_size()
    )


def _post_cross_node(
    send: torch.Tensor,
    receive: torch.Tensor,
    *,
    rank: int,
    tag: int,
    send_scale: torch.Tensor | None = None,
    receive_scale: torch.Tensor | None = None,
) -> list[Any]:
    if (send_scale is None) != (receive_scale is None):
        raise ValueError("cross-node scale buffers must be supplied together")
    operations = [
        dist.P2POp(dist.isend, send, rank ^ 8, tag=tag),
        dist.P2POp(dist.irecv, receive, rank ^ 8, tag=tag),
    ]
    if send_scale is not None and receive_scale is not None:
        scale_tag = tag + 10000
        operations.extend(
            (
                dist.P2POp(
                    dist.isend, send_scale, rank ^ 8, tag=scale_tag
                ),
                dist.P2POp(
                    dist.irecv, receive_scale, rank ^ 8, tag=scale_tag
                ),
            )
        )
    return list(dist.batch_isend_irecv(operations))


@dataclass(frozen=True)
class HierarchicalExchange:
    """Swap four rank/local bits in one or two collective stages."""

    swaps: tuple[StatevectorLayoutSwap, ...]
    inter: StatevectorLayoutSwap
    q_by_bit: tuple[int, int, int, int]
    view_shape: tuple[int, ...]
    send_permute: tuple[int, ...]
    receive_permute: tuple[int, ...]
    shard_bytes: int
    tag: int
    direct: bool = False
    cross_axis: int = 1
    half_permute: tuple[int, ...] = ()
    half_labels: tuple[int, ...] = ()
    first_half: int | None = None
    cross_first: bool = False
    cross_dtype: torch.dtype = torch.complex64
    cross_scale: float = 1.0
    dynamic_int8: bool = False
    int8_block_size: int = 0
    intra_dtype: torch.dtype = torch.int8

    @property
    def half_send_permute(self) -> tuple[int, ...]:
        inverse = [0] * len(self.half_permute)
        for new_axis, old_axis in enumerate(self.half_permute):
            inverse[old_axis] = new_axis
        return tuple(inverse)

    @property
    def consumed(self) -> int:
        return 0

    @property
    def parts(self) -> int:
        return 15 if self.direct else 8

    def _finish_non_direct(self, sweep: _ShardedForwardSweep) -> None:
        state = sweep.shard_state.amplitudes
        shard_bytes = self.shard_bytes
        if shard_bytes != state.numel() * state.element_size():
            raise RuntimeError(
                "hierarchical exchange shard size changed during execution"
            )
        quant_bytes = 0
        if self.dynamic_int8:
            half_elements = state.shape[1] // 2
            scale_bytes = 4 * (half_elements // self.int8_block_size)
            if self.intra_dtype == torch.int8:
                sent_per_intra = shard_bytes // 64 + scale_bytes // 8
            elif self.intra_dtype == torch.complex64:
                sent_per_intra = shard_bytes // 16
            elif self.intra_dtype in (torch.float16, torch.bfloat16):
                sent_per_intra = shard_bytes // 32
            else:
                raise RuntimeError("unsupported hierarchical intra dtype")
            intra_bytes = 7 * sent_per_intra
            inter_bytes = shard_bytes // 8 + scale_bytes
            quant_buffers = getattr(
                sweep, "hierarchical_quant_buffers", None
            )
            if quant_buffers is not None:
                quant_bytes = sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in quant_buffers
                )
        else:
            intra_bytes = 7 * shard_bytes // 8
            bytes_per_complex = self.cross_dtype.itemsize * (
                1 if self.cross_dtype == torch.complex64 else 2
            )
            inter_bytes = shard_bytes // 16 * bytes_per_complex
        sweep.communication_count += 8
        sweep.communication_bytes += intra_bytes + inter_bytes
        workspace = getattr(sweep, "exchange_workspace", None)
        record = getattr(workspace, "record_peer_exchange", None)
        if callable(record):
            node_base = (sweep.rank // 8) * 8
            if not self.dynamic_int8:
                sent_per_intra = shard_bytes // 8
            for peer in range(node_base, node_base + 8):
                if peer != sweep.rank:
                    record(peer, sent_per_intra)
            record(sweep.rank ^ 8, inter_bytes)
        sweep.peak_scratch = max(
            sweep.peak_scratch, 4 * shard_bytes + quant_bytes
        )
        mapping = sweep.persistent_mapping
        for swap in self.swaps:
            a = swap.local_logical_qubit
            b = swap.sharded_logical_qubit
            mapping[a], mapping[b] = mapping[b], mapping[a]

    def _submit_half(
        self,
        sweep: _ShardedForwardSweep,
        batch: Batch,
        half: int,
        stream: int,
    ) -> None:
        destination = None
        if getattr(batch, "out_of_place", False):
            scratch = getattr(sweep, "cx_segment_scratch", None)
            if scratch is None:
                raise RuntimeError(
                    "pipelined out-of-place CX requires scratch storage"
                )
            destination = scratch.chunk(2, dim=1)[half]
        batch.submit_half(
            sweep.shard_state.amplitudes.chunk(2, dim=1)[half],
            stream,
            destination,
        )

    def _fused_codec_plan(
        self,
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
            or set(self.half_labels)
            != set(range(local_bits)) - {cross_qubit}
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
            incoming_receive = receive_bytes[
                receive_mid : receive_mid + q_bytes
            ]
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
            incoming_receive = receive_storage[
                receive_mid : receive_mid + required
            ]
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
        if _overlaps(combined_send, own_send) or _overlaps(
            combined_send, incoming_send
        ):
            return None
        if _overlaps(combined_receive, own_receive) or _overlaps(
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

    def _submit_cross_first(
        self,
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
            quant_buffers = getattr(
                sweep, "hierarchical_quant_buffers", None
            )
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
            fused_plan = self._fused_codec_plan(
                state,
                packed_send,
                packed_receive,
                send_half,
                receive_half,
                quant_buffers,
                half_elements,
                node_value,
            )
            if (
                fused_plan is not None
                and _fused_codec_available(state.device)
            ):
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
                fused_scale_send = fused_combined_send[q_bytes:].view(
                    torch.float32
                )
                fused_scale_receive = fused_combined_receive[q_bytes:].view(
                    torch.float32
                )
                fused_fp16_ready = (
                    self.intra_dtype == torch.float16
                    and _fused_codec_fused_encode(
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
                cross_encoded = fused_fp16_ready or _fused_codec_int8_encode(
                    state,
                    fused_q_send,
                    fused_scale_send,
                    labels=self.half_labels,
                    local_bits=local_bits,
                    cross_flat_bit=cross_flat_bit,
                    cross_value=send_value,
                )
                if cross_encoded:
                    works = _post_cross_node(
                        fused_combined_send,
                        fused_combined_receive,
                        rank=rank,
                        tag=self.tag,
                    )
                    if self.intra_dtype == torch.int8:
                        if not _fused_codec_int8_encode(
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
                        if not _fused_codec_int8_decode(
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
                        if not fused_fp16_ready and not _fused_codec_fp16_encode(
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
                        if not _fused_codec_fp16_decode(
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
                        if not _fused_codec_int8_decode(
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
                        if not _fused_codec_int8_to_fp16(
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
                        if not _fused_codec_fp16_decode(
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
            remote_source = packed_source.select(
                self.cross_axis, send_value
            )
            _encode_dynamic_int8(
                remote_source,
                send_half.view(-1),
                cross_scale_send.view(-1),
                work,
                self.int8_block_size,
            )
            works = _post_cross_node(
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
                ) = _dynamic_q_views(
                    packed_send, packed_receive, half_elements
                )
                _encode_dynamic_int8(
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
                _decode_dynamic_int8(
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
                state_view.select(
                    1 + self.q_by_bit[3], node_value
                ).copy_(own_packed)
            else:
                required = half_elements * 2
                send_storage = packed_send.view(self.intra_dtype).view(-1)
                receive_storage = (
                    packed_receive.view(self.intra_dtype).view(-1)
                )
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
                incoming_send_storage = send_storage[
                    send_mid : send_mid + required
                ]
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
                _encode_cross(
                    own_source,
                    own_send_pairs,
                    _INTRA_REDUCED_SCALE,
                )
                dist.all_to_all_single(
                    own_receive_storage.view(8, -1),
                    own_send_storage.view(8, -1),
                    group=node_group,
                )
                own_receive_pairs = own_receive_storage.view(pair_shape)
                if self.half_permute:
                    own_receive_pairs = own_receive_pairs.permute(
                        pair_permute
                    )
                _decode_cross(
                    own_receive_pairs,
                    state_view.select(1 + self.q_by_bit[3], node_value),
                    _INTRA_REDUCED_SCALE,
                )

            pipeline = batch is not None and self.first_half is not None
            if pipeline:
                if self.first_half != node_value:
                    raise RuntimeError(
                        "hierarchical pipeline half does not match node bit"
                    )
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
                _decode_dynamic_int8(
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
                    incoming_target = incoming_target.permute(
                        self.half_permute
                    )
                _decode_dynamic_int8(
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
                    incoming_packed = incoming_packed.permute(
                        self.half_permute
                    )
                state_view.select(
                    1 + self.q_by_bit[3], send_value
                ).copy_(incoming_packed)
            else:
                incoming_state = state_view.select(
                    1 + self.q_by_bit[3], send_value
                )
                _decode_dynamic_int8(
                    receive_half,
                    cross_scale_receive.view(-1),
                    work,
                    incoming_state,
                    half_shape=half_shape,
                    half_permute=self.half_permute,
                    block_size=self.int8_block_size,
                )
                incoming_send_target = incoming_send_storage.view(
                    pair_shape
                )
                if self.half_permute:
                    incoming_send_target = incoming_send_target.permute(
                        pair_permute
                    )
                _encode_cross(
                    incoming_state,
                    incoming_send_target,
                    _INTRA_REDUCED_SCALE,
                )
                dist.all_to_all_single(
                    incoming_receive_storage.view(8, -1),
                    incoming_send_storage.view(8, -1),
                    group=node_group,
                )
                incoming_receive_pairs = (
                    incoming_receive_storage.view(pair_shape)
                )
                if self.half_permute:
                    incoming_receive_pairs = incoming_receive_pairs.permute(
                        pair_permute
                    )
                _decode_cross(
                    incoming_receive_pairs,
                    incoming_state,
                    _INTRA_REDUCED_SCALE,
                )
            if pipeline:
                assert self.first_half is not None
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
        if send_half.dtype == torch.complex64:
            send_half.view(half_shape).copy_(remote_source)
        else:
            _encode_cross(remote_source, send_half, self.cross_scale)
        works = _post_cross_node(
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
                raise RuntimeError(
                    "hierarchical pipeline half does not match node bit"
                )
            self._submit_half(sweep, batch, self.first_half, stream)

        for work in works:
            work.wait()

        incoming_target = incoming_send.view(half_shape)
        if self.half_permute:
            incoming_target = incoming_target.permute(self.half_permute)
        if receive_half.dtype == torch.complex64:
            incoming_target.copy_(receive_half.view(half_shape))
        else:
            _decode_cross(receive_half, incoming_target, self.cross_scale)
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

    def submit(
        self,
        sweep: _ShardedForwardSweep,
        *,
        batch: Batch | None = None,
        stream: int = 0,
    ) -> bool:
        state = sweep.shard_state.amplitudes
        packed_send = sweep.hierarchical_send_buffer
        packed_receive = sweep.hierarchical_receive_buffer
        if packed_send is None or packed_receive is None:
            raise RuntimeError("hierarchical exchange requires persistent shard buffers")
        if self.direct:
            send_view = state.view(self.view_shape).permute(self.send_permute)
            shard_bytes = state.numel() * state.element_size()
            if shard_bytes != self.shard_bytes:
                raise RuntimeError(
                    "hierarchical exchange shard size changed during execution"
                )
            if self.dynamic_int8:
                quant_buffers = getattr(
                    sweep, "hierarchical_quant_buffers", None
                )
                if quant_buffers is None or len(quant_buffers) != 6:
                    raise RuntimeError(
                        "dynamic int8 exchange requires persistent quant buffers"
                    )
                (
                    scale_send,
                    scale_receive,
                    _,
                    _,
                    _,
                    work,
                ) = quant_buffers
                q_bytes = 2 * state.shape[1]
                num_blocks = state.shape[1] // self.int8_block_size
                if num_blocks % 16:
                    raise RuntimeError(
                        "direct dynamic int8 scales must divide across ranks"
                    )
                send_bytes = packed_send.view(torch.int8).view(-1)
                receive_bytes = packed_receive.view(torch.int8).view(-1)
                if (
                    send_bytes.numel() < q_bytes
                    or receive_bytes.numel() < q_bytes
                ):
                    raise RuntimeError(
                        "full-shard buffers are too small for dynamic int8 transport"
                    )
                q_send = send_bytes[:q_bytes]
                q_receive = receive_bytes[:q_bytes]
                _encode_dynamic_int8(
                    send_view,
                    q_send,
                    scale_send.view(-1),
                    work,
                    self.int8_block_size,
                )
                dist.all_to_all_single(
                    q_receive.view(16, -1),
                    q_send.view(16, -1),
                    group=dist.group.WORLD,
                )
                dist.all_to_all_single(
                    scale_receive.view(16, -1),
                    scale_send.view(16, -1),
                    group=dist.group.WORLD,
                )
                _decode_dynamic_int8(
                    q_receive,
                    scale_receive.view(-1),
                    work,
                    packed_send.view(self.view_shape),
                    half_shape=self.view_shape,
                    half_permute=(),
                    block_size=self.int8_block_size,
                )
                packed_result = packed_send
            elif self.cross_dtype == torch.complex64:
                packed_send.view(self.view_shape).copy_(send_view)
                dist.all_to_all_single(
                    torch.view_as_real(packed_receive).view(16, -1),
                    torch.view_as_real(packed_send).view(16, -1),
                    group=dist.group.WORLD,
                )
                packed_result = packed_receive
            else:
                reduced_send, reduced_receive = _reduced_full_buffer_views(
                    packed_send,
                    packed_receive,
                    state.numel(),
                    self.cross_dtype,
                )
                _encode_cross(send_view, reduced_send, self.cross_scale)
                dist.all_to_all_single(
                    reduced_receive.view(16, -1),
                    reduced_send.view(16, -1),
                    group=dist.group.WORLD,
                )
                _decode_cross(
                    reduced_receive, packed_send, self.cross_scale
                )
                packed_result = packed_send
            state.view(self.view_shape).copy_(
                packed_result.view(self.view_shape).permute(
                    self.receive_permute
                )
            )
            if self.dynamic_int8:
                scale_bytes = 4 * num_blocks
                sent_per_peer = shard_bytes // 64 + scale_bytes // 16
                quant_bytes = sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in quant_buffers
                )
                peak_bytes = 4 * shard_bytes + quant_bytes
            else:
                bytes_per_complex = (
                    self.cross_dtype.itemsize
                    if self.cross_dtype == torch.complex64
                    else 2 * self.cross_dtype.itemsize
                )
                sent_per_peer = state.numel() // 16 * bytes_per_complex
                peak_bytes = 4 * shard_bytes
            sweep.communication_count += 15
            sweep.communication_bytes += 15 * sent_per_peer
            workspace = getattr(sweep, "exchange_workspace", None)
            record = getattr(workspace, "record_peer_exchange", None)
            if callable(record):
                for peer in range(16):
                    if peer != sweep.rank:
                        record(peer, sent_per_peer)
            sweep.peak_scratch = max(sweep.peak_scratch, peak_bytes)
            mapping = sweep.persistent_mapping
            for swap in self.swaps:
                a = swap.local_logical_qubit
                b = swap.sharded_logical_qubit
                mapping[a], mapping[b] = mapping[b], mapping[a]
            return False
        if not self.cross_first:
            send_view = state.view(self.view_shape).permute(self.send_permute)
            packed_send.view(self.view_shape).copy_(send_view)
        node_group = _node_group(sweep.rank)
        if self.cross_first:
            self._submit_cross_first(
                sweep,
                node_group=node_group,
                batch=batch,
                stream=stream,
            )
            return False
        dist.all_to_all_single(
            torch.view_as_real(packed_receive).view(8, -1),
            torch.view_as_real(packed_send).view(8, -1),
            group=node_group,
        )
        send_half = sweep.layout_send_buffer
        receive_half = sweep.layout_receive_buffer
        assert send_half is not None and receive_half is not None
        node_value = (sweep.rank >> 3) & 1
        send_value = 1 - node_value
        half_shape = (1, *([2] * (len(self.view_shape) - 2)))
        packed_view = packed_receive.view(self.view_shape)
        selected = packed_view.select(self.cross_axis, send_value)
        if self.half_permute:
            selected = selected.permute(self.half_permute)
        if send_half.dtype == torch.complex64:
            send_half.view(half_shape).copy_(selected)
        else:
            _encode_cross(selected, send_half, self.cross_scale)

        works = _post_cross_node(
            send_half,
            receive_half,
            rank=sweep.rank,
            tag=self.tag,
        )
        pipeline = batch is not None and self.first_half is not None
        if pipeline and self.first_half != node_value:
            raise RuntimeError("hierarchical pipeline half does not match node bit")
        state_view = state.view(self.view_shape)
        incoming = packed_view.select(self.cross_axis, node_value)
        if self.half_permute:
            incoming = incoming.permute(self.half_permute)
        state_view.select(
            1 + self.q_by_bit[3], node_value
        ).copy_(incoming)
        if pipeline:
            assert self.first_half is not None
            self._submit_half(sweep, batch, self.first_half, stream)
        for work in works:
            work.wait()
        remote_destination = state_view.select(
            1 + self.q_by_bit[3], send_value
        )
        if receive_half.dtype == torch.complex64:
            remote_destination.copy_(receive_half.view(half_shape))
        else:
            _decode_cross(receive_half, remote_destination, self.cross_scale)
        if pipeline:
            assert self.first_half is not None
            self._submit_half(sweep, batch, 1 - self.first_half, stream)
            workspace = getattr(sweep, "exchange_workspace", None)
            if workspace is not None:
                workspace.pipeline_prefetch_count += 1
                workspace.pipelined_gate_count += 1

        self._finish_non_direct(sweep)
        return False


def _transport_buffers_valid(
    sweep: _ShardedForwardSweep, state: torch.Tensor
) -> bool:
    send_buffer = sweep.layout_send_buffer
    receive_buffer = sweep.layout_receive_buffer
    cross_dtype = hierarchical_cross_dtype(sweep)
    expected_shape = (
        (state.shape[0], state.shape[1] // 2)
        if cross_dtype == torch.complex64
        else (state.shape[0], state.shape[1] // 2, 2)
    )
    return bool(
        send_buffer is not None
        and receive_buffer is not None
        and send_buffer.shape == expected_shape
        and receive_buffer.shape == expected_shape
        and send_buffer.dtype == cross_dtype
        and receive_buffer.dtype == cross_dtype
        and send_buffer.device == state.device
        and receive_buffer.device == state.device
        and send_buffer.is_contiguous()
        and receive_buffer.is_contiguous()
        and not _overlaps(send_buffer, receive_buffer)
        and not _overlaps(state, send_buffer)
        and not _overlaps(state, receive_buffer)
    )


def _full_transport_buffers_valid(
    sweep: _ShardedForwardSweep, state: torch.Tensor
) -> bool:
    send_buffer = getattr(sweep, "hierarchical_send_buffer", None)
    receive_buffer = getattr(sweep, "hierarchical_receive_buffer", None)
    half_send = sweep.layout_send_buffer
    half_receive = sweep.layout_receive_buffer
    if (
        send_buffer is None
        or receive_buffer is None
        or half_send is None
        or half_receive is None
    ):
        return False
    expected_shape = state.shape
    if not (
        send_buffer.shape == expected_shape
        and receive_buffer.shape == expected_shape
        and send_buffer.dtype == state.dtype
        and receive_buffer.dtype == state.dtype
        and send_buffer.device == state.device
        and receive_buffer.device == state.device
        and send_buffer.is_contiguous()
        and receive_buffer.is_contiguous()
    ):
        return False
    existing = (state, half_send, half_receive)
    return not _overlaps(send_buffer, receive_buffer) and not any(
        _overlaps(candidate, other)
        for candidate in (send_buffer, receive_buffer)
        for other in existing
    )


def _dynamic_quant_buffers_valid(
    sweep: _ShardedForwardSweep, state: torch.Tensor
) -> bool:
    if not hierarchical_dynamic_int8(sweep):
        return True
    quant_buffers = getattr(sweep, "hierarchical_quant_buffers", None)
    if quant_buffers is None or len(quant_buffers) != 6:
        return False
    block_size = configured_dynamic_int8_block_size()
    direct = get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False)
    elements = state.shape[1] if direct else state.shape[1] // 2
    num_blocks = elements // block_size
    expected_scales = (num_blocks, 1)
    quant_buffers = tuple(quant_buffers)
    if any(
        buffer.shape != expected_scales
        or buffer.dtype != torch.float32
        or buffer.device != state.device
        or not buffer.is_contiguous()
        for buffer in quant_buffers[:5]
    ):
        return False
    work = quant_buffers[5]
    if (
        work.shape != (elements, 2)
        or work.dtype != torch.float32
        or work.device != state.device
        or not work.is_contiguous()
    ):
        return False
    if any(
        _overlaps(left, right)
        for index, left in enumerate(quant_buffers)
        for right in quant_buffers[index + 1 :]
    ):
        return False
    existing = (
        state,
        sweep.layout_send_buffer,
        sweep.layout_receive_buffer,
        sweep.hierarchical_send_buffer,
        sweep.hierarchical_receive_buffer,
    )
    if any(
        buffer is None or _overlaps(buffer, other)
        for buffer in quant_buffers
        for other in existing
    ):
        return False
    if direct:
        q_bytes = 2 * state.shape[1]
        send_bytes = sweep.hierarchical_send_buffer.view(torch.int8).view(-1)
        receive_bytes = sweep.hierarchical_receive_buffer.view(
            torch.int8
        ).view(-1)
        if send_bytes.numel() < q_bytes or receive_bytes.numel() < q_bytes:
            return False
        q_views = (send_bytes[:q_bytes], receive_bytes[:q_bytes])
        if any(
            _overlaps(q_view, other)
            for q_view in q_views
            for other in (
                state,
                sweep.layout_send_buffer,
                sweep.layout_receive_buffer,
            )
        ):
            return False
        return not _overlaps(q_views[0], q_views[1])
    q_views = _dynamic_q_views(
        sweep.hierarchical_send_buffer,
        sweep.hierarchical_receive_buffer,
        elements,
    )
    if any(
        _overlaps(q_view, other)
        for q_view in q_views
        for other in (
            state,
            sweep.layout_send_buffer,
            sweep.layout_receive_buffer,
        )
    ):
        return False
    return not any(
        _overlaps(left, right)
        for index, left in enumerate(q_views)
        for right in q_views[index + 1 :]
    )


def hierarchical_transport_valid(
    sweep: _ShardedForwardSweep, state: torch.Tensor
) -> bool:
    """Validate full- and half-shard transport buffers without aliasing."""
    return bool(
        _transport_buffers_valid(sweep, state)
        and _full_transport_buffers_valid(sweep, state)
        and _dynamic_quant_buffers_valid(sweep, state)
    )


def bind_hierarchical(
    sweep: _ShardedForwardSweep,
    swaps: tuple[StatevectorLayoutSwap, ...],
) -> HierarchicalExchange | None:
    """Bind the 2x8 exchange only when every rank can follow the same path."""
    if (
        not get_bool("FQ_STATEVECTOR_HIERARCHICAL_EXCHANGE", True)
        or (sweep.world_size, sweep.local_world_size) != (16, 8)
        or sweep.process_group is not None
        or sweep.backend != "nccl"
        or len(swaps) != 4
        or _ket_checkpoint_mode() == "all"
        or not getattr(sweep, "local_output_in_place", False)
    ):
        return None
    state = sweep.shard_state.amplitudes
    if (
        state.ndim != 2
        or state.shape[0] != 1
        or not state.is_contiguous()
        or not _is_cuda_state(state)
        or state.dtype != torch.complex64
        or not hierarchical_transport_valid(sweep, state)
    ):
        return None
    n_qubits = sweep.ir.n_wires
    rank_bits = sweep.plan.rank_address_bits
    local_bits = n_qubits - rank_bits
    if (
        rank_bits != 4
        or local_bits < 4
        or state.shape[1] != 1 << local_bits
        or len({swap.local_physical_qubit for swap in swaps}) != 4
        or len({swap.before_instruction for swap in swaps}) != 1
    ):
        return None
    by_bit: dict[int, StatevectorLayoutSwap] = {}
    for swap in swaps:
        bit = n_qubits - 1 - swap.sharded_physical_qubit
        if (
            bit not in range(4)
            or not 0 <= swap.local_physical_qubit < local_bits
            or not local_bits <= swap.sharded_physical_qubit < n_qubits
            or bit in by_bit
        ):
            return None
        by_bit[bit] = swap
    if set(by_bit) != {0, 1, 2, 3}:
        return None

    q_by_bit = tuple(by_bit[bit].local_physical_qubit for bit in range(4))
    direct = get_bool("FQ_STATEVECTOR_DIRECT_4BIT_EXCHANGE", False)
    cross_first = (
        not direct
        and get_bool("FQ_STATEVECTOR_HIERARCHICAL_CROSS_FIRST", True)
    )
    cross_dtype = hierarchical_cross_dtype(sweep)
    cross_scale = hierarchical_cross_scale(sweep)
    dynamic_int8 = hierarchical_dynamic_int8(sweep)
    int8_block_size = (
        configured_dynamic_int8_block_size() if dynamic_int8 else 0
    )
    intra_dtype = configured_intra_dtype() if dynamic_int8 else torch.complex64
    exchanged_qubits = q_by_bit if direct else q_by_bit[:3]
    exchanged_bits = (3, 2, 1, 0) if direct else (2, 1, 0)
    send_axes = tuple(1 + q_by_bit[bit] for bit in exchanged_bits)
    rest_qubits = tuple(
        q for q in range(local_bits) if q not in exchanged_qubits
    )
    rest_axes = tuple(1 + q for q in rest_qubits)
    labels = (
        *(q_by_bit[bit] for bit in exchanged_bits),
        *rest_qubits,
    )
    receive_permute = (
        0,
        *(1 + labels.index(q) for q in range(local_bits)),
    )
    cross_qubit = q_by_bit[3]
    cross_axis = 1 + labels.index(cross_qubit)
    remaining_labels = tuple(q for q in labels if q != cross_qubit)
    half_permute = (
        0,
        *(
            1 + remaining_labels.index(q)
            for q in range(local_bits)
            if q != cross_qubit
        ),
    )
    inter_swap_index = next(
        index for index, swap in enumerate(swaps) if swap is by_bit[3]
    )
    instruction_index = swaps[0].before_instruction
    first_half = (
        ((int(sweep.rank) >> 3) & 1)
        if not direct
        and q_by_bit[3] == 0
        and get_bool("FQ_STATEVECTOR_HIERARCHICAL_PIPELINE", True)
        else None
    )
    return HierarchicalExchange(
        swaps=tuple(swaps),
        inter=by_bit[3],
        q_by_bit=q_by_bit,  # type: ignore[arg-type]
        view_shape=(1, *([2] * local_bits)),
        send_permute=(0, *send_axes, *rest_axes),
        receive_permute=receive_permute,
        shard_bytes=state.numel() * state.element_size(),
        tag=instruction_index * max(1, rank_bits) + inter_swap_index,
        direct=direct,
        cross_axis=cross_axis,
        half_permute=half_permute,
        half_labels=remaining_labels,
        first_half=first_half,
        cross_first=cross_first,
        cross_dtype=cross_dtype,
        cross_scale=cross_scale,
        dynamic_int8=dynamic_int8,
        int8_block_size=int8_block_size,
        intra_dtype=intra_dtype,
    )
