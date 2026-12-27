"""Sequenced tensor transport and metadata schemas for MPS reverse mode."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, TypedDict

import torch
import torch.distributed as dist
from torch.profiler import record_function

from flagquantum.compute.local import get_platform_runtime
from flagquantum.core.ir.circuit import Instruction
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import (
    _group_global_rank,
    _resolve_process_group,
)

from .records import MPSReverseContractError
from .state import RankOwnedMPSState
from .transport import (
    StaticP2PBatch,
    _p2p_timeout,
    _recv_tensor_batch_p2p,
    _recv_tensor_p2p,
    _recv_tensor_static_p2p,
    _send_tensor_batch_p2p,
    _send_tensor_p2p,
    _send_tensor_static_p2p,
)


@dataclass
class ReverseLayerHaloPrefetch:
    requests: tuple[Any, ...]
    buffers: tuple[torch.Tensor, ...]
    received: dict[int, torch.Tensor]
    stream: torch.cuda.Stream | None
    message_count: int
    payload_bytes: int
    intra_node_payload_bytes: int
    inter_node_payload_bytes: int


_LAYER_HALO_STREAMS: dict[int | None, torch.cuda.Stream] = {}


def begin_reverse_layer_halo_prefetch(
    layer: Sequence[tuple[int, Instruction, int]],
    state: RankOwnedMPSState,
    global_shapes: Mapping[int, Sequence[int]],
) -> tuple[ReverseLayerHaloPrefetch | None, frozenset[int]]:
    """Launch disjoint layer-boundary halo sends before rank-local compute.

    The result describes the *layer*, not this rank: a rank that owns neither
    qubit of a cut still receives a prefetch object (with no transfers) for as
    long as the layer cuts anything. All ranks must follow the same layer
    schedule, including any collective needed for dynamic splits. Only a
    layer with no cut qubit at all returns ``None``.
    """
    boundary = tuple(
        (index, left_wire, state.owner(left_wire), state.owner(left_wire + 1))
        for index, _, left_wire in layer
        if state.owner(left_wire) != state.owner(left_wire + 1)
    )
    indices = frozenset(index for index, _, _, _ in boundary)
    group = state.process_group
    operations = []
    buffers = []
    received = {}
    peers = []
    for index, left_wire, left_owner, right_owner in boundary:
        if state.rank == right_owner:
            value = state.local_tensors[left_wire + 1].contiguous().reshape(-1)
            buffers.append(value)
            peers.append(left_owner)
            operations.append(
                dist.P2POp(
                    dist.isend,
                    value,
                    _group_global_rank(group, left_owner),
                    group,
                )
            )
        elif state.rank == left_owner:
            shape = tuple(int(value) for value in global_shapes[left_wire + 1])
            reference = next(iter(state.local_tensors.values()))
            value = torch.empty(
                math.prod(shape),
                dtype=reference.dtype,
                device=reference.device,
            )
            buffers.append(value)
            peers.append(right_owner)
            received[index] = value.reshape(shape)
            operations.append(
                dist.P2POp(
                    dist.irecv,
                    value,
                    _group_global_rank(group, right_owner),
                    group,
                )
            )
    if not boundary:
        return None, indices
    device = next(iter(state.local_tensors.values())).device
    stream = None
    requests: tuple[Any, ...] = ()
    if operations:
        if device.type == "cuda":
            stream = _LAYER_HALO_STREAMS.get(device.index)
            if stream is None:
                stream = get_platform_runtime(device.type).stream(device)
                _LAYER_HALO_STREAMS[device.index] = stream
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                requests = tuple(dist.batch_isend_irecv(operations))
        else:
            requests = tuple(dist.batch_isend_irecv(operations))
    local_world_size = _placement.resolve_local_world_size(state.world_size)
    payload_bytes = sum(value.numel() * value.element_size() for value in buffers)
    intra_node_payload_bytes = sum(
        value.numel() * value.element_size()
        for value, peer in zip(buffers, peers, strict=True)
        if state.rank // local_world_size == peer // local_world_size
    )
    return (
        ReverseLayerHaloPrefetch(
            requests=requests,
            buffers=tuple(buffers),
            received=received,
            stream=stream,
            message_count=len(operations),
            payload_bytes=payload_bytes,
            intra_node_payload_bytes=intra_node_payload_bytes,
            inter_node_payload_bytes=payload_bytes - intra_node_payload_bytes,
        ),
        indices,
    )


def finish_reverse_layer_halo_prefetch(
    prefetch: ReverseLayerHaloPrefetch | None,
) -> float:
    """Wait for a prefetched boundary layer and join its CUDA stream."""
    if prefetch is None:
        return 0.0
    timeout = _p2p_timeout()
    started = time.perf_counter()
    with record_function("flagquantum::mps::p2p_layer_prefetch_wait"):
        for request in prefetch.requests:
            completed = request.wait(timeout=timeout)
            if completed is False:
                raise MPSReverseContractError("MPS layer halo prefetch timed out")
    if prefetch.stream is not None:
        torch.cuda.current_stream().wait_stream(prefetch.stream)
    return time.perf_counter() - started


def send_reverse_tensor(
    tensor: torch.Tensor, *, destination: int, sequence: int
) -> None:
    with record_function("flagquantum::mps::p2p_send"):
        _send_tensor_p2p(
            tensor,
            dst=destination,
            sequence=sequence,
            process_group=_resolve_process_group(),
        )


def receive_reverse_tensor(
    reference: torch.Tensor, *, source: int, sequence: int
) -> torch.Tensor:
    try:
        with record_function("flagquantum::mps::p2p_recv"):
            return _recv_tensor_p2p(
                src=source,
                reference=reference,
                sequence=sequence,
                process_group=_resolve_process_group(),
            )
    except RuntimeError as exc:
        raise MPSReverseContractError(str(exc)) from exc


def send_reverse_tensor_batch(
    tensors: Sequence[torch.Tensor], *, destination: int, sequences: Sequence[int]
) -> None:
    with record_function("flagquantum::mps::p2p_batch_send"):
        _send_tensor_batch_p2p(
            tensors,
            dst=destination,
            sequences=sequences,
            process_group=_resolve_process_group(),
        )


def receive_reverse_tensor_batch(
    references: Sequence[torch.Tensor],
    *,
    source: int,
    sequences: Sequence[int],
    validate_shapes: bool = True,
) -> tuple[torch.Tensor, ...]:
    try:
        with record_function("flagquantum::mps::p2p_batch_recv"):
            return _recv_tensor_batch_p2p(
                src=source,
                references=references,
                sequences=sequences,
                validate_shapes=validate_shapes,
                process_group=_resolve_process_group(),
            )
    except RuntimeError as exc:
        raise MPSReverseContractError(str(exc)) from exc


class _ReverseRecordMetadata(TypedDict):
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    split_info: dict[str, Any]


def _require_positive_dimensions(dimensions: Iterable[object]) -> None:
    for value in dimensions:
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
            or math.floor(value) != value
        ):
            raise MPSReverseContractError(
                "MPS record shapes must contain positive integers"
            )


def _reverse_record_values(payload: Mapping[str, Any]) -> list[float]:
    inputs = tuple(tuple(shape) for shape in payload["input_shapes"])
    outputs = tuple(tuple(shape) for shape in payload["output_shapes"])
    if (
        len(inputs) != 2
        or len(outputs) != 2
        or any(len(shape) != 4 for shape in inputs + outputs)
    ):
        raise MPSReverseContractError(
            "MPS record tensor schema requires two rank-4 tensors"
        )
    _require_positive_dimensions(value for shape in inputs + outputs for value in shape)
    info = dict(payload.get("split_info", {}))
    values = [
        1.0,
        *map(float, inputs[0]),
        *map(float, inputs[1]),
        *map(float, outputs[0]),
        *map(float, outputs[1]),
        float(info.get("rank", -1)),
        float(info.get("original_rank", -1)),
        float(info.get("discarded_weight", 0.0)),
        float(info.get("singular_value_gap", "nan")),
    ]
    return values


def encode_reverse_record(
    payload: Mapping[str, Any], reference: torch.Tensor
) -> torch.Tensor:
    return torch.tensor(
        _reverse_record_values(payload), dtype=torch.float64, device=reference.device
    )


def _decode_reverse_values(values: Sequence[float]) -> _ReverseRecordMetadata:
    if values[0] != 1:
        raise MPSReverseContractError("unsupported MPS record tensor schema version")
    _require_positive_dimensions(values[1:17])
    info = {"discarded_weight": float(values[19])}
    if int(values[17]) >= 0:
        info["rank"] = int(values[17])
    if int(values[18]) >= 0:
        info["original_rank"] = int(values[18])
    if not math.isnan(values[20]):
        info["singular_value_gap"] = float(values[20])
    return {
        "input_shapes": (tuple(map(int, values[1:5])), tuple(map(int, values[5:9]))),
        "output_shapes": (
            tuple(map(int, values[9:13])),
            tuple(map(int, values[13:17])),
        ),
        "split_info": info,
    }


def decode_reverse_record(schema: torch.Tensor) -> _ReverseRecordMetadata:
    if schema.ndim != 1 or schema.numel() != 21:
        raise MPSReverseContractError(
            "MPS record tensor schema requires 21 scalar fields"
        )
    return _decode_reverse_values(schema.detach().cpu().tolist())


def broadcast_reverse_record(
    payload: Mapping[str, Any] | None, owner: int, reference: torch.Tensor
) -> _ReverseRecordMetadata:
    """Broadcast dynamic split metadata with one fixed tensor schema."""
    group = _resolve_process_group()
    schema = torch.empty(21, dtype=torch.float64, device=reference.device)
    if dist.get_rank(group) == owner:
        assert payload is not None
        schema.copy_(encode_reverse_record(payload, reference))
    dist.broadcast(
        schema,
        src=_group_global_rank(group, owner),
        group=group,
    )
    return decode_reverse_record(schema)


def all_reduce_reverse_layer_records(
    payloads: Mapping[int, Mapping[str, Any]],
    entries: Sequence[tuple[int, int]],
    reference: torch.Tensor,
) -> dict[int, _ReverseRecordMetadata]:
    """Exchange one disjoint layer's dynamic metadata in one collective."""
    if not entries:
        return {}
    group = _resolve_process_group()
    rank = dist.get_rank(group)
    # Stage the entire host-known schema once, including zero rows for
    # splits owned elsewhere, rather than enqueueing a copy per gate.
    zero = [0.0] * 21
    local_rows = [
        _reverse_record_values(payloads[index]) if rank == owner else zero
        for index, owner in entries
    ]
    schemas = torch.tensor(local_rows, dtype=torch.float64, device="cpu").to(
        reference.device, non_blocking=True
    )
    dist.all_reduce(schemas, op=dist.ReduceOp.SUM, group=group)
    rows = schemas.detach().cpu().tolist()
    return {
        instruction_index: _decode_reverse_values(rows[position])
        for position, (instruction_index, _) in enumerate(entries)
    }


def static_shape_generation(shape: Sequence[int]) -> int:
    content = ",".join(str(int(value)) for value in shape).encode()
    return int.from_bytes(hashlib.sha256(content).digest()[:7], "little")


def prefer_ordered_cuda_layers(device: torch.device, world_size: int) -> bool:
    """Keep layer synchronization on single-host CUDA with interior ranks."""
    return (
        device.type == "cuda"
        and world_size > 2
        and _placement.resolve_local_world_size(world_size) == world_size
    )


def adjacent_cut_batch(
    count: int, device: torch.device, world_size: int
) -> StaticP2PBatch | None:
    """Keep single-host CUDA on the lower-latency ordered exchanges."""
    if count != 2 or prefer_ordered_cuda_layers(device, world_size):
        return None
    return StaticP2PBatch()


def send_static_reverse_tensor(
    tensor: torch.Tensor,
    *,
    destination: int,
    sequence: int,
    shape: Sequence[int],
    batch: StaticP2PBatch | None = None,
) -> None:
    with record_function("flagquantum::mps::p2p_static_send"):
        _send_tensor_static_p2p(
            tensor,
            dst=destination,
            sequence=sequence,
            expected_shape=shape,
            shape_generation=static_shape_generation(shape),
            process_group=_resolve_process_group(),
            batch=batch,
        )


def receive_static_reverse_tensor(
    reference: torch.Tensor,
    *,
    source: int,
    sequence: int,
    shape: Sequence[int],
    batch: StaticP2PBatch | None = None,
) -> torch.Tensor:
    try:
        with record_function("flagquantum::mps::p2p_static_recv"):
            return _recv_tensor_static_p2p(
                src=source,
                reference=reference,
                sequence=sequence,
                expected_shape=shape,
                shape_generation=static_shape_generation(shape),
                process_group=_resolve_process_group(),
                batch=batch,
            )
    except RuntimeError as exc:
        raise MPSReverseContractError(str(exc)) from exc


__all__ = (
    "ReverseLayerHaloPrefetch",
    "prefer_ordered_cuda_layers",
    "adjacent_cut_batch",
    "begin_reverse_layer_halo_prefetch",
    "broadcast_reverse_record",
    "all_reduce_reverse_layer_records",
    "decode_reverse_record",
    "encode_reverse_record",
    "finish_reverse_layer_halo_prefetch",
    "receive_reverse_tensor",
    "receive_reverse_tensor_batch",
    "receive_static_reverse_tensor",
    "send_reverse_tensor",
    "send_reverse_tensor_batch",
    "send_static_reverse_tensor",
    "static_shape_generation",
)
