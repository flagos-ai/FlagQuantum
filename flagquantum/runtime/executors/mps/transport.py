"""State-owning P2P transport for distributed MPS execution."""

from __future__ import annotations

import datetime
import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any, TypedDict

import torch
import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.runtime._env import env_positive_float
from flagquantum.runtime.distributed.scope_state import (
    _resolve_process_group,
    has_active_distributed_context,
)

from .errors import MPSReverseContractError


def _p2p_timeout() -> datetime.timedelta:
    seconds = env_positive_float("FLAGQUANTUM_MPS_P2P_TIMEOUT_SECONDS", 120.0)
    return datetime.timedelta(seconds=seconds)


def _p2p_state(process_group: object | None = None) -> str:
    if not dist.is_initialized():
        return "process_group=uninitialized"
    group = _resolve_process_group(process_group)
    backend = dist.get_backend() if group is None else dist.get_backend(group)
    rank = dist.get_rank() if group is None else dist.get_rank(group)
    world_size = dist.get_world_size() if group is None else dist.get_world_size(group)
    return (
        f"process_group=initialized,backend={backend},"
        f"rank={rank},world_size={world_size}"
    )


def _peer_global_rank(process_group: Any | None, peer: int) -> int:
    if process_group is None:
        return int(peer)
    return int(dist.get_global_rank(process_group, int(peer)))


class _GroupKwargs(TypedDict, total=False):
    process_group: object


def _p2p_group_kwargs(group: object | None) -> _GroupKwargs:
    return {} if group is None else {"process_group": group}


def _probe_short_nccl_transfer(
    request: dist.Work,
    timeout: datetime.timedelta,
    process_group: object | None,
    *,
    known_shape: bool = False,
) -> None:
    # PyTorch 2.13 WorkNCCL::wait(timeout) sleeps 1 ms between checks.
    # Probe briefly for small messages, then always enter the original timed
    # wait for stream ordering, timeout accounting from launch and errors.
    if timeout.total_seconds() < 0.01 or not dist.is_initialized():
        return
    group = _resolve_process_group(process_group)
    if dist.get_backend(group) != "nccl":
        return
    # A known-shape receive may span the peer's factorization. Keep
    # yielding during that interval, bounding the probe by 20% of the
    # configured timeout even for short diagnostic runs.
    window = min(0.016, timeout.total_seconds() / 5) if known_shape else 0.002
    deadline = time.monotonic() + window
    while time.monotonic() < deadline:
        if request.is_completed():
            return
        time.sleep(0.00001 if known_shape else 0.00005)


def _wait_batched_p2p(
    operations: list[dist.P2POp],
    *,
    diagnostic: str,
    cuda: bool = False,
    process_group: object | None = None,
    known_shape: bool = False,
) -> None:
    timeout = _p2p_timeout()
    started = time.perf_counter()
    _MPS_P2P_STATS["physical_message_count"] += len(operations)
    for request in dist.batch_isend_irecv(operations):
        try:
            if cuda:
                _probe_short_nccl_transfer(
                    request, timeout, process_group, known_shape=known_shape
                )
            completed = request.wait(timeout=timeout)
        except Exception as exc:
            raise RuntimeError(
                f"MPS P2P failed: {diagnostic}; {_p2p_state(process_group)}; "
                f"timeout_seconds={timeout.total_seconds():g}; cause={exc}"
            ) from exc
        if completed is False:
            raise RuntimeError(
                f"MPS P2P timeout: {diagnostic}; {_p2p_state(process_group)}; "
                f"timeout_seconds={timeout.total_seconds():g}"
            )
    _MPS_P2P_STATS["host_wait_seconds"] += time.perf_counter() - started


_MPS_P2P_STREAMS: dict[tuple[str, int | None], torch.cuda.Stream] = {}
_WARMED_MPS_NEIGHBORS: set[tuple[int, int, int, str]] = set()
_MPS_P2P_BUFFER_POOL: dict[tuple[str, int | None, torch.dtype, int], torch.Tensor] = {}
_MPS_STATIC_DESCRIPTOR_CACHE: dict[
    tuple[int, int, int, int], tuple[int, tuple[int, ...], torch.dtype]
] = {}
_MPS_P2P_STATS: dict[str, float | int] = {
    "physical_message_count": 0,
    "logical_tensor_count": 0,
    "logical_payload_bytes": 0,
    "host_wait_seconds": 0.0,
    "overlap_work_seconds": 0.0,
    "buffer_pool_hits": 0,
    "buffer_pool_misses": 0,
    "buffer_pool_bytes": 0,
    "descriptor_message_count": 0,
    "descriptor_cache_hits": 0,
    "descriptor_cache_misses": 0,
    "descriptor_cache_invalidations": 0,
    "static_payload_message_count": 0,
}


def reset_mps_p2p_stats() -> None:
    for key in tuple(_MPS_P2P_STATS):
        _MPS_P2P_STATS[key] = 0.0 if "seconds" in key else 0


def mps_p2p_stats() -> dict[str, float | int]:
    return dict(_MPS_P2P_STATS)


def clear_mps_static_descriptor_cache() -> None:
    _MPS_STATIC_DESCRIPTOR_CACHE.clear()


def mps_static_descriptor_cache_entries() -> int:
    return len(_MPS_STATIC_DESCRIPTOR_CACHE)


def _pooled_p2p_buffer(
    *, device: torch.device, dtype: torch.dtype, elements: int
) -> torch.Tensor:
    key = (device.type, device.index, dtype, int(elements))
    value = _MPS_P2P_BUFFER_POOL.get(key)
    if value is not None:
        _MPS_P2P_STATS["buffer_pool_hits"] += 1
        return value
    value = torch.empty(elements, dtype=dtype, device=device)
    _MPS_P2P_BUFFER_POOL[key] = value
    _MPS_P2P_STATS["buffer_pool_misses"] += 1
    _MPS_P2P_STATS["buffer_pool_bytes"] += value.numel() * value.element_size()
    return value


def _run_batched_p2p(
    operations: list[dist.P2POp],
    device: torch.device,
    *,
    diagnostic: str,
    process_group: object | None = None,
    known_shape: bool = False,
) -> None:
    if device.type != "cuda":
        _wait_batched_p2p(
            operations,
            diagnostic=diagnostic,
            process_group=process_group,
        )
        return
    key = (device.type, device.index)
    stream = _MPS_P2P_STREAMS.get(key)
    if stream is None:
        stream = get_platform_runtime(device.type).stream(device)
        _MPS_P2P_STREAMS[key] = stream
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        _wait_batched_p2p(
            operations,
            diagnostic=diagnostic,
            process_group=process_group,
            cuda=True,
            known_shape=known_shape,
        )
    current.wait_stream(stream)


def _run_batched_p2p_with_overlap(
    operations: list[dist.P2POp],
    device: torch.device,
    *,
    diagnostic: str,
    overlap_work: Callable[[], object],
    process_group: object | None = None,
) -> None:
    """Launch CUDA P2P, execute independent local work, then join explicitly."""
    if device.type != "cuda":
        _wait_batched_p2p(
            operations,
            diagnostic=diagnostic,
            process_group=process_group,
        )
        started = time.perf_counter()
        overlap_work()
        _MPS_P2P_STATS["overlap_work_seconds"] += time.perf_counter() - started
        return
    with _overlapping_p2p(
        operations, device, diagnostic=diagnostic, process_group=process_group
    ):
        overlap_work()


@contextmanager
def _overlapping_p2p(
    operations: list[dist.P2POp],
    device: torch.device,
    *,
    diagnostic: str,
    process_group: object | None,
    known_shape: bool = False,
) -> Iterator[None]:
    """Always join the posted transfers, including on local compute failure."""
    timeout = _p2p_timeout()
    stream = current = None
    _MPS_P2P_STATS["physical_message_count"] += len(operations)
    if device.type == "cuda":
        key = (device.type, device.index)
        stream = _MPS_P2P_STREAMS.get(key)
        if stream is None:
            stream = get_platform_runtime(device.type).stream(device)
            _MPS_P2P_STREAMS[key] = stream
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            requests = dist.batch_isend_irecv(operations)
    else:
        requests = dist.batch_isend_irecv(operations)
    work_started = time.perf_counter()
    try:
        yield
    finally:
        _MPS_P2P_STATS["overlap_work_seconds"] += time.perf_counter() - work_started
        wait_started = time.perf_counter()
        try:
            for request in requests:
                try:
                    if current is not None:
                        _probe_short_nccl_transfer(
                            request, timeout, process_group, known_shape=known_shape
                        )
                    completed = request.wait(timeout=timeout)
                except Exception as exc:
                    raise RuntimeError(
                        f"MPS P2P failed: {diagnostic}; "
                        f"{_p2p_state(process_group)}; cause={exc}"
                    ) from exc
                if completed is False:
                    raise RuntimeError(
                        f"MPS P2P timeout: {diagnostic}; {_p2p_state(process_group)}"
                    )
        finally:
            if current is not None and stream is not None:
                current.wait_stream(stream)
            _MPS_P2P_STATS["host_wait_seconds"] += time.perf_counter() - wait_started


def warmup_mps_neighbor_communicators(
    device: torch.device,
    *,
    process_group: object | None = None,
) -> float:
    """Collectively initialize every adjacent-rank P2P route before timing."""
    if not dist.is_initialized():
        return 0.0
    group = _resolve_process_group(process_group)
    if group is None and has_active_distributed_context():
        return 0.0
    if group is None:
        group = dist.distributed_c10d._get_default_group()
    world = dist.get_world_size(group)
    if world <= 1:
        return 0.0
    rank = dist.get_rank(group)
    key = (id(group), world, rank, str(device))
    if key in _WARMED_MPS_NEIGHBORS:
        return 0.0
    started = time.perf_counter()
    operations: list[dist.P2POp] = []
    buffers: list[torch.Tensor] = []
    for peer in (rank - 1, rank + 1):
        if not 0 <= peer < world:
            continue
        global_peer = _peer_global_rank(group, peer)
        send = torch.tensor([rank], dtype=torch.int64, device=device)
        recv = torch.empty_like(send)
        tag = 9_400_000 + min(rank, peer)
        buffers.extend((send, recv))
        operations.extend(
            (
                dist.P2POp(dist.isend, send, global_peer, group, tag),
                dist.P2POp(dist.irecv, recv, global_peer, group, tag),
            )
        )
    _run_batched_p2p(
        operations,
        device,
        diagnostic=f"phase=communicator_warmup,peers={tuple((rank - 1, rank + 1))}",
        **_p2p_group_kwargs(group),
    )
    if device.type == "cuda":
        get_platform_runtime(device.type).synchronize(device)
    _WARMED_MPS_NEIGHBORS.add(key)
    return time.perf_counter() - started


def _overlap_known_receive(
    tensor: torch.Tensor, src: int, process_group: object | None
) -> AbstractContextManager[None]:
    group = _resolve_process_group(process_group)
    peer = _peer_global_rank(group, src)
    op = dist.P2POp(dist.irecv, tensor.view(-1), peer, group)
    _MPS_P2P_STATS["static_payload_message_count"] += 1
    return _overlapping_p2p(
        [op],
        tensor.device,
        process_group=group,
        known_shape=True,
        diagnostic=f"direction=prefetch,peer={src},shape={tuple(tensor.shape)}",
    )


def _exchange_split_batch(
    outgoing: torch.Tensor,
    incoming: torch.Tensor,
    *,
    peer: int,
    first: bool,
    process_group: object | None,
    diagnostics: torch.Tensor | None = None,
) -> None:
    """Exchange complementary samples and optionally the right owner's report."""
    group = _resolve_process_group(process_group)
    target = _peer_global_rank(group, peer)
    send = dist.P2POp(dist.isend, outgoing.view(-1), target, group)
    receive = dist.P2POp(dist.irecv, incoming.view(-1), target, group)
    operations = [send, receive] if first else [receive, send]
    sent = outgoing.nbytes
    if diagnostics is not None:
        operations.append(
            dist.P2POp(dist.irecv if first else dist.isend, diagnostics, target, group)
        )
        if not first:
            sent += diagnostics.nbytes
    _MPS_P2P_STATS["logical_tensor_count"] += 1 + int(
        diagnostics is not None and not first
    )
    _MPS_P2P_STATS["logical_payload_bytes"] += sent
    _MPS_P2P_STATS["static_payload_message_count"] += len(operations)
    _run_batched_p2p(
        operations,
        outgoing.device,
        known_shape=True,
        diagnostic=f"direction=split_batch,peer={peer},shape={tuple(outgoing.shape)}",
        **_p2p_group_kwargs(group),
    )


def _known_shape_p2p(
    tensor: torch.Tensor,
    *,
    peer: int,
    sending: bool,
    process_group: object | None,
    logical_count: int = 1,
) -> None:
    """Send or receive a contiguous payload whose shape is known at both ends."""
    group = _resolve_process_group(process_group)
    global_peer = _peer_global_rank(group, peer)
    if sending:
        _MPS_P2P_STATS["logical_tensor_count"] += logical_count
        _MPS_P2P_STATS["logical_payload_bytes"] += (
            tensor.numel() * tensor.element_size()
        )
    _MPS_P2P_STATS["static_payload_message_count"] += 1
    op = dist.isend if sending else dist.irecv
    _run_batched_p2p(
        [dist.P2POp(op, tensor.view(-1), global_peer, group)],
        tensor.device,
        known_shape=True,
        diagnostic=(
            f"direction={'send' if sending else 'receive'}_known_shape,"
            f"peer={peer},tensor_shape={tuple(tensor.shape)}"
        ),
        **_p2p_group_kwargs(group),
    )


def _send_tensor_p2p(
    tensor: torch.Tensor,
    *,
    dst: int,
    sequence: int | None = None,
    process_group: object | None = None,
) -> None:
    tensor = tensor.contiguous()
    group = _resolve_process_group(process_group)
    global_dst = _peer_global_rank(group, dst)
    _MPS_P2P_STATS["logical_tensor_count"] += 1
    _MPS_P2P_STATS["logical_payload_bytes"] += tensor.numel() * tensor.element_size()
    descriptor = torch.tensor(
        ((-1 if sequence is None else int(sequence)), *tuple(tensor.shape)),
        dtype=torch.int64,
        device=tensor.device,
    )
    _MPS_P2P_STATS["descriptor_message_count"] += 1
    _run_batched_p2p(
        [
            dist.P2POp(dist.isend, descriptor, global_dst, group),
            dist.P2POp(dist.isend, tensor.reshape(-1), global_dst, group),
        ],
        tensor.device,
        diagnostic=(
            f"direction=send,peer={dst},sequence={sequence},"
            f"tensor_shape={tuple(tensor.shape)}"
        ),
        **_p2p_group_kwargs(group),
    )


def _recv_tensor_p2p(
    *,
    src: int,
    reference: torch.Tensor,
    sequence: int | None = None,
    process_group: object | None = None,
) -> torch.Tensor:
    group = _resolve_process_group(process_group)
    global_src = _peer_global_rank(group, src)
    descriptor = torch.empty(
        (reference.ndim + 1,), dtype=torch.int64, device=reference.device
    )
    _run_batched_p2p(
        [dist.P2POp(dist.irecv, descriptor, global_src, group)],
        reference.device,
        diagnostic=(
            f"direction=receive_descriptor,peer={src},sequence={sequence},"
            f"tensor_shape={tuple(reference.shape)}"
        ),
        **_p2p_group_kwargs(group),
    )
    values = descriptor.detach().cpu().tolist()
    actual_sequence = int(values[0])
    sequence_mismatch = sequence is not None and actual_sequence != int(sequence)
    shape_tuple = tuple(int(value) for value in values[1:])
    flat = torch.empty(
        int(math.prod(shape_tuple)),
        dtype=reference.dtype,
        device=reference.device,
    )
    _run_batched_p2p(
        [dist.P2POp(dist.irecv, flat, global_src, group)],
        reference.device,
        diagnostic=(
            f"direction=receive_payload,peer={src},sequence={sequence},"
            f"actual_sequence={actual_sequence},tensor_shape={shape_tuple}"
        ),
        **_p2p_group_kwargs(group),
    )
    if sequence_mismatch:
        raise RuntimeError(
            f"MPS P2P sequence mismatch from peer {src}: expected {sequence}, "
            f"received {actual_sequence}; payload drained before failure"
        )
    return flat.reshape(shape_tuple)


def _static_descriptor_key(
    peer: int, sequence: int, direction: int, process_group: object | None = None
) -> tuple[int, int, int, int]:
    return (int(peer), int(sequence), int(direction), id(process_group))


class StaticP2PBatch:
    """Join independent cached payloads. Flush before any descriptor handshake."""

    def __init__(self) -> None:
        self.operations: list[dist.P2POp] = []
        self.diagnostics: list[str] = []
        self.group: object | None = None
        self.device: torch.device | None = None

    def append(
        self,
        operation: dist.P2POp,
        device: torch.device,
        group: object | None,
        diagnostic: str,
    ) -> None:
        if self.operations and (self.group is not group or self.device != device):
            raise RuntimeError(
                "MPS static P2P batch requires one device and process group"
            )
        self.group, self.device = group, device
        self.operations.append(operation)
        self.diagnostics.append(diagnostic)

    def flush(self) -> None:
        if not self.operations:
            return
        assert self.device is not None
        try:
            _run_batched_p2p(
                self.operations,
                self.device,
                diagnostic=" | ".join(self.diagnostics),
                **_p2p_group_kwargs(self.group),
            )
        except RuntimeError as exc:
            raise MPSReverseContractError(str(exc)) from exc
        self.operations = []
        self.diagnostics.clear()


def _send_tensor_static_p2p(
    tensor: torch.Tensor,
    *,
    dst: int,
    sequence: int,
    expected_shape: Sequence[int],
    shape_generation: int,
    process_group: object | None = None,
    batch: StaticP2PBatch | None = None,
) -> None:
    """Send payload-only after one descriptor validation for a shape generation."""
    group = _resolve_process_group(process_group)
    global_dst = _peer_global_rank(group, dst)
    shape = tuple(int(value) for value in expected_shape)
    if tuple(tensor.shape) != shape:
        raise RuntimeError(
            f"MPS static P2P shape mismatch before send: expected {shape}, received {tuple(tensor.shape)}"
        )
    key = _static_descriptor_key(dst, sequence, 0, group)
    signature = (int(shape_generation), shape, tensor.dtype)
    cached = _MPS_STATIC_DESCRIPTOR_CACHE.get(key)
    if cached != signature:
        if batch is not None:
            batch.flush()
        if cached is not None:
            _MPS_P2P_STATS["descriptor_cache_invalidations"] += 1
        _MPS_P2P_STATS["descriptor_cache_misses"] += 1
        _send_tensor_p2p(
            tensor,
            dst=dst,
            sequence=sequence,
            process_group=group,
        )
        _MPS_STATIC_DESCRIPTOR_CACHE[key] = signature
        return
    _MPS_P2P_STATS["descriptor_cache_hits"] += 1
    _MPS_P2P_STATS["logical_tensor_count"] += 1
    _MPS_P2P_STATS["logical_payload_bytes"] += tensor.numel() * tensor.element_size()
    _MPS_P2P_STATS["static_payload_message_count"] += 1
    operation = dist.P2POp(
        dist.isend, tensor.contiguous().reshape(-1), global_dst, group
    )
    diagnostic = f"direction=static_send,peer={dst},sequence={sequence},generation={shape_generation}"
    if batch is None:
        _run_batched_p2p(
            [operation],
            tensor.device,
            diagnostic=diagnostic,
            **_p2p_group_kwargs(group),
        )
    else:
        batch.append(operation, tensor.device, group, diagnostic)


def _recv_tensor_static_p2p(
    *,
    src: int,
    reference: torch.Tensor,
    sequence: int,
    expected_shape: Sequence[int],
    shape_generation: int,
    process_group: object | None = None,
    batch: StaticP2PBatch | None = None,
) -> torch.Tensor:
    group = _resolve_process_group(process_group)
    global_src = _peer_global_rank(group, src)
    shape = tuple(int(value) for value in expected_shape)
    key = _static_descriptor_key(src, sequence, 1, group)
    signature = (int(shape_generation), shape, reference.dtype)
    cached = _MPS_STATIC_DESCRIPTOR_CACHE.get(key)
    if cached != signature:
        if batch is not None:
            batch.flush()
        if cached is not None:
            _MPS_P2P_STATS["descriptor_cache_invalidations"] += 1
        _MPS_P2P_STATS["descriptor_cache_misses"] += 1
        descriptor = torch.empty(
            (len(shape) + 1,), dtype=torch.int64, device=reference.device
        )
        _run_batched_p2p(
            [dist.P2POp(dist.irecv, descriptor, global_src, group)],
            reference.device,
            diagnostic=(
                f"direction=static_receive_cold_descriptor,peer={src},"
                f"sequence={sequence},"
                f"generation={shape_generation},expected_shape={shape}"
            ),
            **_p2p_group_kwargs(group),
        )
        values = tuple(int(value) for value in descriptor.detach().cpu().tolist())
        actual_sequence = values[0]
        actual_shape = tuple(values[1:])
        if any(dimension < 0 for dimension in actual_shape):
            raise RuntimeError(
                f"MPS static P2P descriptor from peer {src} contains a negative "
                f"dimension: {actual_shape}"
            )
        flat = torch.empty(
            int(math.prod(actual_shape)),
            dtype=reference.dtype,
            device=reference.device,
        )
        _run_batched_p2p(
            [dist.P2POp(dist.irecv, flat, global_src, group)],
            reference.device,
            diagnostic=(
                f"direction=static_receive_cold_payload,peer={src},"
                f"sequence={sequence},actual_sequence={actual_sequence},"
                f"actual_shape={actual_shape}"
            ),
            **_p2p_group_kwargs(group),
        )
        if actual_sequence != int(sequence) or actual_shape != shape:
            raise RuntimeError(
                f"MPS static P2P descriptor mismatch from peer {src}: expected "
                f"sequence {sequence} and shape {shape}, received sequence "
                f"{actual_sequence} and shape {actual_shape}; payload drained before failure"
            )
        _MPS_STATIC_DESCRIPTOR_CACHE[key] = signature
        return flat.reshape(shape)
    _MPS_P2P_STATS["descriptor_cache_hits"] += 1
    flat = torch.empty(math.prod(shape), dtype=reference.dtype, device=reference.device)
    _MPS_P2P_STATS["static_payload_message_count"] += 1
    operation = dist.P2POp(dist.irecv, flat, global_src, group)
    diagnostic = f"direction=static_receive,peer={src},sequence={sequence},generation={shape_generation}"
    if batch is None:
        _run_batched_p2p(
            [operation],
            reference.device,
            diagnostic=diagnostic,
            **_p2p_group_kwargs(group),
        )
    else:
        batch.append(operation, reference.device, group, diagnostic)
    return flat.reshape(shape)


def _send_tensor_batch_p2p(
    tensors: Sequence[torch.Tensor],
    *,
    dst: int,
    sequences: Sequence[int],
    process_group: object | None = None,
) -> None:
    """Send compatible tensors as one descriptor and one packed payload."""
    group = _resolve_process_group(process_group)
    global_dst = _peer_global_rank(group, dst)
    values = tuple(tensor.contiguous() for tensor in tensors)
    if not values or len(values) != len(sequences):
        raise ValueError("MPS tensor batch requires matching non-empty sequences")
    device, dtype = values[0].device, values[0].dtype
    if any(value.device != device or value.dtype != dtype for value in values):
        raise ValueError("MPS tensor batch requires one device and dtype")
    max_ndim = max(value.ndim for value in values)
    descriptor_values = [len(values), max_ndim]
    for sequence, value in zip(sequences, values, strict=True):
        descriptor_values.extend((int(sequence), value.ndim, *value.shape))
        descriptor_values.extend((-1,) * (max_ndim - value.ndim))
    descriptor = torch.tensor(descriptor_values, dtype=torch.int64, device=device)
    _MPS_P2P_STATS["descriptor_message_count"] += 1
    elements = sum(value.numel() for value in values)
    payload = _pooled_p2p_buffer(device=device, dtype=dtype, elements=elements)
    offset = 0
    for value in values:
        count = value.numel()
        payload[offset : offset + count].copy_(value.reshape(-1))
        offset += count
    _MPS_P2P_STATS["logical_tensor_count"] += len(values)
    _MPS_P2P_STATS["logical_payload_bytes"] += payload.numel() * payload.element_size()
    _run_batched_p2p(
        [
            dist.P2POp(dist.isend, descriptor, global_dst, group),
            dist.P2POp(dist.isend, payload, global_dst, group),
        ],
        device,
        diagnostic=f"direction=batch_send,peer={dst},sequences={tuple(sequences)}",
        **_p2p_group_kwargs(group),
    )


def _recv_tensor_batch_p2p(
    *,
    src: int,
    references: Sequence[torch.Tensor],
    sequences: Sequence[int],
    validate_shapes: bool = True,
    process_group: object | None = None,
) -> tuple[torch.Tensor, ...]:
    """Receive a packed tensor batch and fail after draining on mismatch."""
    group = _resolve_process_group(process_group)
    global_src = _peer_global_rank(group, src)
    refs = tuple(references)
    if not refs or len(refs) != len(sequences):
        raise ValueError("MPS tensor batch requires matching non-empty sequences")
    device, dtype = refs[0].device, refs[0].dtype
    if any(value.device != device or value.dtype != dtype for value in refs):
        raise ValueError("MPS tensor batch requires one device and dtype")
    max_ndim = max(value.ndim for value in refs)
    descriptor = torch.empty(
        2 + len(refs) * (2 + max_ndim), dtype=torch.int64, device=device
    )
    _run_batched_p2p(
        [dist.P2POp(dist.irecv, descriptor, global_src, group)],
        device,
        diagnostic=f"direction=batch_receive_descriptor,peer={src}",
        **_p2p_group_kwargs(group),
    )
    data = tuple(int(value) for value in descriptor.detach().cpu().tolist())
    count, actual_max_ndim = data[:2]
    mismatch = count != len(refs) or actual_max_ndim != max_ndim
    shapes = []
    actual_sequences = []
    cursor = 2
    for _ in refs:
        actual_sequence, ndim = data[cursor : cursor + 2]
        cursor += 2
        shape = tuple(data[cursor : cursor + max_ndim][:ndim])
        cursor += max_ndim
        actual_sequences.append(actual_sequence)
        shapes.append(shape)
    mismatch = mismatch or tuple(actual_sequences) != tuple(int(v) for v in sequences)
    if validate_shapes:
        mismatch = mismatch or tuple(shapes) != tuple(
            tuple(value.shape) for value in refs
        )
    elements = sum(int(math.prod(shape)) for shape in shapes)
    pooled = _pooled_p2p_buffer(device=device, dtype=dtype, elements=elements)
    _run_batched_p2p(
        [dist.P2POp(dist.irecv, pooled, global_src, group)],
        device,
        diagnostic=f"direction=batch_receive_payload,peer={src},sequences={tuple(sequences)}",
        **_p2p_group_kwargs(group),
    )
    outputs = []
    offset = 0
    for shape in shapes:
        size = int(math.prod(shape))
        outputs.append(pooled[offset : offset + size].reshape(shape).clone())
        offset += size
    if mismatch:
        raise RuntimeError(
            f"MPS P2P batch mismatch from peer {src}: expected sequences "
            f"{tuple(sequences)}, received {tuple(actual_sequences)}; payload drained before failure"
        )
    return tuple(outputs)


def _send_tensor_async_p2p(
    tensor: torch.Tensor,
    *,
    dst: int,
    process_group: object | None = None,
) -> None:
    """Send a tensor shape and payload with asynchronous P2P calls."""

    tensor = tensor.contiguous()
    group = _resolve_process_group(process_group)
    global_dst = _peer_global_rank(group, dst)
    shape = torch.tensor(tuple(tensor.shape), dtype=torch.int64, device=tensor.device)
    if group is None:
        requests = [
            dist.isend(shape, dst=global_dst),
            dist.isend(tensor.reshape(-1), dst=global_dst),
        ]
    else:
        requests = [
            dist.isend(shape, dst=global_dst, group=group),
            dist.isend(tensor.reshape(-1), dst=global_dst, group=group),
        ]
    for request in requests:
        if request is None:
            raise RuntimeError(
                f"MPS asynchronous send returned no request for peer {dst}"
            )
        request.wait()


def _recv_tensor_async_p2p(
    *,
    src: int,
    reference: torch.Tensor,
    process_group: object | None = None,
) -> torch.Tensor:
    """Receive an asynchronous tensor using a reference dtype and device."""

    group = _resolve_process_group(process_group)
    global_src = _peer_global_rank(group, src)
    shape = torch.empty((reference.ndim,), dtype=torch.int64, device=reference.device)
    shape_request = (
        dist.irecv(shape, src=global_src)
        if group is None
        else dist.irecv(shape, src=global_src, group=group)
    )
    if shape_request is None:
        raise RuntimeError(
            f"MPS asynchronous shape receive returned no request for peer {src}"
        )
    shape_request.wait()
    shape_tuple = tuple(int(value) for value in shape.detach().cpu().tolist())
    flat = torch.empty(
        int(torch.prod(shape).detach().cpu().item()),
        dtype=reference.dtype,
        device=reference.device,
    )
    payload_request = (
        dist.irecv(flat, src=global_src)
        if group is None
        else dist.irecv(flat, src=global_src, group=group)
    )
    if payload_request is None:
        raise RuntimeError(
            f"MPS asynchronous payload receive returned no request for peer {src}"
        )
    payload_request.wait()
    return flat.reshape(shape_tuple)


__all__ = (
    "clear_mps_static_descriptor_cache",
    "mps_p2p_stats",
    "mps_static_descriptor_cache_entries",
    "reset_mps_p2p_stats",
    "warmup_mps_neighbor_communicators",
)
