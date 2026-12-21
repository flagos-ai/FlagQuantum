"""State-owning P2P transport for distributed MPS execution."""

from __future__ import annotations

import datetime
import math
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch
import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.runtime._env import env_positive_float


def _p2p_timeout() -> datetime.timedelta:
    seconds = env_positive_float("FLAGQUANTUM_MPS_P2P_TIMEOUT_SECONDS", 120.0)
    return datetime.timedelta(seconds=seconds)


def _p2p_state() -> str:
    if not dist.is_initialized():
        return "process_group=uninitialized"
    return (
        f"process_group=initialized,backend={dist.get_backend()},"
        f"rank={dist.get_rank()},world_size={dist.get_world_size()}"
    )


class _LocalExchange(NamedTuple):
    """Diagnostic replacement for single, stream-ordered peer transfers.

    Both endpoints must agree on the global peer set for each link. Submit
    must enqueue the transfer on the current stream before returning. Finish
    must drain all device work and raise on failure, including a peer timeout.
    """

    peers: frozenset[int]
    submit: Callable[[torch.Tensor, int, bool], None]
    finish: Callable[[], None]
    receive_stream: torch.cuda.Stream | None = None
    remote_peers: frozenset[int] = frozenset()


_LOCAL_EXCHANGE: ContextVar[_LocalExchange | None] = ContextVar(
    "mps_local_exchange", default=None
)


_DIRECT_P2P: ContextVar[bool] = ContextVar("mps_direct_p2p", default=False)
_DEFER_SENDS: ContextVar[bool] = ContextVar("mps_defer_sends", default=False)
# Retain the actual contiguous send buffer until the bounded drain.
_Pending = list[tuple[dist.Work, str, torch.Tensor | None]]
_STREAM_REQUESTS: ContextVar[_Pending | None] = ContextVar(
    "mps_stream_requests", default=None
)


def _finish_stream_requests(pending: _Pending) -> None:
    """Observe errors before returning a forward result or recycling a batch."""
    if not pending:
        return
    started = time.perf_counter()
    timeout = _p2p_timeout()
    batch = pending.copy()
    pending.clear()
    try:
        for request, _, source in batch:
            if source is not None:
                request.block_current_stream()
        for request, diagnostic, _ in batch:
            try:
                if request.wait(timeout=timeout) is False:
                    raise TimeoutError("incomplete transfer")
            except Exception as exc:
                raise RuntimeError(
                    f"MPS stream P2P failed: {diagnostic}; {_p2p_state()}"
                ) from exc
    finally:
        _MPS_P2P_STATS["host_wait_seconds"] += time.perf_counter() - started


@contextmanager
def stream_ordered_mps_p2p(
    *,
    direct: bool = False,
    defer_sends: bool = False,
    local_exchange: _LocalExchange | None = None,
) -> Iterator[None]:
    """Enqueue planned NCCL dependencies, then verify all work before exit.

    All peers must agree on direct mode. This uses single-operation
    isend/irecv for planned transfers on the default group, retaining
    the same stream joins and bounded error drain.
    With defer_sends, immutable gate payloads can remain in flight while
    independent work proceeds. Receive dependencies are unchanged.
    Configure the NCCL process group timeout when creating the group. The
    watchdog covers stalls before Python reaches the explicit bounded drain.
    """
    if dist.get_backend() != "nccl" or not hasattr(dist.Work, "block_current_stream"):
        raise RuntimeError(
            "Stream ordering requires NCCL with Work.block_current_stream"
        )
    if local_exchange is not None and (
        direct or defer_sends or torch.is_grad_enabled()
    ):
        raise RuntimeError(
            "Local exchange requires no-grad batched P2P without deferred sends"
        )
    pending: _Pending = []
    exchange_token = _LOCAL_EXCHANGE.set(local_exchange)
    token = _STREAM_REQUESTS.set(pending)
    direct_token = _DIRECT_P2P.set(direct)
    defer_token = _DEFER_SENDS.set(defer_sends)
    try:
        yield
    finally:
        _LOCAL_EXCHANGE.reset(exchange_token)
        _DEFER_SENDS.reset(defer_token)
        _DIRECT_P2P.reset(direct_token)
        _STREAM_REQUESTS.reset(token)
        try:
            _finish_stream_requests(pending)
        finally:
            if local_exchange is not None:
                local_exchange.finish()


def _overlap_local_receive(
    exchange: _LocalExchange,
    tensor: torch.Tensor,
    peer: int,
    work: Callable[[], object],
) -> None:
    """Join the peer stream before either the payload or window can be reused."""
    stream = exchange.receive_stream
    if stream is None or stream.device != tensor.device:
        raise RuntimeError("Local overlap requires a matching receive stream")
    producer = torch.cuda.current_stream(tensor.device)
    if stream == producer:
        raise RuntimeError("Local overlap requires a separate receive stream")
    stream.wait_stream(producer)
    try:
        with torch.cuda.stream(stream):
            exchange.submit(tensor, peer, True)
        started = time.perf_counter()
        try:
            work()
        finally:
            _MPS_P2P_STATS["overlap_work_seconds"] += time.perf_counter() - started
    finally:
        producer.wait_stream(stream)


def _enqueue_planned(
    operations: list[dist.P2POp],
    diagnostic: str,
    overlap_work: Callable[[], object] | None = None,
    *,
    gate_source: torch.Tensor | None = None,
) -> bool:
    pending = _STREAM_REQUESTS.get()
    if pending is None:
        return False
    local = _LOCAL_EXCHANGE.get()
    if local is not None:
        if len(operations) != 1:
            raise RuntimeError("Local exchange requires one planned operation")
        op = operations[0]
        if op.peer in local.peers:
            scope = "remote" if op.peer in local.remote_peers else "local"
            if op.op not in (dist.isend, dist.irecv):
                raise RuntimeError("Unsupported local exchange operation")
            if overlap_work is None:
                local.submit(op.tensor, op.peer, op.op == dist.irecv)
            else:
                if op.op != dist.irecv:
                    raise RuntimeError("Local overlap requires a receive")
                _overlap_local_receive(local, op.tensor, op.peer, overlap_work)
                _MPS_P2P_STATS[f"{scope}_overlap_count"] += 1
            _MPS_P2P_STATS["physical_message_count"] += 1
            _MPS_P2P_STATS["stream_ordered_count"] += 1
            _MPS_P2P_STATS[f"{scope}_exchange_count"] += 1
            _MPS_P2P_STATS[f"{scope}_exchange_bytes"] += (
                op.tensor.numel() * op.tensor.element_size()
            )
            return True
    requests = dist.batch_isend_irecv(operations)
    _join_planned(
        pending, requests, len(operations), diagnostic, overlap_work, gate_source
    )
    return True


def _enqueue_direct(
    tensor: torch.Tensor,
    peer: int,
    diagnostic: str,
    *,
    receive: bool,
    gate_send: bool = False,
    overlap_work: Callable[[], object] | None = None,
) -> None:
    """Skip constructing a P2POp for one planned default-group transfer."""
    pending = _STREAM_REQUESTS.get()
    if pending is None:
        raise RuntimeError("Direct MPS transfer outside stream-ordered execution")
    request = dist.irecv(tensor, src=peer) if receive else dist.isend(tensor, dst=peer)
    if request is None:
        raise RuntimeError(f"Missing MPS P2P request: {diagnostic}")
    _MPS_P2P_STATS["direct_message_count"] += 1
    _join_planned(
        pending,
        (request,),
        1,
        diagnostic,
        overlap_work,
        tensor if gate_send and not receive else None,
    )


def _join_planned(
    pending: _Pending,
    requests: Sequence[dist.Work],
    count: int,
    diagnostic: str,
    overlap_work: Callable[[], object] | None,
    gate_source: torch.Tensor | None,
) -> None:
    # NCCL records the producer stream at submission. Delay the consumer
    # dependency until disjoint work has been submitted on that stream.
    _MPS_P2P_STATS["physical_message_count"] += count
    _MPS_P2P_STATS["stream_ordered_count"] += count
    retained = gate_source if _DEFER_SENDS.get() else None
    if retained is not None:
        _MPS_P2P_STATS["deferred_send_count"] += count
    for request in requests:
        pending.append((request, diagnostic, retained))
    try:
        if overlap_work is not None:
            started = time.perf_counter()
            try:
                overlap_work()
            finally:
                _MPS_P2P_STATS["overlap_work_seconds"] += time.perf_counter() - started
    finally:
        if retained is None:
            for request in requests:
                request.block_current_stream()
    if len(pending) >= 64:
        _finish_stream_requests(pending)


def _wait_batched_p2p(
    operations: list[dist.P2POp],
    *,
    diagnostic: str,
    overlap_work: Callable[[], object] | None = None,
) -> None:
    timeout = _p2p_timeout()
    started = time.perf_counter()
    _MPS_P2P_STATS["physical_message_count"] += len(operations)
    requests = dist.batch_isend_irecv(operations)
    error = None
    if overlap_work is not None:
        work_start = time.perf_counter()
        try:
            overlap_work()
        except Exception as exc:
            # Finish receiving the payload even if independent local work fails.
            error = exc
        duration = time.perf_counter() - work_start
        _MPS_P2P_STATS["overlap_work_seconds"] += duration
        started += duration
    for request in requests:
        try:
            completed = request.wait(timeout=timeout)
        except Exception as exc:
            raise RuntimeError(
                f"MPS P2P failed: {diagnostic}; {_p2p_state()}; "
                f"timeout_seconds={timeout.total_seconds():g}; cause={exc}"
            ) from exc
        if completed is False:
            raise RuntimeError(
                f"MPS P2P timeout: {diagnostic}; {_p2p_state()}; "
                f"timeout_seconds={timeout.total_seconds():g}"
            )
    _MPS_P2P_STATS["host_wait_seconds"] += time.perf_counter() - started
    if error is not None:
        raise error


_MPS_P2P_STREAMS: dict[tuple[str, int | None], torch.cuda.Stream] = {}
_WARMED_MPS_NEIGHBORS: set[tuple[int, int, int, str]] = set()
_MPS_P2P_BUFFER_POOL: dict[tuple[str, int | None, torch.dtype, int], torch.Tensor] = {}
_MPS_STATIC_DESCRIPTOR_CACHE: dict[
    tuple[int, int, int], tuple[int, tuple[int, ...], torch.dtype]
] = {}
_FORWARD_SENDS: dict[int, tuple[int, int]] = {}
_MPS_P2P_STATS: dict[str, float | int] = {
    "deferred_send_count": 0,
    "direct_message_count": 0,
    "local_exchange_count": 0,
    "remote_exchange_count": 0,
    "local_overlap_count": 0,
    "remote_overlap_count": 0,
    "local_exchange_bytes": 0,
    "remote_exchange_bytes": 0,
    "physical_message_count": 0,
    "stream_ordered_count": 0,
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
    _FORWARD_SENDS.clear()
    for key in tuple(_MPS_P2P_STATS):
        _MPS_P2P_STATS[key] = 0.0 if "seconds" in key else 0


def forward_sends_by_peer() -> dict[int, tuple[int, int]]:
    """Return dynamic tensor sends and payload bytes by destination."""
    return _FORWARD_SENDS.copy()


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
    operations: list[dist.P2POp], device: torch.device, *, diagnostic: str
) -> None:
    if device.type != "cuda":
        _wait_batched_p2p(operations, diagnostic=diagnostic)
        return
    key = (device.type, device.index)
    stream = _MPS_P2P_STREAMS.get(key)
    if stream is None:
        stream = get_platform_runtime(device.type).stream(device)
        _MPS_P2P_STREAMS[key] = stream
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        _wait_batched_p2p(operations, diagnostic=diagnostic)
    current.wait_stream(stream)


def _run_batched_p2p_with_overlap(
    operations: list[dist.P2POp],
    device: torch.device,
    *,
    diagnostic: str,
    overlap_work: Callable[[], object],
) -> None:
    """Launch CUDA P2P, execute independent local work, then join explicitly."""
    if device.type != "cuda":
        _wait_batched_p2p(operations, diagnostic=diagnostic)
        started = time.perf_counter()
        overlap_work()
        _MPS_P2P_STATS["overlap_work_seconds"] += time.perf_counter() - started
        return
    timeout = _p2p_timeout()
    key = (device.type, device.index)
    stream = _MPS_P2P_STREAMS.get(key)
    if stream is None:
        stream = get_platform_runtime(device.type).stream(device)
        _MPS_P2P_STREAMS[key] = stream
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        _MPS_P2P_STATS["physical_message_count"] += len(operations)
        requests = dist.batch_isend_irecv(operations)
    work_started = time.perf_counter()
    try:
        overlap_work()
    finally:
        _MPS_P2P_STATS["overlap_work_seconds"] += time.perf_counter() - work_started
        wait_started = time.perf_counter()
        try:
            for request in requests:
                try:
                    completed = request.wait(timeout=timeout)
                except Exception as exc:
                    raise RuntimeError(
                        f"MPS P2P failed: {diagnostic}; {_p2p_state()}; cause={exc}"
                    ) from exc
                if completed is False:
                    raise RuntimeError(f"MPS P2P timeout: {diagnostic}; {_p2p_state()}")
        finally:
            current.wait_stream(stream)
            _MPS_P2P_STATS["host_wait_seconds"] += time.perf_counter() - wait_started


def warmup_mps_neighbor_communicators(device: torch.device) -> float:
    """Collectively initialize every adjacent-rank P2P route before timing."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return 0.0
    rank, world = dist.get_rank(), dist.get_world_size()
    group = dist.distributed_c10d._get_default_group()
    key = (id(group), world, rank, str(device))
    if key in _WARMED_MPS_NEIGHBORS:
        return 0.0
    started = time.perf_counter()
    operations: list[dist.P2POp] = []
    buffers: list[torch.Tensor] = []
    for peer in (rank - 1, rank + 1):
        if not 0 <= peer < world:
            continue
        send = torch.tensor([rank], dtype=torch.int64, device=device)
        recv = torch.empty_like(send)
        tag = 9_400_000 + min(rank, peer)
        buffers.extend((send, recv))
        operations.extend(
            (
                dist.P2POp(dist.isend, send, peer, group, tag),
                dist.P2POp(dist.irecv, recv, peer, group, tag),
            )
        )
    _run_batched_p2p(
        operations,
        device,
        diagnostic=f"phase=communicator_warmup,peers={tuple((rank - 1, rank + 1))}",
    )
    if device.type == "cuda":
        get_platform_runtime(device.type).synchronize(device)
    _WARMED_MPS_NEIGHBORS.add(key)
    return time.perf_counter() - started


def _send_tensor_p2p(
    tensor: torch.Tensor,
    *,
    dst: int,
    sequence: int | None = None,
    planned: tuple[int, ...] | None = None,
    gate_send: bool = False,
) -> None:
    if planned is not None and tuple(tensor.shape) != planned:
        raise RuntimeError(
            f"MPS planned send to {dst} expected {planned}, got {tuple(tensor.shape)}"
        )
    tensor = tensor.contiguous()
    count, size = _FORWARD_SENDS.get(dst, (0, 0))
    _FORWARD_SENDS[dst] = (count + 1, size + tensor.numel() * tensor.element_size())
    _MPS_P2P_STATS["logical_tensor_count"] += 1
    _MPS_P2P_STATS["logical_payload_bytes"] += tensor.numel() * tensor.element_size()
    if planned is not None:
        _MPS_P2P_STATS["static_payload_message_count"] += 1
        diagnostic = f"direction=planned_send,peer={dst},shape={planned}"
        if tensor.is_cuda and _DIRECT_P2P.get():
            _enqueue_direct(
                tensor.reshape(-1), dst, diagnostic, receive=False, gate_send=gate_send
            )
            return
        operations = [dist.P2POp(dist.isend, tensor.reshape(-1), dst)]
        if tensor.device.type != "cuda" or not _enqueue_planned(
            operations, diagnostic, gate_source=tensor if gate_send else None
        ):
            _run_batched_p2p(operations, tensor.device, diagnostic=diagnostic)
        return
    descriptor = torch.tensor(
        ((-1 if sequence is None else int(sequence)), *tuple(tensor.shape)),
        dtype=torch.int64,
        device=tensor.device,
    )
    _MPS_P2P_STATS["descriptor_message_count"] += 1
    _run_batched_p2p(
        [
            dist.P2POp(dist.isend, descriptor, dst),
            dist.P2POp(dist.isend, tensor.reshape(-1), dst),
        ],
        tensor.device,
        diagnostic=(
            f"direction=send,peer={dst},sequence={sequence},"
            f"tensor_shape={tuple(tensor.shape)}"
        ),
    )


def _recv_tensor_p2p(
    *,
    src: int,
    reference: torch.Tensor,
    sequence: int | None = None,
    overlap_work: Callable[[], object] | None = None,
    planned: tuple[int, ...] | None = None,
) -> torch.Tensor:
    if planned is not None:
        flat = reference.new_empty(math.prod(planned))
        diagnostic = f"direction=planned_receive,peer={src},shape={planned}"
        if reference.is_cuda and _DIRECT_P2P.get():
            _enqueue_direct(
                flat, src, diagnostic, receive=True, overlap_work=overlap_work
            )
            return flat.reshape(planned)
        operations = [dist.P2POp(dist.irecv, flat, src)]
        if reference.device.type == "cuda" and _enqueue_planned(
            operations, diagnostic, overlap_work
        ):
            return flat.reshape(planned)
        if overlap_work is None:
            _run_batched_p2p(operations, reference.device, diagnostic=diagnostic)
        elif reference.device.type == "cpu":
            _wait_batched_p2p(
                operations, diagnostic=diagnostic, overlap_work=overlap_work
            )
        else:
            _run_batched_p2p_with_overlap(
                operations,
                reference.device,
                diagnostic=diagnostic,
                overlap_work=overlap_work,
            )
        return flat.reshape(planned)
    descriptor = torch.empty(
        (reference.ndim + 1,), dtype=torch.int64, device=reference.device
    )
    operations = [dist.P2POp(dist.irecv, descriptor, src)]
    diagnostic = (
        f"direction=receive_descriptor,peer={src},sequence={sequence},"
        f"tensor_shape={tuple(reference.shape)}"
    )
    work_error: Exception | None = None
    if overlap_work is None:
        _run_batched_p2p(operations, reference.device, diagnostic=diagnostic)
    else:

        def prepare() -> None:
            nonlocal work_error
            try:
                overlap_work()
            except Exception as exc:
                # Drain the outstanding peer payload before propagating local failure.
                work_error = exc

        _run_batched_p2p_with_overlap(
            operations, reference.device, diagnostic=diagnostic, overlap_work=prepare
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
        [dist.P2POp(dist.irecv, flat, src)],
        reference.device,
        diagnostic=(
            f"direction=receive_payload,peer={src},sequence={sequence},"
            f"actual_sequence={actual_sequence},tensor_shape={shape_tuple}"
        ),
    )
    if work_error is not None:
        raise work_error
    if sequence_mismatch:
        raise RuntimeError(
            f"MPS P2P sequence mismatch from peer {src}: expected {sequence}, "
            f"received {actual_sequence}; payload drained before failure"
        )
    return flat.reshape(shape_tuple)


def _static_descriptor_key(
    peer: int, sequence: int, direction: int
) -> tuple[int, int, int]:
    return (int(peer), int(sequence), int(direction))


def _send_tensor_static_p2p(
    tensor: torch.Tensor,
    *,
    dst: int,
    sequence: int,
    expected_shape: Sequence[int],
    shape_generation: int,
) -> None:
    """Send payload-only after one descriptor validation for a shape generation."""
    shape = tuple(int(value) for value in expected_shape)
    if tuple(tensor.shape) != shape:
        raise RuntimeError(
            f"MPS static P2P shape mismatch before send: expected {shape}, received {tuple(tensor.shape)}"
        )
    key = _static_descriptor_key(dst, sequence, 0)
    signature = (int(shape_generation), shape, tensor.dtype)
    cached = _MPS_STATIC_DESCRIPTOR_CACHE.get(key)
    if cached != signature:
        if cached is not None:
            _MPS_P2P_STATS["descriptor_cache_invalidations"] += 1
        _MPS_P2P_STATS["descriptor_cache_misses"] += 1
        _send_tensor_p2p(tensor, dst=dst, sequence=sequence)
        _MPS_STATIC_DESCRIPTOR_CACHE[key] = signature
        return
    _MPS_P2P_STATS["descriptor_cache_hits"] += 1
    _MPS_P2P_STATS["logical_tensor_count"] += 1
    _MPS_P2P_STATS["logical_payload_bytes"] += tensor.numel() * tensor.element_size()
    _MPS_P2P_STATS["static_payload_message_count"] += 1
    _run_batched_p2p(
        [dist.P2POp(dist.isend, tensor.contiguous().reshape(-1), dst)],
        tensor.device,
        diagnostic=f"direction=static_send,peer={dst},sequence={sequence},generation={shape_generation}",
    )


def _recv_tensor_static_p2p(
    *,
    src: int,
    reference: torch.Tensor,
    sequence: int,
    expected_shape: Sequence[int],
    shape_generation: int,
) -> torch.Tensor:
    shape = tuple(int(value) for value in expected_shape)
    key = _static_descriptor_key(src, sequence, 1)
    signature = (int(shape_generation), shape, reference.dtype)
    cached = _MPS_STATIC_DESCRIPTOR_CACHE.get(key)
    if cached != signature:
        if cached is not None:
            _MPS_P2P_STATS["descriptor_cache_invalidations"] += 1
        _MPS_P2P_STATS["descriptor_cache_misses"] += 1
        descriptor = torch.empty(
            (len(shape) + 1,), dtype=torch.int64, device=reference.device
        )
        _run_batched_p2p(
            [dist.P2POp(dist.irecv, descriptor, src)],
            reference.device,
            diagnostic=(
                f"direction=static_receive_cold_descriptor,peer={src},"
                f"sequence={sequence},"
                f"generation={shape_generation},expected_shape={shape}"
            ),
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
            [dist.P2POp(dist.irecv, flat, src)],
            reference.device,
            diagnostic=(
                f"direction=static_receive_cold_payload,peer={src},"
                f"sequence={sequence},actual_sequence={actual_sequence},"
                f"actual_shape={actual_shape}"
            ),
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
    _run_batched_p2p(
        [dist.P2POp(dist.irecv, flat, src)],
        reference.device,
        diagnostic=f"direction=static_receive,peer={src},sequence={sequence},generation={shape_generation}",
    )
    return flat.reshape(shape)


def _send_tensor_batch_p2p(
    tensors: Sequence[torch.Tensor], *, dst: int, sequences: Sequence[int]
) -> None:
    """Send compatible tensors as one descriptor and one packed payload."""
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
            dist.P2POp(dist.isend, descriptor, dst),
            dist.P2POp(dist.isend, payload, dst),
        ],
        device,
        diagnostic=f"direction=batch_send,peer={dst},sequences={tuple(sequences)}",
    )


def _recv_tensor_batch_p2p(
    *,
    src: int,
    references: Sequence[torch.Tensor],
    sequences: Sequence[int],
    validate_shapes: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Receive a packed tensor batch and fail after draining on mismatch."""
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
        [dist.P2POp(dist.irecv, descriptor, src)],
        device,
        diagnostic=f"direction=batch_receive_descriptor,peer={src}",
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
        [dist.P2POp(dist.irecv, pooled, src)],
        device,
        diagnostic=f"direction=batch_receive_payload,peer={src},sequences={tuple(sequences)}",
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


def _send_tensor_async_p2p(tensor: torch.Tensor, *, dst: int) -> None:
    """Send a tensor shape and payload with asynchronous P2P calls."""

    tensor = tensor.contiguous()
    shape = torch.tensor(tuple(tensor.shape), dtype=torch.int64, device=tensor.device)
    requests = [
        dist.isend(shape, dst=dst),
        dist.isend(tensor.reshape(-1), dst=dst),
    ]
    for request in requests:
        if request is None:
            raise RuntimeError(
                f"MPS asynchronous send returned no request for peer {dst}"
            )
        request.wait()


def _recv_tensor_async_p2p(*, src: int, reference: torch.Tensor) -> torch.Tensor:
    """Receive an asynchronous tensor using a reference dtype and device."""

    shape = torch.empty((reference.ndim,), dtype=torch.int64, device=reference.device)
    shape_request = dist.irecv(shape, src=src)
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
    payload_request = dist.irecv(flat, src=src)
    if payload_request is None:
        raise RuntimeError(
            f"MPS asynchronous payload receive returned no request for peer {src}"
        )
    payload_request.wait()
    return flat.reshape(shape_tuple)


__all__ = (
    "clear_mps_static_descriptor_cache",
    "forward_sends_by_peer",
    "mps_p2p_stats",
    "mps_static_descriptor_cache_entries",
    "reset_mps_p2p_stats",
    "warmup_mps_neighbor_communicators",
)
