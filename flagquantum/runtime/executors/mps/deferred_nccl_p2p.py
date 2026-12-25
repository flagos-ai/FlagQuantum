"""Explicitly enabled deferred-wait NCCL tensor transport for MPS batches."""

from __future__ import annotations

import datetime
import math
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .errors import add_exception_note
from .transport import _p2p_state, _p2p_timeout

DEFERRED_NCCL_TENSOR_PRIMITIVE = "torch.distributed_point_to_point_deferred"

_DEFERRED_NCCL_STREAMS: dict[tuple[str, int | None], torch.cuda.Stream] = {}


@dataclass(frozen=True)
class DeferredNcclTransportStats:
    """Logical tensors and host waits handled by this transport."""

    messages_enqueued: int
    bytes_enqueued: int
    messages_received: int
    bytes_received: int
    messages_drained: int
    drain_count: int
    host_wait_seconds: float


@dataclass(frozen=True)
class _PendingSend:
    diagnostic: str
    descriptor: torch.Tensor
    tensor: torch.Tensor
    payload: torch.Tensor
    requests: tuple[dist.Work, ...]
    byte_length: int


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _comm_stream(device: torch.device) -> torch.cuda.Stream | None:
    if device.type != "cuda":
        return None
    key = (device.type, device.index)
    stream = _DEFERRED_NCCL_STREAMS.get(key)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _DEFERRED_NCCL_STREAMS[key] = stream
    return stream


def _wait_requests(
    requests: tuple[dist.Work, ...],
    *,
    diagnostic: str,
    timeout: datetime.timedelta,
) -> float:
    started = time.perf_counter()
    for request in requests:
        try:
            completed = request.wait(timeout=timeout)
        except Exception as exc:
            raise RuntimeError(
                f"MPS deferred P2P failed: {diagnostic}; {_p2p_state()}; "
                f"timeout_seconds={timeout.total_seconds():g}; "
                f"cause={exc}"
            ) from exc
        if completed is False:
            raise RuntimeError(
                f"MPS deferred P2P timeout: {diagnostic}; {_p2p_state()}; "
                f"timeout_seconds={timeout.total_seconds():g}"
            )
    return time.perf_counter() - started


class DeferredNcclMPSTensorTransport:
    """NCCL transport that returns after enqueueing sends but keeps them alive.

    This transport is deliberately opt-in. Sends are retained until
    :meth:`drain` waits for every matching receive, which preserves tensor
    storage and the FIFO order of descriptor and payload messages. CUDA sends
    wait for the producer stream before launching on one per-device
    communication stream. Receives make the caller's current stream wait for
    the communication stream before returning the received tensor.
    """

    communication_primitive = DEFERRED_NCCL_TENSOR_PRIMITIVE
    supports_pipelined_boundary_batches = True

    def __init__(self, *, timeout_seconds: float | None = None) -> None:
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        self._timeout = (
            _p2p_timeout()
            if timeout_seconds is None
            else datetime.timedelta(seconds=float(timeout_seconds))
        )
        self._pending: list[_PendingSend] = []
        self._failed_pending: list[_PendingSend] = []
        self._failed = False
        self._messages_enqueued = 0
        self._bytes_enqueued = 0
        self._messages_received = 0
        self._bytes_received = 0
        self._messages_drained = 0
        self._drain_count = 0
        self._host_wait_seconds = 0.0

    @property
    def pending_send_count(self) -> int:
        """Number of sends retained until :meth:`drain` waits for completion."""

        return len(self._pending)

    def can_pipeline_boundary_batch(
        self,
        *,
        tensor_bytes: int,
        world_size: int,
        rank: int,
        local_world_size: int | None = None,
        include_cross_host: bool = False,
    ) -> bool:
        """NCCL needs no preallocated slot, only a valid positive size bound."""

        del include_cross_host
        if isinstance(tensor_bytes, bool) or not isinstance(tensor_bytes, int):
            return False
        if tensor_bytes <= 0:
            return False
        if (
            isinstance(world_size, bool)
            or not isinstance(world_size, int)
            or world_size <= 1
        ):
            return False
        if (
            local_world_size is not None
            and (
                isinstance(local_world_size, bool)
                or not isinstance(local_world_size, int)
                or local_world_size <= 0
                or local_world_size > world_size
                or world_size % local_world_size != 0
            )
        ):
            return False
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 0 <= rank < world_size
        ):
            return False
        return True

    def stats(self) -> DeferredNcclTransportStats:
        """Return logical message counters for this transport instance."""

        return DeferredNcclTransportStats(
            messages_enqueued=self._messages_enqueued,
            bytes_enqueued=self._bytes_enqueued,
            messages_received=self._messages_received,
            bytes_received=self._bytes_received,
            messages_drained=self._messages_drained,
            drain_count=self._drain_count,
            host_wait_seconds=self._host_wait_seconds,
        )

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        """Enqueue one descriptor and payload without waiting for the peer."""

        self._require_operational("send")
        if (
            isinstance(dst, bool)
            or not isinstance(dst, int)
            or dst < 0
        ):
            self._fail("send destination must be a non-negative rank")
            raise ValueError("send destination must be a non-negative rank")
        contiguous = tensor.contiguous()
        descriptor = torch.tensor(
            (-1, *tuple(contiguous.shape)),
            dtype=torch.int64,
            device=contiguous.device,
        )
        payload = contiguous.reshape(-1)
        byte_length = _tensor_bytes(contiguous)
        diagnostic = (
            f"direction=send,peer={dst},tensor_shape={tuple(contiguous.shape)},"
            f"tensor_dtype={contiguous.dtype}"
        )
        stream = _comm_stream(contiguous.device)
        try:
            if stream is not None:
                producer = torch.cuda.current_stream(contiguous.device)
                stream.wait_stream(producer)
                with torch.cuda.stream(stream):
                    requests = tuple(
                        dist.batch_isend_irecv(
                            [
                                dist.P2POp(dist.isend, descriptor, dst),
                                dist.P2POp(dist.isend, payload, dst),
                            ]
                        )
                    )
            else:
                requests = tuple(
                    dist.batch_isend_irecv(
                        [
                            dist.P2POp(dist.isend, descriptor, dst),
                            dist.P2POp(dist.isend, payload, dst),
                        ]
                    )
                )
        except Exception as exc:
            self._fail(f"could not enqueue send to rank {dst}: {exc}")
            raise RuntimeError(
                f"MPS deferred P2P send enqueue failed: {diagnostic}; {_p2p_state()}"
            ) from exc
        if len(requests) != 2:
            self._failed_pending.append(
                _PendingSend(
                    diagnostic=diagnostic,
                    descriptor=descriptor,
                    tensor=contiguous,
                    payload=payload,
                    requests=requests,
                    byte_length=byte_length,
                )
            )
            self._fail("send enqueue must return two work handles")
            raise RuntimeError(
                f"MPS deferred P2P send returned {len(requests)} work handles, expected 2"
            )
        self._pending.append(
            _PendingSend(
                diagnostic=diagnostic,
                descriptor=descriptor,
                tensor=contiguous,
                payload=payload,
                requests=requests,
                byte_length=byte_length,
            )
        )
        self._messages_enqueued += 1
        self._bytes_enqueued += byte_length

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        """Receive one ordered descriptor and payload from ``src``."""

        self._require_operational("receive")
        if (
            isinstance(src, bool)
            or not isinstance(src, int)
            or src < 0
        ):
            self._fail("receive source must be a non-negative rank")
            raise ValueError("receive source must be a non-negative rank")
        descriptor = torch.empty(
            (reference.ndim + 1,),
            dtype=torch.int64,
            device=reference.device,
        )
        stream = _comm_stream(reference.device)
        descriptor_diagnostic = (
            f"direction=receive_descriptor,peer={src},reference_shape="
            f"{tuple(reference.shape)},tensor_dtype={reference.dtype}"
        )
        descriptor_requests = self._enqueue_receive(
            descriptor,
            src=src,
            stream=stream,
            diagnostic=descriptor_diagnostic,
        )
        self._wait_and_join(
            descriptor_requests,
            device=reference.device,
            stream=stream,
            diagnostic=descriptor_diagnostic,
        )
        try:
            values = descriptor.detach().cpu().tolist()
        except Exception as exc:
            self._fail(f"could not read descriptor from rank {src}: {exc}")
            raise RuntimeError(
                f"MPS deferred P2P descriptor read failed: {descriptor_diagnostic}; "
                f"{_p2p_state()}"
            ) from exc
        if not values or int(values[0]) != -1:
            self._fail("received descriptor has an invalid sequence marker")
            raise RuntimeError("received descriptor has an invalid sequence marker")
        shape = tuple(int(value) for value in values[1:])
        elements = math.prod(shape)
        if elements < 0 or any(value < 0 for value in shape):
            self._fail("received descriptor contains a negative dimension")
            raise RuntimeError("received descriptor contains a negative dimension")
        payload = torch.empty(
            elements,
            dtype=reference.dtype,
            device=reference.device,
        )
        payload_diagnostic = (
            f"direction=receive_payload,peer={src},tensor_shape={shape},"
            f"tensor_dtype={reference.dtype}"
        )
        payload_requests = self._enqueue_receive(
            payload,
            src=src,
            stream=stream,
            diagnostic=payload_diagnostic,
        )
        self._wait_and_join(
            payload_requests,
            device=reference.device,
            stream=stream,
            diagnostic=payload_diagnostic,
        )
        self._messages_received += 1
        self._bytes_received += _tensor_bytes(payload)
        return payload.reshape(shape)

    def drain(self) -> None:
        """Wait for every retained send before releasing its descriptor and data."""

        self._require_operational("drain")
        self._drain_count += 1
        errors: list[Exception] = []
        failed: list[_PendingSend] = []
        drained = 0
        pending = self._pending
        self._pending = []
        for item in pending:
            try:
                wait_seconds = _wait_requests(
                    item.requests,
                    diagnostic=item.diagnostic,
                    timeout=self._timeout,
                )
            except Exception as exc:
                errors.append(exc)
                failed.append(item)
                continue
            self._host_wait_seconds += wait_seconds
            drained += 1
        self._messages_drained += drained
        if errors:
            self._failed_pending.extend(failed)
            self._failed = True
            primary = errors[0]
            for index, error in enumerate(errors[1:], start=1):
                add_exception_note(
                    primary,
                    f"deferred NCCL drain failure {index}: "
                    f"{type(error).__name__}: {error}",
                )
            raise primary

    def _enqueue_receive(
        self,
        tensor: torch.Tensor,
        *,
        src: int,
        stream: torch.cuda.Stream | None,
        diagnostic: str,
    ) -> tuple[dist.Work, ...]:
        try:
            if stream is not None:
                with torch.cuda.stream(stream):
                    requests = tuple(
                        dist.batch_isend_irecv(
                            [dist.P2POp(dist.irecv, tensor, src)]
                        )
                    )
            else:
                requests = tuple(
                    dist.batch_isend_irecv(
                        [dist.P2POp(dist.irecv, tensor, src)]
                    )
                )
        except Exception as exc:
            self._fail(f"could not enqueue receive from rank {src}: {exc}")
            raise RuntimeError(
                f"MPS deferred P2P receive enqueue failed: {diagnostic}; "
                f"{_p2p_state()}"
            ) from exc
        if len(requests) != 1:
            self._fail("receive enqueue must return one work handle")
            raise RuntimeError(
                f"MPS deferred P2P receive returned {len(requests)} work handles, expected 1"
            )
        return requests

    def _wait_and_join(
        self,
        requests: tuple[dist.Work, ...],
        *,
        device: torch.device,
        stream: torch.cuda.Stream | None,
        diagnostic: str,
    ) -> None:
        try:
            self._host_wait_seconds += _wait_requests(
                requests,
                diagnostic=diagnostic,
                timeout=self._timeout,
            )
            if stream is not None:
                torch.cuda.current_stream(device).wait_stream(stream)
        except Exception:
            self._failed = True
            raise

    def _fail(self, detail: str) -> None:
        del detail
        self._failed = True

    def _require_operational(self, action: str) -> None:
        if self._failed:
            raise RuntimeError(
                f"cannot {action} MPS tensor after a deferred NCCL transport failure"
            )


__all__ = (
    "DEFERRED_NCCL_TENSOR_PRIMITIVE",
    "DeferredNcclMPSTensorTransport",
    "DeferredNcclTransportStats",
)
