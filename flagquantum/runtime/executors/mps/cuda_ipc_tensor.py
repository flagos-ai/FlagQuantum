"""Tensor metadata and chunking for bounded same-host CUDA IPC exchanges."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.compute.local.pytorch import cuda_current_stream

from .cuda_ipc_exchange import (
    CudaIpcDeadlineError,
    CudaIpcExchange,
    CudaIpcExchangeError,
    CudaIpcExchangeStats,
    CudaIpcProtocolError,
    CudaIpcTensorError,
)
from .errors import add_exception_note

MAX_TENSOR_RANK = 16
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1

_MAGIC = b"FQMPSIPC"
_VERSION = 1
_HEADER = struct.Struct("!8sBBHIIQQQ")

_DTYPE_CODES: dict[torch.dtype, int] = {
    torch.float32: 1,
    torch.float64: 2,
    torch.float16: 3,
    torch.bfloat16: 4,
    torch.complex64: 5,
    torch.complex128: 6,
    torch.int64: 7,
    torch.int32: 8,
    torch.int16: 9,
    torch.int8: 10,
    torch.uint8: 11,
    torch.bool: 12,
}
_CODE_DTYPES: dict[int, torch.dtype] = {
    code: dtype for dtype, code in _DTYPE_CODES.items()
}


@dataclass(frozen=True)
class CudaIpcTensorExchangeStats:
    """Logical tensor counters in addition to physical exchange statistics."""

    logical_messages_sent: int
    logical_messages_received: int
    payload_bytes_sent: int
    payload_bytes_received: int
    chunks_sent: int
    chunks_received: int
    maximum_message_bytes: int


@dataclass
class _MutableTensorStats:
    logical_messages_sent: int = 0
    logical_messages_received: int = 0
    payload_bytes_sent: int = 0
    payload_bytes_received: int = 0
    chunks_sent: int = 0
    chunks_received: int = 0
    maximum_message_bytes: int = 0

    def snapshot(self) -> CudaIpcTensorExchangeStats:
        return CudaIpcTensorExchangeStats(
            logical_messages_sent=self.logical_messages_sent,
            logical_messages_received=self.logical_messages_received,
            payload_bytes_sent=self.payload_bytes_sent,
            payload_bytes_received=self.payload_bytes_received,
            chunks_sent=self.chunks_sent,
            chunks_received=self.chunks_received,
            maximum_message_bytes=self.maximum_message_bytes,
        )


@dataclass(frozen=True)
class _TensorFrame:
    dtype: torch.dtype
    shape: tuple[int, ...]
    total_bytes: int
    chunk_index: int
    chunk_count: int
    chunk_offset: int
    chunk_bytes: int


def _tensor_description(
    tensor: torch.Tensor,
) -> tuple[torch.dtype, tuple[int, ...], int]:
    if not isinstance(tensor, torch.Tensor):
        raise CudaIpcTensorError(
            f"CUDA IPC tensor message requires torch.Tensor, received "
            f"{type(tensor).__name__}"
        )
    dtype = tensor.dtype
    if dtype not in _DTYPE_CODES:
        raise CudaIpcTensorError(f"unsupported CUDA IPC tensor dtype: {dtype}")
    shape = tuple(int(dimension) for dimension in tensor.shape)
    if len(shape) > MAX_TENSOR_RANK:
        raise CudaIpcTensorError(
            "CUDA IPC tensor rank exceeds the configured bound: "
            f"rank={len(shape)}, maximum={MAX_TENSOR_RANK}"
        )
    if any(dimension < 0 or dimension > (1 << 32) - 1 for dimension in shape):
        raise CudaIpcTensorError(
            f"CUDA IPC tensor shape is outside the wire bounds: {shape}"
        )
    byte_length = int(tensor.numel()) * int(tensor.element_size())
    if byte_length <= 0:
        raise CudaIpcTensorError(
            "CUDA IPC tensor messages require a positive payload byte length"
        )
    return dtype, shape, byte_length


def _encode_frame(frame: _TensorFrame) -> bytes:
    dtype_code = _DTYPE_CODES.get(frame.dtype)
    if dtype_code is None:
        raise CudaIpcTensorError(f"unsupported CUDA IPC tensor dtype: {frame.dtype}")
    if frame.chunk_count <= 0 or not 0 <= frame.chunk_index < frame.chunk_count:
        raise CudaIpcProtocolError("CUDA IPC tensor chunk index is outside its range")
    return _HEADER.pack(
        _MAGIC,
        _VERSION,
        dtype_code,
        len(frame.shape),
        frame.chunk_index,
        frame.chunk_count,
        frame.total_bytes,
        frame.chunk_offset,
        frame.chunk_bytes,
    ) + b"".join(struct.pack("!I", dimension) for dimension in frame.shape)


def _decode_frame(metadata: bytes) -> _TensorFrame:
    if not isinstance(metadata, bytes):
        raise CudaIpcProtocolError("CUDA IPC tensor metadata must be bytes")
    if len(metadata) < _HEADER.size:
        raise CudaIpcProtocolError("truncated CUDA IPC tensor metadata")
    (
        magic,
        version,
        dtype_code,
        rank,
        chunk_index,
        chunk_count,
        total_bytes,
        chunk_offset,
        chunk_bytes,
    ) = _HEADER.unpack_from(metadata)
    if magic != _MAGIC:
        raise CudaIpcProtocolError("CUDA IPC tensor metadata has an invalid magic")
    if version != _VERSION:
        raise CudaIpcProtocolError(
            f"unsupported CUDA IPC tensor metadata version: {version}"
        )
    if rank > MAX_TENSOR_RANK:
        raise CudaIpcProtocolError(
            "CUDA IPC tensor metadata rank exceeds the configured bound: "
            f"rank={rank}, maximum={MAX_TENSOR_RANK}"
        )
    expected_bytes = _HEADER.size + rank * 4
    if len(metadata) != expected_bytes:
        raise CudaIpcProtocolError(
            "CUDA IPC tensor metadata has the wrong byte length: "
            f"expected={expected_bytes}, actual={len(metadata)}"
        )
    dtype = _CODE_DTYPES.get(dtype_code)
    if dtype is None:
        raise CudaIpcProtocolError(
            f"CUDA IPC tensor metadata has an unsupported dtype code: {dtype_code}"
        )
    shape = tuple(
        struct.unpack_from("!I", metadata, _HEADER.size + index * 4)[0]
        for index in range(rank)
    )
    element_bytes = torch.empty((), dtype=dtype).element_size()
    shape_elements = math.prod(shape)
    if total_bytes != shape_elements * element_bytes:
        raise CudaIpcProtocolError(
            "CUDA IPC tensor metadata byte length does not match its shape and dtype"
        )
    if (
        total_bytes <= 0
        or chunk_count <= 0
        or chunk_count > total_bytes
        or chunk_count > _UINT32_MAX
    ):
        raise CudaIpcProtocolError(
            "CUDA IPC tensor metadata has invalid payload or chunk counts"
        )
    if not 0 <= chunk_index < chunk_count:
        raise CudaIpcProtocolError("CUDA IPC tensor chunk index is outside its range")
    if chunk_bytes <= 0 or chunk_offset + chunk_bytes > total_bytes:
        raise CudaIpcProtocolError(
            "CUDA IPC tensor chunk lies outside the logical tensor payload"
        )
    return _TensorFrame(
        dtype=dtype,
        shape=shape,
        total_bytes=total_bytes,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
        chunk_offset=chunk_offset,
        chunk_bytes=chunk_bytes,
    )


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).view(torch.uint8)


class CudaIpcTensorTransport:
    """Ordered tensor messages over one :class:`CudaIpcExchange` peer link.

    Each logical tensor is described in control-plane metadata and split into
    exchange-sized chunks. Sends enqueue after the source tensor's PyTorch
    stream, then order the caller's current PyTorch stream after the queued
    copies so the source storage can be consumed or reused safely. Receives
    similarly order the caller's stream after the IPC receive stream. The
    caller must arrange a matching receive on the peer, and the exchange must
    be finished to drain both directions.
    """

    def __init__(
        self,
        exchange: CudaIpcExchange[Any, Any, Any, Any, Any, Any],
        *,
        max_tensor_bytes: int,
    ) -> None:
        if isinstance(max_tensor_bytes, bool) or not isinstance(max_tensor_bytes, int):
            raise ValueError("max_tensor_bytes must be an integer")
        if max_tensor_bytes <= 0:
            raise ValueError("max_tensor_bytes must be positive")
        if max_tensor_bytes > _UINT64_MAX:
            raise ValueError("max_tensor_bytes must fit an unsigned 64-bit integer")
        self._exchange = exchange
        self._max_tensor_bytes = max_tensor_bytes
        self._stats = _MutableTensorStats()
        self._failed = False

    @property
    def max_tensor_bytes(self) -> int:
        """Largest logical tensor payload accepted by this transport."""
        return self._max_tensor_bytes

    @property
    def pipelined_boundary_capacity_bytes(self) -> int:
        """Payload capacity available before a peer must post its receives."""
        return self._exchange.slot_count * self._exchange.slot_bytes

    def stats(self) -> CudaIpcTensorExchangeStats:
        """Return logical and physical chunk counters for this endpoint."""
        return self._stats.snapshot()

    def exchange_stats(self) -> CudaIpcExchangeStats:
        """Return physical protocol and CUDA timing counters for this link."""
        return self._exchange.stats()

    @property
    def stream_signals_enabled(self) -> bool:
        """Whether this link uses CUDA stream memory signals."""
        return self._exchange.stream_signals_enabled

    def drain(self) -> None:
        """Complete this scope while keeping the IPC link reusable."""
        self._require_operational("drain")
        try:
            self._exchange.drain()
        except Exception:
            self._failed = True
            raise

    def finish(self) -> None:
        """Terminate the IPC link after its final transfer scope."""
        self._require_operational("finish")
        try:
            self._exchange.finish()
        except Exception:
            self._failed = True
            raise

    def close(self) -> None:
        """Release the underlying exchange resources."""
        self._exchange.close()

    def send(
        self,
        tensor: torch.Tensor,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Enqueue one tensor as ordered, acknowledgement-protected chunks.

        Non-contiguous, conjugated, and negative-view tensors are normalized
        to the contiguous logical layout on the tensor's current PyTorch
        stream before the IPC send stream is ordered after that work. CUDA
        source allocations are registered with the send stream so the caching
        allocator cannot reuse them before their copies complete. The caller's
        current PyTorch stream is ordered after the queued copies before this
        method returns.
        """
        self._require_operational("send")
        if not isinstance(tensor, torch.Tensor):
            _tensor_description(tensor)
        send_tensor = tensor.resolve_conj().resolve_neg()
        if not send_tensor.is_contiguous():
            send_tensor = send_tensor.contiguous()
        dtype, shape, total_bytes = _tensor_description(send_tensor)
        if total_bytes > self._max_tensor_bytes:
            raise CudaIpcTensorError(
                "CUDA IPC tensor message exceeds the configured bound: "
                f"byte_length={total_bytes}, maximum={self._max_tensor_bytes}"
            )
        chunk_bytes = self._exchange.slot_bytes
        chunk_count = (total_bytes + chunk_bytes - 1) // chunk_bytes
        if chunk_count > _UINT32_MAX:
            raise CudaIpcTensorError(
                "CUDA IPC tensor chunk count exceeds the wire bound: "
                f"chunks={chunk_count}, maximum={_UINT32_MAX}"
            )
        self._order_after_tensor_stream(
            send_tensor,
            self._exchange.send_stream,
            operation="send",
        )
        self._record_stream_use(
            send_tensor,
            self._exchange.send_stream,
            operation="send",
        )
        raw = _byte_view(send_tensor)
        completed_chunks = 0
        try:
            for chunk_index in range(chunk_count):
                chunk_offset = chunk_index * chunk_bytes
                current_bytes = min(chunk_bytes, total_bytes - chunk_offset)
                metadata = _encode_frame(
                    _TensorFrame(
                        dtype=dtype,
                        shape=shape,
                        total_bytes=total_bytes,
                        chunk_index=chunk_index,
                        chunk_count=chunk_count,
                        chunk_offset=chunk_offset,
                        chunk_bytes=current_bytes,
                    )
                )
                chunk = raw[chunk_offset : chunk_offset + current_bytes]
                try:
                    self._exchange.send(
                        chunk,
                        metadata=metadata,
                        timeout_seconds=timeout_seconds,
                    )
                except CudaIpcDeadlineError:
                    if completed_chunks:
                        self._failed = True
                    raise
                except Exception:
                    self._failed = True
                    raise
                completed_chunks += 1
                self._stats.chunks_sent += 1
                self._stats.payload_bytes_sent += current_bytes
            self._stats.logical_messages_sent += 1
            self._stats.maximum_message_bytes = max(
                self._stats.maximum_message_bytes,
                total_bytes,
            )
        finally:
            self._order_current_after_stream(
                send_tensor,
                self._exchange.send_stream,
                operation="send",
            )

    def receive(
        self,
        *,
        device: torch.device | str,
        timeout_seconds: float | None = None,
    ) -> torch.Tensor:
        """Allocate and enqueue one tensor described by incoming IPC metadata.

        The returned tensor is safe to consume on the caller's current PyTorch
        stream. Copies remain asynchronous, and the exchange finish drains them.
        """
        self._require_operational("receive")
        resolved_device = torch.device(device)
        try:
            metadata = self._exchange.incoming_metadata(timeout_seconds=timeout_seconds)
        except CudaIpcDeadlineError:
            raise
        except Exception:
            self._failed = True
            raise
        try:
            first = _decode_frame(metadata)
        except Exception:
            self._failed = True
            raise
        if first.total_bytes > self._max_tensor_bytes:
            self._failed = True
            raise CudaIpcTensorError(
                "incoming CUDA IPC tensor message exceeds the configured bound: "
                f"byte_length={first.total_bytes}, "
                f"maximum={self._max_tensor_bytes}"
            )
        expected_chunk_bytes = min(
            self._exchange.slot_bytes,
            first.total_bytes,
        )
        if (
            first.chunk_index != 0
            or first.chunk_offset != 0
            or first.chunk_bytes != expected_chunk_bytes
        ):
            self._failed = True
            raise CudaIpcProtocolError(
                "CUDA IPC tensor message does not begin with its expected first chunk"
            )
        destination = torch.empty(
            first.shape,
            dtype=first.dtype,
            device=resolved_device,
        )
        self._order_after_tensor_stream(
            destination,
            self._exchange.receive_stream,
            operation="receive",
        )
        self._record_stream_use(
            destination,
            self._exchange.receive_stream,
            operation="receive",
        )
        raw = _byte_view(destination)
        expected_offset = 0
        for chunk_index in range(first.chunk_count):
            if chunk_index != 0:
                try:
                    metadata = self._exchange.incoming_metadata(
                        timeout_seconds=timeout_seconds
                    )
                except CudaIpcDeadlineError:
                    self._failed = True
                    raise
                except Exception:
                    self._failed = True
                    raise
            if chunk_index == 0:
                frame = first
            else:
                try:
                    frame = _decode_frame(metadata)
                except Exception:
                    self._failed = True
                    raise
            expected_bytes = min(
                self._exchange.slot_bytes,
                first.total_bytes - expected_offset,
            )
            if (
                frame.dtype != first.dtype
                or frame.shape != first.shape
                or frame.total_bytes != first.total_bytes
                or frame.chunk_count != first.chunk_count
                or frame.chunk_index != chunk_index
                or frame.chunk_offset != expected_offset
                or frame.chunk_bytes != expected_bytes
            ):
                self._failed = True
                raise CudaIpcProtocolError(
                    "CUDA IPC tensor chunk metadata is inconsistent: "
                    f"chunk={chunk_index}, expected_offset={expected_offset}"
                )
            destination_chunk = raw[expected_offset : expected_offset + expected_bytes]
            try:
                ticket = self._exchange.receive(
                    destination_chunk,
                    expected_metadata=metadata,
                    expected_byte_length=expected_bytes,
                )
                self._exchange.wait_for_enqueue(
                    ticket,
                    timeout_seconds=timeout_seconds,
                )
            except Exception:
                self._failed = True
                raise
            expected_offset += expected_bytes
            self._stats.chunks_received += 1
            self._stats.payload_bytes_received += expected_bytes
        if expected_offset != first.total_bytes:
            self._failed = True
            raise CudaIpcProtocolError(
                "CUDA IPC tensor chunks did not cover the logical payload"
            )
        self._stats.logical_messages_received += 1
        self._stats.maximum_message_bytes = max(
            self._stats.maximum_message_bytes,
            first.total_bytes,
        )
        self._order_current_after_stream(
            destination,
            self._exchange.receive_stream,
            operation="receive",
        )
        return destination

    def receive_into(
        self,
        tensor: torch.Tensor,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Receive one tensor directly into a caller-owned CUDA destination.

        The destination allocation is never replaced or copied to a temporary
        logical tensor. Its dtype, shape, and contiguous layout must exactly
        match the incoming message. The receive stream waits for prior work on
        the destination's current PyTorch stream, and the caller's current
        stream is ordered after all queued IPC receives before this method
        returns.
        """
        self._require_operational("receive into")
        if not isinstance(tensor, torch.Tensor):
            _tensor_description(tensor)
        if not tensor.is_cuda:
            raise CudaIpcTensorError(
                "CUDA IPC receive_into requires a CUDA destination tensor"
            )
        if tensor.is_conj() or tensor.is_neg():
            raise CudaIpcTensorError(
                "CUDA IPC receive_into destination must not be a conjugated or "
                "negated view"
            )
        if not tensor.is_contiguous():
            raise CudaIpcTensorError(
                "CUDA IPC receive_into destination must be contiguous"
            )
        dtype, shape, total_bytes = _tensor_description(tensor)
        if total_bytes > self._max_tensor_bytes:
            raise CudaIpcTensorError(
                "CUDA IPC receive destination exceeds the configured bound: "
                f"byte_length={total_bytes}, maximum={self._max_tensor_bytes}"
            )

        if self._exchange.stream_signals_enabled:
            self._receive_into_stream_signaled(
                tensor,
                dtype=dtype,
                shape=shape,
                total_bytes=total_bytes,
                timeout_seconds=timeout_seconds,
            )
            return

        try:
            metadata = self._exchange.incoming_metadata(timeout_seconds=timeout_seconds)
        except CudaIpcDeadlineError:
            raise
        except Exception:
            self._failed = True
            raise
        try:
            first = _decode_frame(metadata)
        except Exception:
            self._failed = True
            raise
        if first.total_bytes > self._max_tensor_bytes:
            self._failed = True
            raise CudaIpcTensorError(
                "incoming CUDA IPC tensor message exceeds the configured bound: "
                f"byte_length={first.total_bytes}, "
                f"maximum={self._max_tensor_bytes}"
            )
        expected_chunk_bytes = min(
            self._exchange.slot_bytes,
            first.total_bytes,
        )
        if (
            first.chunk_index != 0
            or first.chunk_offset != 0
            or first.chunk_bytes != expected_chunk_bytes
        ):
            self._failed = True
            raise CudaIpcProtocolError(
                "CUDA IPC tensor message does not begin with its expected first chunk"
            )
        if first.dtype != dtype:
            self._failed = True
            raise CudaIpcTensorError(
                "incoming CUDA IPC tensor dtype does not match the receive "
                f"destination: incoming={first.dtype}, destination={dtype}"
            )
        if first.shape != shape:
            self._failed = True
            raise CudaIpcTensorError(
                "incoming CUDA IPC tensor shape does not match the receive "
                f"destination: incoming={first.shape}, destination={shape}"
            )
        if first.total_bytes != total_bytes:
            self._failed = True
            raise CudaIpcTensorError(
                "incoming CUDA IPC tensor byte length does not match the "
                "receive destination: "
                f"incoming={first.total_bytes}, destination={total_bytes}"
            )

        ordered = False
        try:
            self._order_after_tensor_stream(
                tensor,
                self._exchange.receive_stream,
                operation="receive_into",
            )
            ordered = True
            self._record_stream_use(
                tensor,
                self._exchange.receive_stream,
                operation="receive_into",
            )
            raw = _byte_view(tensor)
            expected_offset = 0
            for chunk_index in range(first.chunk_count):
                if chunk_index != 0:
                    metadata = self._exchange.incoming_metadata(
                        timeout_seconds=timeout_seconds
                    )
                    frame = _decode_frame(metadata)
                else:
                    frame = first
                expected_bytes = min(
                    self._exchange.slot_bytes,
                    first.total_bytes - expected_offset,
                )
                if (
                    frame.dtype != first.dtype
                    or frame.shape != first.shape
                    or frame.total_bytes != first.total_bytes
                    or frame.chunk_count != first.chunk_count
                    or frame.chunk_index != chunk_index
                    or frame.chunk_offset != expected_offset
                    or frame.chunk_bytes != expected_bytes
                ):
                    raise CudaIpcProtocolError(
                        "CUDA IPC tensor chunk metadata is inconsistent: "
                        f"chunk={chunk_index}, expected_offset={expected_offset}"
                    )
                destination_chunk = raw[
                    expected_offset : expected_offset + expected_bytes
                ]
                ticket = self._exchange.receive(
                    destination_chunk,
                    expected_metadata=metadata,
                    expected_byte_length=expected_bytes,
                )
                self._exchange.wait_for_enqueue(
                    ticket,
                    timeout_seconds=timeout_seconds,
                )
                expected_offset += expected_bytes
                self._stats.chunks_received += 1
                self._stats.payload_bytes_received += expected_bytes
            if expected_offset != first.total_bytes:
                raise CudaIpcProtocolError(
                    "CUDA IPC tensor chunks did not cover the logical payload"
                )
        except Exception as error:
            self._failed = True
            if ordered:
                try:
                    self._order_current_after_stream(
                        tensor,
                        self._exchange.receive_stream,
                        operation="receive_into",
                    )
                except Exception as cleanup:
                    note = f"CUDA IPC stream cleanup also failed: {cleanup}"
                    add_exception_note(error, note)
            raise
        else:
            try:
                self._order_current_after_stream(
                    tensor,
                    self._exchange.receive_stream,
                    operation="receive_into",
                )
            except Exception:
                self._failed = True
                raise

        self._stats.logical_messages_received += 1
        self._stats.maximum_message_bytes = max(
            self._stats.maximum_message_bytes,
            first.total_bytes,
        )

    def _receive_into_stream_signaled(
        self,
        tensor: torch.Tensor,
        *,
        dtype: torch.dtype,
        shape: tuple[int, ...],
        total_bytes: int,
        timeout_seconds: float | None,
    ) -> None:
        ordered = False
        try:
            self._order_after_tensor_stream(
                tensor,
                self._exchange.receive_stream,
                operation="receive_into",
            )
            ordered = True
            self._record_stream_use(
                tensor,
                self._exchange.receive_stream,
                operation="receive_into",
            )
            raw = _byte_view(tensor)
            chunk_bytes = self._exchange.slot_bytes
            chunk_count = (total_bytes + chunk_bytes - 1) // chunk_bytes
            for chunk_index in range(chunk_count):
                chunk_offset = chunk_index * chunk_bytes
                current_bytes = min(chunk_bytes, total_bytes - chunk_offset)
                metadata = _encode_frame(
                    _TensorFrame(
                        dtype=dtype,
                        shape=shape,
                        total_bytes=total_bytes,
                        chunk_index=chunk_index,
                        chunk_count=chunk_count,
                        chunk_offset=chunk_offset,
                        chunk_bytes=current_bytes,
                    )
                )
                destination_chunk = raw[chunk_offset : chunk_offset + current_bytes]
                self._exchange.receive(
                    destination_chunk,
                    expected_metadata=metadata,
                    expected_byte_length=current_bytes,
                    timeout_seconds=timeout_seconds,
                )
                self._stats.chunks_received += 1
                self._stats.payload_bytes_received += current_bytes
        except Exception as error:
            self._failed = True
            if ordered:
                try:
                    self._order_current_after_stream(
                        tensor,
                        self._exchange.receive_stream,
                        operation="receive_into",
                    )
                except Exception as cleanup:
                    note = f"CUDA IPC stream cleanup also failed: {cleanup}"
                    add_exception_note(error, note)
            raise
        else:
            try:
                self._order_current_after_stream(
                    tensor,
                    self._exchange.receive_stream,
                    operation="receive_into",
                )
            except Exception:
                self._failed = True
                raise

        self._stats.logical_messages_received += 1
        self._stats.maximum_message_bytes = max(
            self._stats.maximum_message_bytes,
            total_bytes,
        )

    def _require_operational(self, action: str) -> None:
        if self._failed:
            raise CudaIpcExchangeError(
                f"cannot {action} CUDA IPC tensor message after fail-closed error"
            )

    @staticmethod
    def _order_after_tensor_stream(
        tensor: torch.Tensor,
        stream: Any,
        *,
        operation: str,
    ) -> None:
        """Order one IPC stream after work on a CUDA tensor's current stream."""
        if not tensor.is_cuda:
            return
        try:
            current = cuda_current_stream(tensor.device)
            wait_stream = getattr(stream, "wait_stream", None)
            if not callable(wait_stream):
                raise CudaIpcTensorError(
                    f"CUDA IPC {operation} stream does not support waiting on "
                    "the tensor's current PyTorch stream"
                )
            wait_stream(current)
        except CudaIpcTensorError:
            raise
        except Exception as exc:
            raise CudaIpcTensorError(
                f"failed to order CUDA IPC {operation} stream after the "
                "tensor's current PyTorch stream: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    def _order_current_after_stream(
        self,
        tensor: torch.Tensor,
        stream: Any,
        *,
        operation: str,
    ) -> None:
        """Order the caller's current stream after one IPC direction."""
        if not tensor.is_cuda:
            return
        try:
            current = cuda_current_stream(tensor.device)
            wait_stream = getattr(current, "wait_stream", None)
            if not callable(wait_stream):
                raise CudaIpcTensorError(
                    "current PyTorch stream does not support waiting on the "
                    f"CUDA IPC {operation} stream"
                )
            wait_stream(stream)
        except CudaIpcTensorError:
            raise
        except Exception as exc:
            raise CudaIpcTensorError(
                "failed to order the current PyTorch stream after CUDA IPC "
                f"{operation} work: {type(exc).__name__}: {exc}"
            ) from exc

    @staticmethod
    def _record_stream_use(
        tensor: torch.Tensor,
        stream: Any,
        *,
        operation: str,
    ) -> None:
        """Retain a CUDA allocation until queued IPC copies on ``stream`` finish."""
        if not tensor.is_cuda:
            return
        try:
            record_stream = getattr(tensor, "record_stream", None)
            if not callable(record_stream):
                raise CudaIpcTensorError(
                    f"CUDA IPC {operation} tensor does not support record_stream"
                )
            record_stream(stream)
        except CudaIpcTensorError:
            raise
        except Exception as exc:
            raise CudaIpcTensorError(
                f"failed to protect CUDA IPC {operation} tensor storage: "
                f"{type(exc).__name__}: {exc}"
            ) from exc


__all__ = (
    "CudaIpcTensorExchangeStats",
    "CudaIpcTensorTransport",
    "MAX_TENSOR_RANK",
)
