"""Bounded socket control plane for same-host CUDA IPC MPS exchanges."""

from __future__ import annotations

import math
import select
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NoReturn, Protocol

from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
    MAX_TRANSFER_METADATA_BYTES,
    CudaIpcAcknowledgementSubmitted,
    CudaIpcControlMessage,
    CudaIpcDataSubmitted,
    CudaIpcFinishSubmitted,
    CudaIpcProtocolError,
    CudaIpcReceiveWindowOffer,
)

FRAME_LENGTH_BYTES = 4
MAX_FRAME_BYTES = 16 * 1024 * 1024

_TAG_RECEIVE_WINDOW = 1
_TAG_DATA_SUBMITTED = 2
_TAG_ACKNOWLEDGEMENT_SUBMITTED = 3
_TAG_FINISH = 4
_TAG_RECEIVE_WINDOW_STREAM_SIGNALS = 5
_TAG_DATA_SUBMITTED_WITH_ACKNOWLEDGEMENT = 6

_LENGTH = struct.Struct("!I")
_OFFER = struct.Struct("!BIQ")
_OFFER_STREAM_SIGNALS = struct.Struct("!BIQBI")
_DATA = struct.Struct("!BQIQH")
_DATA_WITH_ACKNOWLEDGEMENT = struct.Struct("!BQIQHQ")
_ACKNOWLEDGEMENT = struct.Struct("!BQI")
_FINISH = struct.Struct("!B")
_HANDLE_LENGTH = struct.Struct("!I")

_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1


class _ControlSocket(Protocol):
    def sendall(self, data: bytes, /) -> None:
        """Send every byte or raise."""

    def recv(self, bufsize: int, /) -> bytes:
        """Receive up to ``bufsize`` bytes."""

    def fileno(self) -> int:
        """Return the descriptor used for readiness polling."""


@dataclass
class _PeerChannel:
    socket: _ControlSocket
    lock: threading.Lock = field(default_factory=threading.Lock)
    header: bytearray = field(default_factory=bytearray)
    body: bytearray | None = None
    frame_length: int | None = None
    failure: str | None = None


def _uint(value: object, name: str, maximum: int, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} is outside [{minimum}, {maximum}]: {value}")
    return value


def _handles(
    values: object,
    name: str,
    *,
    slot_count: int,
) -> tuple[bytes, ...]:
    if not isinstance(values, tuple):
        raise ValueError(f"{name} must be a tuple of bytes")
    if len(values) != slot_count:
        raise ValueError(
            f"{name} must contain {slot_count} entries, received {len(values)}"
        )
    result: list[bytes] = []
    for index, value in enumerate(values):
        if not isinstance(value, bytes) or not value:
            raise ValueError(f"{name}[{index}] must be non-empty bytes")
        _uint(len(value), f"{name}[{index}] byte length", _UINT32_MAX, minimum=1)
        result.append(value)
    return tuple(result)


def _encode_message(message: CudaIpcControlMessage) -> bytes:
    if isinstance(message, CudaIpcReceiveWindowOffer):
        slot_count = _uint(message.slot_count, "slot_count", _UINT32_MAX, minimum=1)
        slot_bytes = _uint(message.slot_bytes, "slot_bytes", _UINT64_MAX, minimum=1)
        if not isinstance(message.stream_signals_supported, bool):
            raise ValueError("stream_signals_supported must be a bool")
        memory = _handles(
            message.memory_handles,
            "memory_handles",
            slot_count=slot_count,
        )
        data = _handles(
            message.data_event_handles,
            "data_event_handles",
            slot_count=slot_count,
        )
        acknowledgement = _handles(
            message.acknowledgement_event_handles,
            "acknowledgement_event_handles",
            slot_count=slot_count,
        )
        if message.stream_signals_supported:
            signals = _handles(
                message.stream_signal_handles,
                "stream_signal_handles",
                slot_count=slot_count,
            )
            body = bytearray(
                _OFFER_STREAM_SIGNALS.pack(
                    _TAG_RECEIVE_WINDOW_STREAM_SIGNALS,
                    slot_count,
                    slot_bytes,
                    1,
                    slot_count,
                )
            )
            handle_groups = (*memory, *data, *acknowledgement, *signals)
        else:
            if message.stream_signal_handles:
                raise ValueError(
                    "stream_signal_handles require stream_signals_supported"
                )
            body = bytearray(_OFFER.pack(_TAG_RECEIVE_WINDOW, slot_count, slot_bytes))
            handle_groups = (*memory, *data, *acknowledgement)
        for handle in handle_groups:
            body.extend(_HANDLE_LENGTH.pack(len(handle)))
            body.extend(handle)
        return bytes(body)
    if isinstance(message, CudaIpcDataSubmitted):
        if not isinstance(message.metadata, bytes):
            raise ValueError("CUDA IPC data metadata must be bytes")
        if len(message.metadata) > MAX_TRANSFER_METADATA_BYTES:
            raise ValueError(
                "CUDA IPC data metadata exceeds the configured bound: "
                f"byte_length={len(message.metadata)}, "
                f"maximum={MAX_TRANSFER_METADATA_BYTES}"
            )
        sequence = _uint(message.sequence, "sequence", _UINT64_MAX)
        slot = _uint(message.slot, "slot", _UINT32_MAX)
        byte_length = _uint(
            message.byte_length,
            "byte_length",
            _UINT64_MAX,
            minimum=1,
        )
        if message.acknowledgement_through is None:
            return (
                _DATA.pack(
                    _TAG_DATA_SUBMITTED,
                    sequence,
                    slot,
                    byte_length,
                    len(message.metadata),
                )
                + message.metadata
            )
        acknowledgement_through = _uint(
            message.acknowledgement_through,
            "acknowledgement_through",
            _UINT64_MAX,
        )
        return (
            _DATA_WITH_ACKNOWLEDGEMENT.pack(
                _TAG_DATA_SUBMITTED_WITH_ACKNOWLEDGEMENT,
                sequence,
                slot,
                byte_length,
                len(message.metadata),
                acknowledgement_through,
            )
            + message.metadata
        )
    if isinstance(message, CudaIpcAcknowledgementSubmitted):
        return _ACKNOWLEDGEMENT.pack(
            _TAG_ACKNOWLEDGEMENT_SUBMITTED,
            _uint(message.sequence, "sequence", _UINT64_MAX),
            _uint(message.slot, "slot", _UINT32_MAX),
        )
    if isinstance(message, CudaIpcFinishSubmitted):
        return _FINISH.pack(_TAG_FINISH)
    raise ValueError(f"unsupported CUDA IPC control message {type(message).__name__}")


def _encode_control_frame(message: CudaIpcControlMessage) -> bytes:
    body = _encode_message(message)
    if not body or len(body) > MAX_FRAME_BYTES:
        raise ValueError(
            "CUDA IPC control frame exceeds the configured bound: "
            f"byte_length={len(body)}, maximum={MAX_FRAME_BYTES}"
        )
    return _LENGTH.pack(len(body)) + body


def _require_fixed_body(body: bytes, size: int, name: str) -> None:
    if len(body) != size:
        raise CudaIpcProtocolError(
            f"{name} control frame has the wrong byte length: "
            f"expected={size}, actual={len(body)}"
        )


def _decode_offer(body: bytes) -> CudaIpcReceiveWindowOffer:
    if len(body) <= _OFFER.size:
        raise CudaIpcProtocolError("truncated receive-window offer control frame")
    tag, slot_count, slot_bytes = _OFFER.unpack_from(body)
    if tag not in (_TAG_RECEIVE_WINDOW, _TAG_RECEIVE_WINDOW_STREAM_SIGNALS):
        raise CudaIpcProtocolError("receive-window offer has an invalid tag")
    if slot_count == 0 or slot_bytes == 0:
        raise CudaIpcProtocolError(
            "receive-window offer dimensions must both be positive"
        )

    stream_signals_supported = False
    if tag == _TAG_RECEIVE_WINDOW_STREAM_SIGNALS:
        if len(body) < _OFFER_STREAM_SIGNALS.size:
            raise CudaIpcProtocolError(
                "truncated stream-signaled receive-window offer control frame"
            )
        _, _, _, flag, signal_count = _OFFER_STREAM_SIGNALS.unpack_from(body)
        if flag not in (0, 1):
            raise CudaIpcProtocolError(
                "stream-signaled receive-window offer has an invalid flag"
            )
        stream_signals_supported = bool(flag)
        if signal_count != (slot_count if stream_signals_supported else 0):
            raise CudaIpcProtocolError(
                "stream-signaled receive-window offer handle count is invalid"
            )
        offset = _OFFER_STREAM_SIGNALS.size
        collection_count = 4 if stream_signals_supported else 3
    else:
        offset = _OFFER.size
        collection_count = 3

    minimum_remaining = collection_count * slot_count * (_HANDLE_LENGTH.size + 1)
    if minimum_remaining > len(body) - offset:
        raise CudaIpcProtocolError(
            "receive-window offer is truncated or has an invalid slot count"
        )

    collections: list[tuple[bytes, ...]] = []
    for _collection in range(collection_count):
        handles: list[bytes] = []
        for _slot in range(slot_count):
            if len(body) - offset < _HANDLE_LENGTH.size:
                raise CudaIpcProtocolError(
                    "truncated receive-window offer handle length"
                )
            (handle_length,) = _HANDLE_LENGTH.unpack_from(body, offset)
            offset += _HANDLE_LENGTH.size
            if handle_length == 0 or handle_length > len(body) - offset:
                raise CudaIpcProtocolError(
                    "receive-window offer handle is empty or truncated: "
                    f"handle_length={handle_length}, remaining={len(body) - offset}"
                )
            handles.append(body[offset : offset + handle_length])
            offset += handle_length
        collections.append(tuple(handles))

    if offset != len(body):
        raise CudaIpcProtocolError(
            "receive-window offer control frame has trailing bytes: "
            f"trailing={len(body) - offset}"
        )
    return CudaIpcReceiveWindowOffer(
        slot_count=slot_count,
        slot_bytes=slot_bytes,
        memory_handles=collections[0],
        data_event_handles=collections[1],
        acknowledgement_event_handles=collections[2],
        stream_signals_supported=stream_signals_supported,
        stream_signal_handles=(collections[3] if stream_signals_supported else ()),
    )


def _decode_control_body(body: bytes) -> CudaIpcControlMessage:
    if not body:
        raise CudaIpcProtocolError("CUDA IPC control frame cannot be empty")
    tag = body[0]
    if tag in (_TAG_RECEIVE_WINDOW, _TAG_RECEIVE_WINDOW_STREAM_SIGNALS):
        return _decode_offer(body)
    if tag in (_TAG_DATA_SUBMITTED, _TAG_DATA_SUBMITTED_WITH_ACKNOWLEDGEMENT):
        acknowledgement_through: int | None = None
        if tag == _TAG_DATA_SUBMITTED_WITH_ACKNOWLEDGEMENT:
            if len(body) < _DATA_WITH_ACKNOWLEDGEMENT.size:
                raise CudaIpcProtocolError(
                    "truncated data submission with acknowledgement control frame"
                )
            (
                _tag,
                sequence,
                slot,
                byte_length,
                metadata_length,
                acknowledgement_through,
            ) = _DATA_WITH_ACKNOWLEDGEMENT.unpack_from(body)
            header_size = _DATA_WITH_ACKNOWLEDGEMENT.size
        else:
            if len(body) < _DATA.size:
                raise CudaIpcProtocolError("truncated data submission control frame")
            _tag, sequence, slot, byte_length, metadata_length = _DATA.unpack_from(body)
            header_size = _DATA.size
        if metadata_length > MAX_TRANSFER_METADATA_BYTES:
            raise CudaIpcProtocolError(
                "data submission metadata exceeds the configured bound: "
                f"byte_length={metadata_length}, "
                f"maximum={MAX_TRANSFER_METADATA_BYTES}"
            )
        _require_fixed_body(
            body,
            header_size + metadata_length,
            "data submission",
        )
        if byte_length == 0:
            raise CudaIpcProtocolError(
                "data submission control frame has zero payload length"
            )
        return CudaIpcDataSubmitted(
            sequence=sequence,
            slot=slot,
            byte_length=byte_length,
            metadata=body[header_size:],
            acknowledgement_through=acknowledgement_through,
        )
    if tag == _TAG_ACKNOWLEDGEMENT_SUBMITTED:
        _require_fixed_body(
            body,
            _ACKNOWLEDGEMENT.size,
            "acknowledgement submission",
        )
        _tag, sequence, slot = _ACKNOWLEDGEMENT.unpack(body)
        return CudaIpcAcknowledgementSubmitted(sequence=sequence, slot=slot)
    if tag == _TAG_FINISH:
        _require_fixed_body(body, _FINISH.size, "finish")
        return CudaIpcFinishSubmitted()
    raise CudaIpcProtocolError(f"unknown CUDA IPC control frame tag: {tag}")


class CudaIpcSocketControlPlane:
    """Per-peer FIFO control plane over connected byte-stream sockets.

    The caller owns the connected sockets and closes them after the exchange.
    Each ``publish`` writes one complete length-prefixed frame with ``sendall``.
    ``poll`` never blocks and returns at most one complete message.
    ``wait_readable`` provides a bounded readiness wait so exchanges do not
    need to sleep between polls.
    """

    def __init__(self, sockets: Mapping[str, _ControlSocket]) -> None:
        if not sockets:
            raise ValueError("at least one peer control socket is required")
        channels: dict[str, _PeerChannel] = {}
        for participant, control_socket in sockets.items():
            if (
                not isinstance(participant, str)
                or not participant
                or participant.strip() != participant
            ):
                raise ValueError("peer participant must be a non-empty trimmed string")
            if participant in channels:
                raise ValueError(f"duplicate peer participant: {participant}")
            channels[participant] = _PeerChannel(socket=control_socket)
        self._channels = channels

    def publish(self, peer_participant: str, message: CudaIpcControlMessage) -> None:
        """Send one complete control frame to the selected peer."""
        channel = self._channel(peer_participant)
        frame = _encode_control_frame(message)
        with channel.lock:
            self._require_live(channel, peer_participant)
            try:
                channel.socket.sendall(frame)
            except Exception as exc:
                self._fail_closed(
                    channel,
                    peer_participant,
                    f"send failed: {type(exc).__name__}: {exc}",
                    exc,
                )

    def poll(self, peer_participant: str) -> CudaIpcControlMessage | None:
        """Return the next complete frame from one peer without blocking."""
        channel = self._channel(peer_participant)
        with channel.lock:
            self._require_live(channel, peer_participant)
            try:
                return self._poll_channel(channel)
            except CudaIpcProtocolError as exc:
                self._fail_closed(
                    channel,
                    peer_participant,
                    str(exc),
                    exc,
                )

    def wait_readable(
        self,
        peer_participant: str,
        timeout_seconds: float,
    ) -> bool:
        """Wait up to ``timeout_seconds`` for bytes from one peer.

        A true result means that ``poll`` should be attempted promptly. It does
        not consume a frame and does not promise that a complete frame is
        available yet. The lock is not held during the readiness wait because
        the same full-duplex channel may publish in the opposite direction.
        """
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds < 0
        ):
            raise ValueError("timeout_seconds must be finite and nonnegative")
        channel = self._channel(peer_participant)
        deadline = time.monotonic() + float(timeout_seconds)
        while True:
            with channel.lock:
                self._require_live(channel, peer_participant)
            remaining = max(0.0, deadline - time.monotonic())
            try:
                readable, _, _ = select.select(
                    [channel.socket],
                    [],
                    [],
                    remaining,
                )
            except InterruptedError:
                continue
            except (OSError, TypeError, ValueError) as exc:
                with channel.lock:
                    self._require_live(channel, peer_participant)
                    self._fail_closed(
                        channel,
                        peer_participant,
                        f"readiness wait failed: {type(exc).__name__}: {exc}",
                        exc,
                    )
            return bool(readable)

    def _channel(self, peer_participant: str) -> _PeerChannel:
        try:
            return self._channels[peer_participant]
        except KeyError as exc:
            raise ValueError(
                f"unknown CUDA IPC control peer: {peer_participant!r}"
            ) from exc

    @staticmethod
    def _require_live(channel: _PeerChannel, peer_participant: str) -> None:
        if channel.failure is not None:
            raise CudaIpcProtocolError(
                "CUDA IPC control channel for peer "
                f"{peer_participant!r} is fail-closed: {channel.failure}"
            )

    @staticmethod
    def _fail_closed(
        channel: _PeerChannel,
        peer_participant: str,
        detail: str,
        cause: Exception,
    ) -> NoReturn:
        message = (
            f"CUDA IPC control channel for peer {peer_participant!r} "
            f"is fail-closed: {detail}"
        )
        channel.failure = detail
        raise CudaIpcProtocolError(message) from cause

    def _poll_channel(self, channel: _PeerChannel) -> CudaIpcControlMessage | None:
        while True:
            if channel.frame_length is None:
                remaining = FRAME_LENGTH_BYTES - len(channel.header)
                chunk = self._receive_available(channel, remaining)
                if chunk is None:
                    return None
                channel.header.extend(chunk)
                if len(channel.header) != FRAME_LENGTH_BYTES:
                    return None
                (frame_length,) = _LENGTH.unpack(channel.header)
                if frame_length == 0 or frame_length > MAX_FRAME_BYTES:
                    raise CudaIpcProtocolError(
                        "CUDA IPC control frame length is outside the configured "
                        f"bound: byte_length={frame_length}, "
                        f"maximum={MAX_FRAME_BYTES}"
                    )
                channel.frame_length = frame_length
                channel.body = bytearray()

            body = channel.body
            assert body is not None
            assert channel.frame_length is not None
            remaining = channel.frame_length - len(body)
            if remaining:
                chunk = self._receive_available(channel, remaining)
                if chunk is None:
                    return None
                body.extend(chunk)
                if len(body) != channel.frame_length:
                    return None

            encoded_body = bytes(body)
            channel.header.clear()
            channel.body = None
            channel.frame_length = None
            return _decode_control_body(encoded_body)

    @staticmethod
    def _receive_available(
        channel: _PeerChannel,
        maximum_bytes: int,
    ) -> bytes | None:
        try:
            readable, _, _ = select.select([channel.socket], [], [], 0)
            if not readable:
                return None
            chunk = channel.socket.recv(maximum_bytes)
        except (BlockingIOError, InterruptedError):
            return None
        except OSError as exc:
            raise CudaIpcProtocolError(
                f"control socket receive failed: {type(exc).__name__}: {exc}"
            ) from exc
        if not chunk:
            if channel.header or channel.body:
                raise CudaIpcProtocolError(
                    "peer closed the control socket with an incomplete frame"
                )
            raise CudaIpcProtocolError("peer closed the control socket")
        return chunk
