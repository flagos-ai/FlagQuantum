"""Wire-format and failure tests for the CUDA IPC socket control plane."""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest

from flagquantum.runtime.executors.mps.cuda_ipc_control import (
    _DATA_WITH_ACKNOWLEDGEMENT,
    _OFFER_STREAM_SIGNALS,
    FRAME_LENGTH_BYTES,
    MAX_FRAME_BYTES,
    CudaIpcSocketControlPlane,
    _encode_control_frame,
)
from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
    MAX_TRANSFER_METADATA_BYTES,
    CudaIpcAcknowledgementSubmitted,
    CudaIpcControlMessage,
    CudaIpcDataSubmitted,
    CudaIpcFinishSubmitted,
    CudaIpcProtocolError,
    CudaIpcReceiveWindowOffer,
)

pytestmark = pytest.mark.unit


@dataclass
class _ControlPair:
    left_socket: socket.socket
    right_socket: socket.socket
    left: CudaIpcSocketControlPlane
    right: CudaIpcSocketControlPlane


@dataclass
class _RecordingSocket:
    wrapped: socket.socket
    sent: list[bytes] = field(default_factory=list)

    def sendall(self, data: bytes, /) -> None:
        self.sent.append(data)
        self.wrapped.sendall(data)

    def recv(self, bufsize: int, /) -> bytes:
        return self.wrapped.recv(bufsize)

    def fileno(self) -> int:
        return self.wrapped.fileno()


@dataclass
class _FailingSocket:
    calls: int = 0

    def sendall(self, data: bytes, /) -> None:
        del data
        self.calls += 1
        raise OSError("peer queue is unavailable")

    def recv(self, bufsize: int, /) -> bytes:
        del bufsize
        raise AssertionError("recv must not be called")

    def fileno(self) -> int:
        raise AssertionError("fileno must not be called")


@pytest.fixture
def control_pair() -> Iterator[_ControlPair]:
    left_socket, right_socket = socket.socketpair()
    pair = _ControlPair(
        left_socket=left_socket,
        right_socket=right_socket,
        left=CudaIpcSocketControlPlane({"right": left_socket}),
        right=CudaIpcSocketControlPlane({"left": right_socket}),
    )
    try:
        yield pair
    finally:
        left_socket.close()
        right_socket.close()


def _frame(body: bytes) -> bytes:
    return struct.pack("!I", len(body)) + body


def _offer(slot_count: int = 2) -> CudaIpcReceiveWindowOffer:
    return CudaIpcReceiveWindowOffer(
        slot_count=slot_count,
        slot_bytes=128,
        memory_handles=tuple(f"memory-{slot}".encode() for slot in range(slot_count)),
        data_event_handles=tuple(f"data-{slot}".encode() for slot in range(slot_count)),
        acknowledgement_event_handles=tuple(
            f"ack-{slot}".encode() for slot in range(slot_count)
        ),
    )


def _signal_offer(slot_count: int = 2) -> CudaIpcReceiveWindowOffer:
    return CudaIpcReceiveWindowOffer(
        slot_count=slot_count,
        slot_bytes=128,
        memory_handles=tuple(f"memory-{slot}".encode() for slot in range(slot_count)),
        data_event_handles=tuple(f"data-{slot}".encode() for slot in range(slot_count)),
        acknowledgement_event_handles=tuple(
            f"ack-{slot}".encode() for slot in range(slot_count)
        ),
        stream_signals_supported=True,
        stream_signal_handles=tuple(
            f"signal-{slot}".encode() for slot in range(slot_count)
        ),
    )


def _handles_wire(handles: tuple[bytes, ...]) -> bytes:
    return b"".join(struct.pack("!I", len(handle)) + handle for handle in handles)


def test_round_trip_preserves_each_peer_direction_and_fifo_order(
    control_pair: _ControlPair,
) -> None:
    messages: tuple[CudaIpcControlMessage, ...] = (
        _offer(),
        CudaIpcDataSubmitted(sequence=9, slot=1, byte_length=77),
        CudaIpcAcknowledgementSubmitted(sequence=9, slot=1),
        CudaIpcFinishSubmitted(),
    )
    for message in messages:
        control_pair.left.publish("right", message)
    control_pair.right.publish(
        "left",
        CudaIpcAcknowledgementSubmitted(sequence=3, slot=0),
    )

    assert (
        tuple(control_pair.right.poll("left") for _ in range(len(messages))) == messages
    )
    assert control_pair.right.poll("left") is None
    assert control_pair.left.poll("right") == CudaIpcAcknowledgementSubmitted(
        sequence=3,
        slot=0,
    )
    assert control_pair.left.poll("right") is None


def test_data_submission_metadata_round_trips(
    control_pair: _ControlPair,
) -> None:
    message = CudaIpcDataSubmitted(
        sequence=4,
        slot=1,
        byte_length=96,
        metadata=b"tensor-header-" + b"x" * 17,
    )

    control_pair.left.publish("right", message)
    assert control_pair.right.poll("left") == message


def test_data_submission_piggybacked_ack_round_trips(
    control_pair: _ControlPair,
) -> None:
    message = CudaIpcDataSubmitted(
        sequence=8,
        slot=0,
        byte_length=64,
        metadata=b"reverse-data",
        acknowledgement_through=5,
    )

    control_pair.left.publish("right", message)

    assert control_pair.right.poll("left") == message


def test_legacy_data_submission_wire_encoding_is_unchanged(
    control_pair: _ControlPair,
) -> None:
    message = CudaIpcDataSubmitted(sequence=4, slot=1, byte_length=96)

    frame = _encode_control_frame(message)
    body = frame[FRAME_LENGTH_BYTES:]

    assert body == struct.pack("!BQIQH", 2, 4, 1, 96, 0)
    control_pair.left_socket.sendall(frame)
    decoded = control_pair.right.poll("left")
    assert decoded == message
    assert isinstance(decoded, CudaIpcDataSubmitted)
    assert decoded.acknowledgement_through is None


def test_data_submission_rejects_invalid_piggybacked_ack_sequence() -> None:
    for invalid in (-1, True, 1 << 64):
        message = CudaIpcDataSubmitted(
            sequence=0,
            slot=0,
            byte_length=1,
            acknowledgement_through=invalid,  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="acknowledgement_through"):
            _encode_control_frame(message)


def test_stream_signal_offer_round_trips(control_pair: _ControlPair) -> None:
    offer = _signal_offer(slot_count=3)
    control_pair.left.publish("right", offer)

    decoded = control_pair.right.poll("left")

    assert decoded == offer
    assert isinstance(decoded, CudaIpcReceiveWindowOffer)
    assert decoded.stream_signals_supported
    assert decoded.stream_signal_handles == (
        b"signal-0",
        b"signal-1",
        b"signal-2",
    )


def test_legacy_offer_remains_decodable_without_stream_signals(
    control_pair: _ControlPair,
) -> None:
    offer = _offer(slot_count=2)
    control_pair.left.publish("right", offer)

    decoded = control_pair.right.poll("left")

    assert decoded == offer
    assert isinstance(decoded, CudaIpcReceiveWindowOffer)
    assert not decoded.stream_signals_supported
    assert decoded.stream_signal_handles == ()


def test_stream_signal_offer_encoding_rejects_inconsistent_handles() -> None:
    base = _signal_offer(slot_count=2)
    invalid = [
        CudaIpcReceiveWindowOffer(
            slot_count=2,
            slot_bytes=128,
            memory_handles=base.memory_handles,
            data_event_handles=base.data_event_handles,
            acknowledgement_event_handles=base.acknowledgement_event_handles,
            stream_signals_supported=True,
            stream_signal_handles=(b"only-one",),
        ),
        CudaIpcReceiveWindowOffer(
            slot_count=2,
            slot_bytes=128,
            memory_handles=base.memory_handles,
            data_event_handles=base.data_event_handles,
            acknowledgement_event_handles=base.acknowledgement_event_handles,
            stream_signals_supported=False,
            stream_signal_handles=base.stream_signal_handles,
        ),
    ]
    for offer in invalid:
        with pytest.raises(ValueError):
            _encode_control_frame(offer)


def test_data_submission_rejects_oversized_metadata() -> None:
    message = CudaIpcDataSubmitted(
        sequence=0,
        slot=0,
        byte_length=1,
        metadata=b"x" * (MAX_TRANSFER_METADATA_BYTES + 1),
    )

    with pytest.raises(ValueError, match="metadata exceeds"):
        _encode_control_frame(message)


def test_publish_writes_one_complete_frame_with_sendall(
    control_pair: _ControlPair,
) -> None:
    recording = _RecordingSocket(control_pair.left_socket)
    sender = CudaIpcSocketControlPlane({"right": recording})
    message = CudaIpcDataSubmitted(sequence=12, slot=0, byte_length=4096)

    sender.publish("right", message)

    expected = _encode_control_frame(message)
    body = expected[FRAME_LENGTH_BYTES:]
    assert recording.sent == [expected]
    assert int.from_bytes(
        expected[:FRAME_LENGTH_BYTES],
        "big",
    ) == len(body)
    assert control_pair.right.poll("left") == message
    assert len(body) <= MAX_FRAME_BYTES


def test_partial_header_and_body_are_buffered_without_blocking(
    control_pair: _ControlPair,
) -> None:
    message = _offer(slot_count=3)
    frame = _encode_control_frame(message)

    control_pair.left_socket.sendall(frame[:2])
    assert control_pair.right.poll("left") is None

    control_pair.left_socket.sendall(frame[2:7])
    assert control_pair.right.poll("left") is None

    control_pair.left_socket.sendall(frame[7:])
    assert control_pair.right.poll("left") == message
    assert control_pair.right.poll("left") is None


def test_wait_readable_wakes_immediately_when_peer_publishes(
    control_pair: _ControlPair,
) -> None:
    message = CudaIpcDataSubmitted(sequence=7, slot=0, byte_length=32)
    entered = threading.Event()
    result: list[bool] = []

    def wait_for_peer() -> None:
        entered.set()
        result.append(control_pair.right.wait_readable("left", 2.0))

    waiter = threading.Thread(target=wait_for_peer, daemon=True)
    waiter.start()
    assert entered.wait(1.0)
    time.sleep(0.02)
    published = time.monotonic()
    control_pair.left.publish("right", message)
    waiter.join(1.0)

    assert not waiter.is_alive()
    assert result == [True]
    assert time.monotonic() - published < 0.5
    assert control_pair.right.poll("left") == message


def test_wait_readable_honors_timeout_without_consuming_messages(
    control_pair: _ControlPair,
) -> None:
    started = time.monotonic()

    assert control_pair.right.wait_readable("left", 0.03) is False

    elapsed = time.monotonic() - started
    assert elapsed >= 0.02
    assert elapsed < 1.0
    assert control_pair.right.poll("left") is None


def test_wait_readable_tracks_partial_frames(control_pair: _ControlPair) -> None:
    message = CudaIpcDataSubmitted(
        sequence=5,
        slot=1,
        byte_length=48,
        metadata=b"partial-frame",
    )
    frame = _encode_control_frame(message)
    control_pair.left_socket.sendall(frame[:5])

    assert control_pair.right.wait_readable("left", 1.0) is True
    assert control_pair.right.poll("left") is None
    control_pair.left_socket.sendall(frame[5:])

    assert control_pair.right.wait_readable("left", 1.0) is True
    assert control_pair.right.poll("left") == message


def test_wait_readable_preserves_incomplete_frame_failure(
    control_pair: _ControlPair,
) -> None:
    control_pair.left_socket.sendall(b"\0\0")
    assert control_pair.right.wait_readable("left", 1.0) is True
    assert control_pair.right.poll("left") is None
    control_pair.left_socket.close()

    assert control_pair.right.wait_readable("left", 1.0) is True
    with pytest.raises(CudaIpcProtocolError, match="incomplete frame"):
        control_pair.right.poll("left")


def test_wait_readable_rejects_a_fail_closed_channel(
    control_pair: _ControlPair,
) -> None:
    control_pair.left_socket.sendall(_frame(b"\xff"))
    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.right.poll("left")

    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.right.wait_readable("left", 0.01)


@pytest.mark.parametrize("timeout", [-1.0, float("inf"), float("nan"), True, "1"])
def test_wait_readable_rejects_invalid_timeout(
    control_pair: _ControlPair,
    timeout: object,
) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        control_pair.right.wait_readable("left", timeout)  # type: ignore[arg-type]


def test_poll_returns_at_most_one_complete_message(
    control_pair: _ControlPair,
) -> None:
    first = CudaIpcDataSubmitted(sequence=0, slot=0, byte_length=8)
    second = CudaIpcAcknowledgementSubmitted(sequence=0, slot=0)
    control_pair.left_socket.sendall(
        _encode_control_frame(first) + _encode_control_frame(second)
    )

    assert control_pair.right.poll("left") == first
    assert control_pair.right.poll("left") == second
    assert control_pair.right.poll("left") is None


def test_multiple_peer_channels_keep_independent_fifo_state() -> None:
    first_left, first_right = socket.socketpair()
    second_left, second_right = socket.socketpair()
    try:
        left = CudaIpcSocketControlPlane({"first": first_left, "second": second_left})
        first = CudaIpcSocketControlPlane({"left": first_right})
        second = CudaIpcSocketControlPlane({"left": second_right})
        first_message = CudaIpcDataSubmitted(sequence=0, slot=0, byte_length=1)
        second_message = CudaIpcDataSubmitted(sequence=1, slot=0, byte_length=2)

        left.publish("first", first_message)
        left.publish("second", second_message)

        assert first.poll("left") == first_message
        assert first.poll("left") is None
        assert second.poll("left") == second_message
    finally:
        first_left.close()
        first_right.close()
        second_left.close()
        second_right.close()


def test_invalid_local_message_does_not_poison_the_channel(
    control_pair: _ControlPair,
) -> None:
    with pytest.raises(ValueError, match="sequence"):
        control_pair.left.publish(
            "right",
            CudaIpcDataSubmitted(sequence=-1, slot=0, byte_length=1),
        )

    assert control_pair.right.poll("left") is None
    valid = CudaIpcFinishSubmitted()
    control_pair.left.publish("right", valid)
    assert control_pair.right.poll("left") == valid


def test_unknown_peer_is_rejected(control_pair: _ControlPair) -> None:
    with pytest.raises(ValueError, match="unknown CUDA IPC control peer"):
        control_pair.left.publish("missing", CudaIpcFinishSubmitted())
    with pytest.raises(ValueError, match="unknown CUDA IPC control peer"):
        control_pair.left.poll("missing")


@pytest.mark.parametrize(
    "wire",
    [
        struct.pack("!I", 0),
        struct.pack("!I", MAX_FRAME_BYTES + 1),
        _frame(b"\xff"),
        _frame(b"\x04x"),
        _frame(struct.pack("!BIQ", 1, 0, 64)),
        _frame(struct.pack("!BIQ", 1, 1, 64)),
        _frame(struct.pack("!BIQ", 1, 1, 64) + b"\0" * 15),
        _frame(struct.pack("!BQIQ", 2, 0, 0, 0)),
        _frame(b"\x03\0\0\0"),
        _frame(struct.pack("!BIQI", 6, 1, 0, 0)),
        _frame(struct.pack("!BIQI", 6, 2, 0, 0)),
        _frame(struct.pack("!BIQI", 6, 2, 0, 0) + b"\0"),
        _frame(struct.pack("!BI", 6, 65536)),
        _frame(b"\x06"),
        _frame(struct.pack("!BQIQH", 6, 0, 0, 1, 0)),
        _frame(struct.pack("!BQIQH", 6, 0, 0, 1, 1)),
        _frame(_DATA_WITH_ACKNOWLEDGEMENT.pack(6, 0, 0, 1, 0, 0) + b"x"),
        _frame(_DATA_WITH_ACKNOWLEDGEMENT.pack(6, 0, 0, 0, 0, 0)),
        _frame(
            _DATA_WITH_ACKNOWLEDGEMENT.pack(
                6,
                0,
                0,
                1,
                MAX_TRANSFER_METADATA_BYTES + 1,
                0,
            )
        ),
    ],
)
def test_malformed_frames_fail_closed(
    control_pair: _ControlPair,
    wire: bytes,
) -> None:
    control_pair.left_socket.sendall(wire)

    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.right.poll("left")
    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.right.poll("left")
    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.right.publish("left", CudaIpcFinishSubmitted())
    assert control_pair.left.poll("right") is None


@pytest.mark.parametrize(
    "body",
    [
        _OFFER_STREAM_SIGNALS.pack(5, 1, 128, 2, 1) + b"\x01a" * 4,
        _OFFER_STREAM_SIGNALS.pack(5, 1, 128, 1, 0)
        + _handles_wire((b"memory", b"data", b"ack")),
        _OFFER_STREAM_SIGNALS.pack(5, 1, 128, 1, 1)
        + _handles_wire((b"memory", b"data", b"ack")),
        _OFFER_STREAM_SIGNALS.pack(5, 1, 128, 1, 1)
        + _handles_wire((b"memory", b"data", b"ack", b"signal"))
        + b"x",
        (
            _OFFER_STREAM_SIGNALS.pack(5, 1, 128, 1, 1)
            + _handles_wire((b"memory", b"data", b"ack", b"signal"))
        )[:-1],
        _OFFER_STREAM_SIGNALS.pack(5, 1, 128, 1, 1)
        + _handles_wire((b"memory", b"data", b"ack", b"")),
    ],
)
def test_malformed_stream_signal_offer_frames_fail_closed(
    control_pair: _ControlPair,
    body: bytes,
) -> None:
    control_pair.left_socket.sendall(_frame(body))

    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.right.poll("left")
    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.right.poll("left")


def test_peer_eof_fails_closed(control_pair: _ControlPair) -> None:
    control_pair.right_socket.close()

    with pytest.raises(CudaIpcProtocolError, match="peer closed"):
        control_pair.left.poll("right")
    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.left.poll("right")


def test_peer_eof_with_partial_frame_fails_closed(
    control_pair: _ControlPair,
) -> None:
    control_pair.right_socket.sendall(b"\0\0")
    assert control_pair.left.poll("right") is None
    control_pair.right_socket.close()

    with pytest.raises(CudaIpcProtocolError, match="incomplete frame"):
        control_pair.left.poll("right")
    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        control_pair.left.poll("right")


def test_send_failure_fails_closed_and_stops_future_sends() -> None:
    failing = _FailingSocket()
    plane = CudaIpcSocketControlPlane({"peer": failing})

    with pytest.raises(CudaIpcProtocolError, match="peer queue is unavailable"):
        plane.publish("peer", CudaIpcFinishSubmitted())
    with pytest.raises(CudaIpcProtocolError, match="fail-closed"):
        plane.publish("peer", CudaIpcFinishSubmitted())

    assert failing.calls == 1
