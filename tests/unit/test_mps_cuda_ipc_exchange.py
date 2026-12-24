"""Protocol and lifecycle tests for the same-host CUDA IPC exchange."""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pytest

from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
    MAX_TRANSFER_METADATA_BYTES,
    CudaIpcCleanupError,
    CudaIpcControlMessage,
    CudaIpcDataSubmitted,
    CudaIpcDeadlineError,
    CudaIpcDevice,
    CudaIpcExchange,
    CudaIpcExchangeError,
    CudaIpcFinishSubmitted,
    CudaIpcIncompleteTransfersError,
    CudaIpcProtocolError,
    CudaIpcTensorError,
    CudaIpcTensorMetadata,
)

pytestmark = pytest.mark.unit


@dataclass
class _Tensor:
    device: CudaIpcDevice
    payload: bytearray
    contiguous: bool = True


@dataclass(frozen=True)
class _Stream:
    owner: CudaIpcDevice
    direction: str
    waited_for: list[object] = field(
        default_factory=list,
        compare=False,
        repr=False,
    )

    def wait_stream(self, other: object) -> None:
        self.waited_for.append(other)


@dataclass(eq=False)
class _Allocation:
    owner: CudaIpcDevice
    payload: bytearray


@dataclass(frozen=True)
class _ImportedAllocation:
    allocation: _Allocation


@dataclass(eq=False)
class _Event:
    owner: CudaIpcDevice
    records: int = 0


@dataclass(frozen=True)
class _OpenedEvent:
    event: _Event


class _MemoryControlNetwork:
    """Shared in-memory message router for one pair of endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inboxes: dict[str, deque[tuple[str, CudaIpcControlMessage]]] = (
            defaultdict(deque)
        )

    def view(self, participant: str) -> "_MemoryControlPlane":
        return _MemoryControlPlane(self, participant)

    def publish(
        self, sender: str, recipient: str, message: CudaIpcControlMessage
    ) -> None:
        with self._lock:
            self._inboxes[recipient].append((sender, message))

    def poll(self, recipient: str, sender: str) -> CudaIpcControlMessage | None:
        with self._lock:
            inbox = self._inboxes[recipient]
            if not inbox:
                return None
            actual_sender, message = inbox[0]
            if actual_sender != sender:
                raise AssertionError(
                    f"unexpected control message from {actual_sender} "
                    f"for {recipient} expecting {sender}"
                )
            inbox.popleft()
            return message


class _CloseAfterFinishControlNetwork(_MemoryControlNetwork):
    """Report EOF as soon as a peer publishes its terminal finish message."""

    def __init__(self) -> None:
        super().__init__()
        self._closed_recipients: set[str] = set()

    def publish(
        self, sender: str, recipient: str, message: CudaIpcControlMessage
    ) -> None:
        super().publish(sender, recipient, message)
        if isinstance(message, CudaIpcFinishSubmitted):
            with self._lock:
                self._closed_recipients.add(recipient)

    def poll(self, recipient: str, sender: str) -> CudaIpcControlMessage | None:
        message = super().poll(recipient, sender)
        if message is not None:
            return message
        with self._lock:
            closed = recipient in self._closed_recipients
        if closed:
            raise CudaIpcProtocolError("peer closed the control socket")
        return None


class _MemoryControlPlane:
    """Endpoint-scoped view of the shared control router."""

    def __init__(self, network: _MemoryControlNetwork, participant: str) -> None:
        self._network = network
        self._participant = participant

    def publish(self, peer_participant: str, message: CudaIpcControlMessage) -> None:
        self._network.publish(self._participant, peer_participant, message)

    def poll(self, peer_participant: str) -> CudaIpcControlMessage | None:
        return self._network.poll(self._participant, peer_participant)


class _MemoryRuntime:
    """In-memory CUDA IPC contract that enforces local and peer event ownership."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 0
        self._allocations: dict[bytes, _Allocation] = {}
        self._events: dict[bytes, _Event] = {}
        self.released_local_allocations = 0
        self.released_imported_allocations = 0
        self.released_local_events = 0
        self.released_peer_events = 0
        self.synchronized_streams = 0

    def _new_handle(self, kind: str) -> bytes:
        with self._lock:
            self._next_id += 1
            return f"{kind}:{self._next_id}".encode()

    def validate_peer(self, local: CudaIpcDevice, peer: CudaIpcDevice) -> None:
        if local.host_id != peer.host_id or local.participant == peer.participant:
            raise RuntimeError("unsupported peer")

    def tensor_metadata(self, tensor: _Tensor) -> CudaIpcTensorMetadata:
        return CudaIpcTensorMetadata(
            device_index=tensor.device.device_index,
            contiguous=tensor.contiguous,
            byte_length=len(tensor.payload),
        )

    def allocate(self, device: CudaIpcDevice, byte_length: int) -> _Allocation:
        allocation = _Allocation(owner=device, payload=bytearray(byte_length))
        handle = self._new_handle("allocation")
        with self._lock:
            self._allocations[handle] = allocation
        return allocation

    def export_allocation(self, allocation: _Allocation) -> bytes:
        with self._lock:
            for handle, candidate in self._allocations.items():
                if candidate is allocation:
                    return handle
        raise RuntimeError("unknown allocation")

    def release_allocation(self, allocation: _Allocation) -> None:
        del allocation
        self.released_local_allocations += 1

    def import_allocation(
        self, handle: bytes, device: CudaIpcDevice
    ) -> _ImportedAllocation:
        with self._lock:
            allocation = self._allocations[handle]
        if allocation.owner.participant == device.participant:
            raise RuntimeError("allocation import must cross endpoints")
        return _ImportedAllocation(allocation)

    def release_imported_allocation(self, memory: _ImportedAllocation) -> None:
        del memory
        self.released_imported_allocations += 1

    def create_event(self, device: CudaIpcDevice) -> _Event:
        event = _Event(owner=device)
        handle = self._new_handle("event")
        with self._lock:
            self._events[handle] = event
        return event

    def export_event(self, event: _Event) -> bytes:
        with self._lock:
            for handle, candidate in self._events.items():
                if candidate is event:
                    return handle
        raise RuntimeError("unknown event")

    def release_local_event(self, event: _Event) -> None:
        del event
        self.released_local_events += 1

    def open_event(self, handle: bytes, device: CudaIpcDevice) -> _OpenedEvent:
        with self._lock:
            event = self._events[handle]
        if event.owner.participant == device.participant:
            raise RuntimeError("event open must cross endpoints")
        return _OpenedEvent(event)

    def release_peer_event(self, event: _OpenedEvent) -> None:
        del event
        self.released_peer_events += 1

    def copy_to_peer(
        self,
        source: _Tensor,
        destination: _ImportedAllocation,
        byte_length: int,
        stream: _Stream,
    ) -> None:
        if source.device != stream.owner:
            raise RuntimeError("send source is not on the send endpoint")
        if destination.allocation.owner.participant == stream.owner.participant:
            raise RuntimeError("send destination is not peer-owned")
        destination.allocation.payload[:byte_length] = source.payload[:byte_length]

    def copy_from_allocation(
        self,
        source: _Allocation,
        destination: _Tensor,
        byte_length: int,
        stream: _Stream,
    ) -> None:
        if source.owner != stream.owner or destination.device != stream.owner:
            raise RuntimeError("receive copy must remain on the receiver")
        destination.payload[:byte_length] = source.payload[:byte_length]

    def record_local_event(self, event: _Event, stream: _Stream) -> None:
        if event.owner != stream.owner:
            raise RuntimeError("local event record used a peer-owned event")
        event.records += 1

    def record_peer_event(self, event: _OpenedEvent, stream: _Stream) -> None:
        if event.event.owner.participant == stream.owner.participant:
            raise RuntimeError("peer event record used a local event")
        event.event.records += 1

    def wait_local_event(self, stream: _Stream, event: _Event) -> None:
        if event.owner != stream.owner or event.records == 0:
            raise RuntimeError("local event was not recorded by the peer")

    def wait_peer_event(self, stream: _Stream, event: _OpenedEvent) -> None:
        if (
            event.event.owner.participant == stream.owner.participant
            or event.event.records == 0
        ):
            raise RuntimeError("peer event was not recorded by the peer")

    def synchronize_local_event(self, event: _Event) -> None:
        if event.records == 0:
            raise RuntimeError("event was never recorded")

    def synchronize_stream(self, stream: _Stream) -> None:
        if stream.owner.participant == "":
            raise RuntimeError("stream has no owner")
        self.synchronized_streams += 1


class _FailingReleaseRuntime(_MemoryRuntime):
    def __init__(self, *, fail_imported: bool = False) -> None:
        super().__init__()
        self._fail_imported = fail_imported

    def release_imported_allocation(self, memory: _ImportedAllocation) -> None:
        if self._fail_imported:
            raise RuntimeError("unmap unsupported")
        super().release_imported_allocation(memory)


def _open_pair(
    *,
    slot_count: int,
    slot_bytes: int = 64,
    timeout_seconds: float = 1.0,
    runtime: _MemoryRuntime | None = None,
    control_network: _MemoryControlNetwork | None = None,
) -> tuple[
    CudaIpcExchange[
        _Tensor,
        _Allocation,
        _ImportedAllocation,
        _Event,
        _OpenedEvent,
        _Stream,
    ],
    CudaIpcExchange[
        _Tensor,
        _Allocation,
        _ImportedAllocation,
        _Event,
        _OpenedEvent,
        _Stream,
    ],
    _MemoryRuntime,
    CudaIpcDevice,
    CudaIpcDevice,
]:
    if runtime is None:
        runtime = _MemoryRuntime()
    control = _MemoryControlNetwork() if control_network is None else control_network
    left_device = CudaIpcDevice("worker-0", "node-0", 0)
    right_device = CudaIpcDevice("worker-1", "node-0", 0)

    def build(
        local: CudaIpcDevice, peer: CudaIpcDevice
    ) -> CudaIpcExchange[
        _Tensor,
        _Allocation,
        _ImportedAllocation,
        _Event,
        _OpenedEvent,
        _Stream,
    ]:
        return CudaIpcExchange(
            runtime,
            control.view(local.participant),
            local,
            peer,
            _Stream(local, "send"),
            _Stream(local, "receive"),
            slot_count=slot_count,
            slot_bytes=slot_bytes,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=0.0005,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        left_future = executor.submit(build, left_device, right_device)
        right_future = executor.submit(build, right_device, left_device)
        return (
            left_future.result(timeout=3),
            right_future.result(timeout=3),
            runtime,
            left_device,
            right_device,
        )


def _finish_pair(left: CudaIpcExchange, right: CudaIpcExchange) -> None:
    with ThreadPoolExecutor(max_workers=2) as executor:
        left_future = executor.submit(left.finish)
        right_future = executor.submit(right.finish)
        left_future.result(timeout=3)
        right_future.result(timeout=3)


def _inject_peer_message(
    endpoint: CudaIpcExchange, message: CudaIpcControlMessage
) -> None:
    control = endpoint._control_plane
    control._network.publish(
        endpoint._peer.participant,
        endpoint._local.participant,
        message,
    )


def test_exchange_copies_bidirectionally_with_receiver_owned_events() -> None:
    left, right, runtime, left_device, right_device = _open_pair(slot_count=3)
    try:
        left_payload = b"left-to-right"
        right_payload = b"right-to-left"
        right_destination = _Tensor(right_device, bytearray(len(left_payload)))
        left_destination = _Tensor(left_device, bytearray(len(right_payload)))

        left_ticket = left.send(_Tensor(left_device, bytearray(left_payload)))
        right_ticket = right.send(_Tensor(right_device, bytearray(right_payload)))
        right_receive = right.receive(right_destination)
        left_receive = left.receive(left_destination)
        left.wait(left_ticket)
        right.wait(right_ticket)
        right.wait(right_receive)
        left.wait(left_receive)

        assert bytes(right_destination.payload) == left_payload
        assert bytes(left_destination.payload) == right_payload
        assert left_ticket.slot == right_receive.slot == 0
        assert right_ticket.slot == left_receive.slot == 0
        assert left.stats().payloads_sent == 1
        assert left.stats().payloads_received == 1
        assert right.stats().payloads_sent == 1
        assert right.stats().payloads_received == 1

        _finish_pair(left, right)
    finally:
        left.close()
        right.close()

    assert runtime.released_local_allocations == 6
    assert runtime.released_imported_allocations == 6
    assert runtime.released_local_events == 12
    assert runtime.released_peer_events == 12


def test_wait_for_enqueue_leaves_stream_draining_to_finish() -> None:
    left, right, runtime, left_device, right_device = _open_pair(slot_count=1)
    try:
        payload = b"enqueue-without-host-sync"
        destination = _Tensor(right_device, bytearray(len(payload)))
        send = left.send(_Tensor(left_device, bytearray(payload)))
        receive = right.receive(destination)

        left.wait_for_enqueue(send)
        right.wait_for_enqueue(receive)

        assert runtime.synchronized_streams == 0
        assert left.stats().acknowledgements_received == 1
        assert right.stats().acknowledgements_sent == 1
        with pytest.raises(CudaIpcExchangeError, match="stale"):
            right.wait_for_enqueue(receive)

        _finish_pair(left, right)
        assert runtime.synchronized_streams == 4
    finally:
        left.close()
        right.close()


def test_incoming_metadata_is_available_before_receive_registration() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=2)
    try:
        metadata = b"tensor-shape-and-dtype"
        sender = _Tensor(left_device, bytearray(b"descriptor-first"))
        destination = _Tensor(right_device, bytearray(len(sender.payload)))

        send_ticket = left.send(sender, metadata=metadata)
        assert right.incoming_metadata(timeout_seconds=1.0) == metadata
        receive_ticket = right.receive(
            destination,
            expected_metadata=metadata,
        )
        left.wait(send_ticket)
        right.wait(receive_ticket)

        assert bytes(destination.payload) == bytes(sender.payload)
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_receive_metadata_mismatch_fails_closed() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    try:
        sender = _Tensor(left_device, bytearray(b"payload"))
        destination = _Tensor(right_device, bytearray(len(sender.payload)))

        left.send(sender, metadata=b"expected-a")
        assert right.incoming_metadata(timeout_seconds=1.0) == b"expected-a"
        with pytest.raises(CudaIpcProtocolError, match="metadata"):
            right.receive(destination, expected_metadata=b"expected-b")

        assert left.stats().payloads_sent == 1
        assert right.stats().payloads_received == 0
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            right.send(sender)
    finally:
        left.close()
        right.close()


def test_send_rejects_oversized_metadata_without_poisoning_exchange() -> None:
    left, right, _runtime, left_device, _right_device = _open_pair(slot_count=1)
    try:
        source = _Tensor(left_device, bytearray(b"payload"))
        with pytest.raises(CudaIpcTensorError, match="metadata exceeds"):
            left.send(
                source,
                metadata=b"x" * (MAX_TRANSFER_METADATA_BYTES + 1),
            )

        assert left.stats().payloads_sent == 0
        assert left.poll() is None
    finally:
        left.close()
        right.close()


def test_receive_window_ring_survives_sparse_one_at_a_time_sends() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=3)
    try:
        observed_slots: list[int] = []
        for sequence in range(4):
            payload = f"payload-{sequence}".encode()
            destination = _Tensor(right_device, bytearray(len(payload)))
            send = left.send(_Tensor(left_device, bytearray(payload)))
            receive = right.receive(destination)
            left.wait(send)
            right.wait(receive)
            assert send.sequence == receive.sequence == sequence
            assert send.slot == receive.slot == sequence % 3
            assert bytes(destination.payload) == payload
            observed_slots.append(receive.slot)

        assert observed_slots == [0, 1, 2, 0]
        assert left.stats().payloads_sent == 4
        assert right.stats().payloads_received == 4
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_backpressure_timeout_leaves_exchange_usable() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(
        slot_count=1,
        timeout_seconds=0.05,
    )
    try:
        first_payload = b"first"
        first = left.send(_Tensor(left_device, bytearray(first_payload)))
        with pytest.raises(CudaIpcDeadlineError, match="receive slot"):
            left.send(
                _Tensor(left_device, bytearray(b"blocked")),
                timeout_seconds=0.01,
            )
        assert left.stats().backpressure_waits >= 1
        assert left.stats().payloads_sent == 1

        destination = _Tensor(right_device, bytearray(len(first_payload)))
        receive = right.receive(destination)
        left.wait(first)
        right.wait(receive)
        assert bytes(destination.payload) == first_payload

        second_payload = b"second"
        second_destination = _Tensor(right_device, bytearray(len(second_payload)))
        second = left.send(_Tensor(left_device, bytearray(second_payload)))
        second_receive = right.receive(second_destination)
        left.wait(second)
        right.wait(second_receive)
        assert second.slot == second_receive.slot == 0
        assert bytes(second_destination.payload) == second_payload
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_small_receive_destination_fails_closed() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    try:
        left.send(_Tensor(left_device, bytearray(b"eightbyt")))
        with pytest.raises(CudaIpcTensorError, match="smaller"):
            right.receive(_Tensor(right_device, bytearray(4)))
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            right.poll()
    finally:
        left.close()
        right.close()


def test_malformed_submission_rejects_non_ring_slot() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=2)
    del left_device, right_device
    try:
        _inject_peer_message(
            right,
            CudaIpcDataSubmitted(sequence=0, slot=1, byte_length=1),
        )
        with pytest.raises(CudaIpcProtocolError, match="receive-window ring"):
            right.poll()
        assert right.stats().payloads_received == 0
    finally:
        left.close()
        right.close()


def test_receive_before_send_and_finish_drains_without_explicit_wait() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=2)
    try:
        payload = b"receiver-first"
        destination = _Tensor(right_device, bytearray(len(payload)))
        receive = right.receive(destination)
        send = left.send(_Tensor(left_device, bytearray(payload)))
        assert send.sequence == receive.sequence == 0
        _finish_pair(left, right)
        assert bytes(destination.payload) == payload
        assert left.stats().acknowledgements_received == 1
        assert right.stats().acknowledgements_sent == 1
        with pytest.raises(CudaIpcExchangeError, match="after finish"):
            left.wait(send)
        with pytest.raises(CudaIpcExchangeError, match="cannot receive after finish"):
            left.receive(_Tensor(left_device, bytearray(1)))
    finally:
        left.close()
        right.close()


def test_wait_timeout_is_retryable_after_peer_receives() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    try:
        payload = b"wait-retry"
        send = left.send(_Tensor(left_device, bytearray(payload)))
        with pytest.raises(CudaIpcDeadlineError, match="send transfer sequence 0"):
            left.wait(send, timeout_seconds=0.01)

        destination = _Tensor(right_device, bytearray(len(payload)))
        receive = right.receive(destination)
        left.wait(send)
        right.wait(receive)
        assert bytes(destination.payload) == payload
        with pytest.raises(CudaIpcExchangeError, match="stale"):
            left.wait(send)
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_peer_finish_rejects_new_send_and_receive() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    try:
        _inject_peer_message(right, CudaIpcFinishSubmitted())
        right.poll()
        with pytest.raises(
            CudaIpcExchangeError, match="cannot send after peer finished"
        ):
            right.send(_Tensor(right_device, bytearray(b"x")))
        with pytest.raises(
            CudaIpcExchangeError, match="cannot receive after peer finished"
        ):
            right.receive(_Tensor(right_device, bytearray(1)))
    finally:
        left.close()
        right.close()


def test_finish_succeeds_when_peer_closes_immediately_after_finish() -> None:
    control = _CloseAfterFinishControlNetwork()
    left, right, _runtime, _left_device, _right_device = _open_pair(
        slot_count=1,
        control_network=control,
    )
    try:
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_duplicate_finish_and_late_submission_fail_closed() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    del left_device, right_device
    try:
        _inject_peer_message(right, CudaIpcFinishSubmitted())
        _inject_peer_message(right, CudaIpcFinishSubmitted())
        with pytest.raises(CudaIpcProtocolError, match="duplicate peer finish"):
            right.poll()
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            right.poll()
    finally:
        left.close()
        right.close()

    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    del left_device, right_device
    try:
        _inject_peer_message(right, CudaIpcFinishSubmitted())
        _inject_peer_message(
            right, CudaIpcDataSubmitted(sequence=0, slot=0, byte_length=1)
        )
        with pytest.raises(CudaIpcProtocolError, match="after peer finish"):
            right.poll()
    finally:
        left.close()
        right.close()


def test_out_of_order_submission_fails_closed() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=2)
    del left_device, right_device
    try:
        _inject_peer_message(
            right, CudaIpcDataSubmitted(sequence=1, slot=1, byte_length=1)
        )
        with pytest.raises(CudaIpcProtocolError, match="out-of-order"):
            right.poll()
    finally:
        left.close()
        right.close()


def test_finish_rejects_incoming_submission_without_receive() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    try:
        left.send(_Tensor(left_device, bytearray(b"data")))
        with pytest.raises(
            CudaIpcIncompleteTransfersError, match="no matching receive"
        ):
            right.finish()
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            right.poll()
    finally:
        left.close()
        right.close()


def test_peer_finish_before_pending_receive_is_acknowledged_fails_closed() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(slot_count=1)
    try:
        left.receive(_Tensor(left_device, bytearray(4)))
        _inject_peer_message(left, CudaIpcFinishSubmitted())
        with pytest.raises(
            CudaIpcProtocolError,
            match="peer finished before local transfers were acknowledged",
        ):
            left.finish()
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            left.poll()
    finally:
        left.close()
        right.close()


def test_context_manager_finishes_and_releases_resources() -> None:
    runtime = _MemoryRuntime()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=1, runtime=runtime
    )
    payload = b"ctx"
    destination = _Tensor(right_device, bytearray(len(payload)))

    def run_left() -> None:
        with left:
            left.send(_Tensor(left_device, bytearray(payload)))

    def run_right() -> None:
        with right:
            receive = right.receive(destination)
            right.wait(receive)

    with ThreadPoolExecutor(max_workers=2) as executor:
        left_future = executor.submit(run_left)
        right_future = executor.submit(run_right)
        left_future.result(timeout=5)
        right_future.result(timeout=5)

    assert bytes(destination.payload) == payload
    assert runtime.released_local_allocations == 2
    assert runtime.released_imported_allocations == 2
    assert runtime.released_local_events == 4
    assert runtime.released_peer_events == 4


def test_close_reports_cleanup_failures_and_stays_released() -> None:
    runtime = _FailingReleaseRuntime(fail_imported=True)
    left, right, _, left_device, right_device = _open_pair(
        slot_count=1, runtime=runtime
    )
    del left_device, right_device
    with pytest.raises(CudaIpcCleanupError, match="unmap unsupported") as left_error:
        left.close()
    assert len(left_error.value.failures) == 1
    with pytest.raises(CudaIpcCleanupError, match="unmap unsupported"):
        left.close()
    with pytest.raises(CudaIpcCleanupError, match="unmap unsupported"):
        right.close()
    assert runtime.released_local_allocations == 2
    assert runtime.released_local_events == 4
    assert runtime.released_peer_events == 4
