"""Protocol and lifecycle tests for the same-host CUDA IPC exchange."""

from __future__ import annotations

import socket
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pytest

from flagquantum.runtime.executors.mps.cuda_ipc_control import (
    CudaIpcSocketControlPlane,
)
from flagquantum.runtime.executors.mps.cuda_ipc_exchange import (
    MAX_TRANSFER_METADATA_BYTES,
    CudaIpcAcknowledgementSubmitted,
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
        self.messages: list[tuple[str, str, CudaIpcControlMessage]] = []

    def view(self, participant: str) -> "_MemoryControlPlane":
        return _MemoryControlPlane(self, participant)

    def publish(
        self, sender: str, recipient: str, message: CudaIpcControlMessage
    ) -> None:
        with self._lock:
            self._inboxes[recipient].append((sender, message))
            self.messages.append((sender, recipient, message))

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


class _ObservingControlNetwork(_MemoryControlNetwork):
    """Record whether send state is active when submissions are published."""

    def __init__(self) -> None:
        super().__init__()
        self.endpoints: dict[str, CudaIpcExchange] = {}
        self.send_state_at_submission: list[tuple[int, int, bool]] = []

    def publish(
        self, sender: str, recipient: str, message: CudaIpcControlMessage
    ) -> None:
        if isinstance(message, CudaIpcDataSubmitted):
            endpoint = self.endpoints.get(sender)
            record = (
                None
                if endpoint is None
                else endpoint._send_records.get(message.sequence)
            )
            slot_sequence = (
                None
                if endpoint is None
                else endpoint._send_slot_sequences[message.slot]
            )
            self.send_state_at_submission.append(
                (
                    message.sequence,
                    message.slot,
                    record is not None
                    and record.ticket.sequence == message.sequence
                    and record.ticket.slot == message.slot
                    and slot_sequence == message.sequence,
                )
            )
        super().publish(sender, recipient, message)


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
        self.import_owner_device_indices: list[int | None] = []
        self.peer_event_waits: list[_OpenedEvent] = []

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
        self,
        handle: bytes,
        device: CudaIpcDevice,
        *,
        owner_device_index: int | None = None,
    ) -> _ImportedAllocation:
        self.import_owner_device_indices.append(owner_device_index)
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
        self.peer_event_waits.append(event)

    def synchronize_local_event(self, event: _Event) -> None:
        if event.records == 0:
            raise RuntimeError("event was never recorded")

    def synchronize_stream(self, stream: _Stream) -> None:
        if stream.owner.participant == "":
            raise RuntimeError("stream has no owner")
        self.synchronized_streams += 1


class _SignalRuntime(_MemoryRuntime):
    """In-memory runtime with deferred CUDA streams and 64-bit stream signals."""

    def __init__(self, *, supported_participants: set[str] | None = None) -> None:
        super().__init__()
        self.supported_participants = supported_participants
        self._lock = threading.RLock()
        self._stream_queues: dict[_Stream, deque[tuple[object, ...]]] = defaultdict(
            deque
        )
        self._streams: dict[_Stream, None] = {}
        self._signal_addresses: dict[int, int] = {}
        self._address_cells: dict[int, tuple[_Allocation, int]] = {}
        self._next_signal_address = 0x100000
        self.enqueued_ops: dict[_Stream, list[tuple[object, ...]]] = defaultdict(list)
        self.executed_ops: dict[_Stream, list[tuple[object, ...]]] = defaultdict(list)
        self.signal_waits: list[tuple[_Stream, int, int]] = []
        self.signal_writes: list[tuple[_Stream, int, int]] = []
        self.initialized_signals: list[int] = []
        self.signal_address_calls = 0

    def supports_stream_memory_signals(self, device: CudaIpcDevice) -> bool:
        if self.supported_participants is None:
            return True
        return device.participant in self.supported_participants

    def initialize_stream_signal(self, allocation: _Allocation) -> None:
        if len(allocation.payload) < 16:
            raise RuntimeError("signal allocation must be at least 16 bytes")
        with self._lock:
            allocation.payload[:16] = b"\0" * 16
            self.initialized_signals.append(id(allocation))

    def _base_address(self, allocation: _Allocation) -> int:
        with self._lock:
            key = id(allocation)
            base = self._signal_addresses.get(key)
            if base is None:
                base = self._next_signal_address
                self._next_signal_address += 0x100
                self._signal_addresses[key] = base
                self._address_cells[base] = (allocation, 0)
                self._address_cells[base + 8] = (allocation, 8)
            return base

    def stream_memory_address(
        self,
        memory: _Allocation | _ImportedAllocation,
        signal_index: int,
    ) -> int:
        if isinstance(signal_index, bool) or signal_index not in (0, 1):
            raise RuntimeError("signal index must be 0 or 1")
        with self._lock:
            self.signal_address_calls += 1
        allocation = (
            memory.allocation if isinstance(memory, _ImportedAllocation) else memory
        )
        return self._base_address(allocation) + signal_index * 8

    def _read_signal(self, address: int) -> int:
        with self._lock:
            allocation, offset = self._address_cells[address]
            return int.from_bytes(allocation.payload[offset : offset + 8], "little")

    def _write_signal(self, address: int, value: int) -> None:
        with self._lock:
            allocation, offset = self._address_cells[address]
            allocation.payload[offset : offset + 8] = int(value).to_bytes(
                8, "little", signed=True
            )

    def _enqueue(self, stream: _Stream, operation: tuple[object, ...]) -> None:
        with self._lock:
            self._streams[stream] = None
            self._stream_queues[stream].append(operation)
            self.enqueued_ops[stream].append(operation)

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
        self._enqueue(
            stream,
            ("copy_send", source, destination.allocation, byte_length),
        )

    def copy_from_allocation(
        self,
        source: _Allocation,
        destination: _Tensor,
        byte_length: int,
        stream: _Stream,
    ) -> None:
        if source.owner != stream.owner or destination.device != stream.owner:
            raise RuntimeError("receive copy must remain on the receiver")
        self._enqueue(
            stream,
            ("copy_receive", source, destination, byte_length),
        )

    def record_local_event(self, event: _Event, stream: _Stream) -> None:
        if event.owner != stream.owner:
            raise RuntimeError("local event record used a peer-owned event")
        event.records += 1

    def record_peer_event(self, event: _OpenedEvent, stream: _Stream) -> None:
        if event.event.owner.participant == stream.owner.participant:
            raise RuntimeError("peer event record used a local event")
        event.event.records += 1

    def wait_local_event(self, stream: _Stream, event: _Event) -> None:
        del stream, event
        raise AssertionError("legacy event waits must not be used with stream signals")

    def wait_peer_event(self, stream: _Stream, event: _OpenedEvent) -> None:
        del stream, event
        raise AssertionError("legacy event waits must not be used with stream signals")

    def wait_stream_value64(
        self,
        stream: _Stream,
        address: int,
        value: int,
    ) -> None:
        with self._lock:
            self.signal_waits.append((stream, address, value))
            self._enqueue(stream, ("wait", address, value))

    def write_stream_value64(
        self,
        stream: _Stream,
        address: int,
        value: int,
    ) -> None:
        with self._lock:
            self.signal_writes.append((stream, address, value))
            self._enqueue(stream, ("write", address, value))

    def _execute(self, operation: tuple[object, ...]) -> None:
        kind = operation[0]
        if kind == "wait":
            return
        if kind == "write":
            _, address, value = operation
            self._write_signal(int(address), int(value))
            return
        if kind == "copy_send":
            _, source, allocation, byte_length = operation
            assert isinstance(source, _Tensor)
            assert isinstance(allocation, _Allocation)
            n = int(byte_length)
            allocation.payload[:n] = source.payload[:n]
            return
        if kind == "copy_receive":
            _, allocation, destination, byte_length = operation
            assert isinstance(allocation, _Allocation)
            assert isinstance(destination, _Tensor)
            n = int(byte_length)
            destination.payload[:n] = allocation.payload[:n]
            return
        raise AssertionError(f"unknown queued operation: {operation}")

    def synchronize_stream(self, stream: _Stream) -> None:
        with self._lock:
            target = stream
            for _ in range(10000):
                progressed = False
                for candidate in list(self._streams):
                    queue = self._stream_queues[candidate]
                    while queue:
                        operation = queue[0]
                        if operation[0] == "wait":
                            _, address, value = operation
                            if self._read_signal(int(address)) < int(value):
                                break
                        queue.popleft()
                        self._execute(operation)
                        self.executed_ops[candidate].append(operation)
                        progressed = True
                if not self._stream_queues[target]:
                    self.synchronized_streams += 1
                    return
                if not progressed:
                    raise RuntimeError(
                        "stream signal deadlock: "
                        f"owner={target.owner.participant}, "
                        f"direction={target.direction}, "
                        f"pending={self._stream_queues[target][0]}"
                    )
            raise RuntimeError("stream scheduler did not converge")

    def signal_value(self, allocation: _Allocation, signal_index: int) -> int:
        return self._read_signal(self._base_address(allocation) + signal_index * 8)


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
    piggyback_acknowledgements: bool = False,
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

    def build(local: CudaIpcDevice, peer: CudaIpcDevice) -> CudaIpcExchange[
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
            piggyback_acknowledgements=piggyback_acknowledgements,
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


def _drain_pair(left: CudaIpcExchange, right: CudaIpcExchange) -> None:
    with ThreadPoolExecutor(max_workers=2) as executor:
        left_future = executor.submit(left.drain)
        right_future = executor.submit(right.drain)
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
    assert runtime.import_owner_device_indices == [0] * 6


def test_exchange_imports_peer_windows_with_mapped_peer_device_index() -> None:
    runtime = _MemoryRuntime()
    control = _MemoryControlNetwork()
    left_device = CudaIpcDevice("worker-0", "node-0", 0)
    right_device = CudaIpcDevice("worker-1", "node-0", 3)

    def build(local: CudaIpcDevice, peer: CudaIpcDevice) -> CudaIpcExchange[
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
            slot_count=2,
            slot_bytes=64,
            timeout_seconds=1.0,
            poll_interval_seconds=0.0005,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        left_future = executor.submit(build, left_device, right_device)
        right_future = executor.submit(build, right_device, left_device)
        left = left_future.result(timeout=3)
        right = right_future.result(timeout=3)
    try:
        assert sorted(runtime.import_owner_device_indices) == [0, 0, 3, 3]
    finally:
        _finish_pair(left, right)
        left.close()
        right.close()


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


def test_socket_control_plane_wakes_metadata_wait_without_sleeping() -> None:
    runtime = _MemoryRuntime()
    left_socket, right_socket = socket.socketpair()
    left_control = CudaIpcSocketControlPlane({"worker-1": left_socket})
    right_control = CudaIpcSocketControlPlane({"worker-0": right_socket})
    left_device = CudaIpcDevice("worker-0", "node-0", 0)
    right_device = CudaIpcDevice("worker-1", "node-0", 0)

    def build(
        control: CudaIpcSocketControlPlane,
        local: CudaIpcDevice,
        peer: CudaIpcDevice,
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
            control,
            local,
            peer,
            _Stream(local, "send"),
            _Stream(local, "receive"),
            slot_count=1,
            slot_bytes=64,
            timeout_seconds=1.0,
            poll_interval_seconds=1.0,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            left_future = executor.submit(
                build, left_control, left_device, right_device
            )
            right_future = executor.submit(
                build,
                right_control,
                right_device,
                left_device,
            )
            left = left_future.result(timeout=3)
            right = right_future.result(timeout=3)
        try:
            metadata = b"event-driven-metadata"

            def publish_after_wait() -> None:
                time.sleep(0.02)
                left.send(
                    _Tensor(left_device, bytearray(b"payload")),
                    metadata=metadata,
                )

            publisher = threading.Thread(target=publish_after_wait, daemon=True)
            publisher.start()
            right._sleep = lambda _seconds: (_ for _ in ()).throw(
                AssertionError("metadata wait used the polling sleep fallback")
            )
            started = time.monotonic()

            assert right.incoming_metadata(timeout_seconds=0.5) == metadata

            assert time.monotonic() - started < 0.5
            publisher.join(1.0)
            assert not publisher.is_alive()
        finally:
            right.close()
            left.close()
    finally:
        left_socket.close()
        right_socket.close()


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


def test_stream_signals_exchange_bidirectionally_without_metadata_waits() -> None:
    runtime = _SignalRuntime()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=2,
        runtime=runtime,
    )
    addresses_at_open = runtime.signal_address_calls
    try:
        assert left.stream_signals_enabled
        assert right.stream_signals_enabled
        assert addresses_at_open == 16
        left_payload = b"left-stream-signal"
        right_payload = b"right-stream-signal"
        right_destination = _Tensor(right_device, bytearray(len(left_payload)))
        left_destination = _Tensor(left_device, bytearray(len(right_payload)))

        left_send = left.send(
            _Tensor(left_device, bytearray(left_payload)),
            metadata=b"left",
        )
        right_send = right.send(
            _Tensor(right_device, bytearray(right_payload)),
            metadata=b"right",
        )
        right_receive = right.receive(
            right_destination,
            expected_metadata=b"left",
            expected_byte_length=len(left_payload),
        )
        left_receive = left.receive(
            left_destination,
            expected_metadata=b"right",
            expected_byte_length=len(right_payload),
        )
        left.wait(left_send)
        right.wait(right_send)
        right.wait(right_receive)
        left.wait(left_receive)

        assert bytes(right_destination.payload) == left_payload
        assert bytes(left_destination.payload) == right_payload
        for endpoint in (left, right):
            stats = endpoint.stats()
            assert stats.stream_signal_waits == 1
            assert stats.stream_signal_writes == 2
            assert stats.metadata_wait_seconds == 0.0
        assert runtime.signal_address_calls == addresses_at_open
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()

    assert runtime.released_local_allocations == 8
    assert runtime.released_imported_allocations == 8
    assert runtime.released_local_events == 8
    assert runtime.released_peer_events == 8


def test_stream_signals_prequeue_receive_before_sender_metadata() -> None:
    runtime = _SignalRuntime()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=1,
        runtime=runtime,
    )
    try:
        destination = _Tensor(right_device, bytearray(7))
        receive = right.receive(
            destination,
            expected_metadata=b"expected",
            expected_byte_length=7,
        )
        assert right.stats().acknowledgements_sent == 0
        assert right.stats().payloads_received == 1
        assert left.stats().payloads_sent == 0
        assert right.stats().stream_signal_waits == 1
        assert right.stats().stream_signal_writes == 1

        send = left.send(
            _Tensor(left_device, bytearray(b"payload")),
            metadata=b"expected",
        )
        assert right.stats().acknowledgements_sent == 0
        assert left.stats().metadata_wait_seconds == 0.0
        right.poll()
        assert right.stats().acknowledgements_sent == 1
        left.poll()
        assert left.stats().acknowledgements_received == 1
        right.wait(receive)
        left.wait(send)
        assert bytes(destination.payload) == b"payload"
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_stream_signals_acknowledge_only_after_both_sides_are_ready() -> None:
    runtime = _SignalRuntime()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=1,
        runtime=runtime,
    )
    try:
        payload = b"payload"
        destination = _Tensor(right_device, bytearray(len(payload)))

        send = left.send(
            _Tensor(left_device, bytearray(payload)),
            metadata=b"expected",
        )
        right.poll()
        assert right.stats().acknowledgements_sent == 0

        receive = right.receive(
            destination,
            expected_metadata=b"expected",
            expected_byte_length=len(payload),
        )
        assert right.stats().acknowledgements_sent == 1
        left.poll()
        assert left.stats().acknowledgements_received == 1

        left.wait(send)
        right.wait(receive)
        assert bytes(destination.payload) == payload
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize("runtime_type", [_MemoryRuntime, _SignalRuntime])
def test_send_records_state_before_publishing_data_submission(
    runtime_type: type[_MemoryRuntime],
) -> None:
    runtime = runtime_type()
    network = _ObservingControlNetwork()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=1,
        runtime=runtime,
        control_network=network,
    )
    network.endpoints.update(
        {
            left._local.participant: left,
            right._local.participant: right,
        }
    )
    try:
        send = left.send(
            _Tensor(left_device, bytearray(b"payload")),
            metadata=b"expected",
        )

        assert network.send_state_at_submission == [(send.sequence, send.slot, True)]
        destination = _Tensor(right_device, bytearray(7))
        receive = right.receive(
            destination,
            expected_metadata=b"expected",
            expected_byte_length=7,
        )
        left.wait(send)
        right.wait(receive)
        assert bytes(destination.payload) == b"payload"
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_stream_signals_wait_for_peer_free_before_reusing_slot() -> None:
    runtime = _SignalRuntime()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=1,
        runtime=runtime,
    )
    try:
        payloads = [f"message-{index}".encode() for index in range(3)]
        destinations = [_Tensor(right_device, bytearray(len(p))) for p in payloads]
        for payload, destination in zip(payloads, destinations, strict=True):
            right.receive(
                destination,
                expected_metadata=payload,
                expected_byte_length=len(payload),
            )
        sends = [
            left.send(_Tensor(left_device, bytearray(payload)), metadata=payload)
            for payload in payloads
        ]
        _drain_pair(left, right)

        assert [bytes(destination.payload) for destination in destinations] == payloads
        sender_stream = left.send_stream
        sender_ops = runtime.enqueued_ops[sender_stream]
        kinds = [operation[0] for operation in sender_ops]
        assert kinds == [
            "copy_send",
            "write",
            "wait",
            "copy_send",
            "write",
            "wait",
            "copy_send",
            "write",
        ]
        waits = [operation for operation in sender_ops if operation[0] == "wait"]
        assert [operation[2] for operation in waits] == [1, 2]
        assert all(int(operation[1]) % 16 == 8 for operation in waits)
        assert all(send.slot == 0 for send in sends)
        assert len(runtime.signal_waits) == 5
        assert len(runtime.signal_writes) == 6
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


@pytest.mark.parametrize(
    (
        "expected_metadata",
        "expected_bytes",
        "actual_metadata",
        "actual_payload",
        "match",
    ),
    [
        (b"expected", 7, b"actual", b"payload", "metadata"),
        (b"expected", 6, b"expected", b"payload", "byte length"),
    ],
)
def test_stream_signals_validate_late_metadata_and_fail_closed(
    expected_metadata: bytes,
    expected_bytes: int,
    actual_metadata: bytes,
    actual_payload: bytes,
    match: str,
) -> None:
    runtime = _SignalRuntime()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=2,
        runtime=runtime,
    )
    try:
        destination = _Tensor(right_device, bytearray(16))
        right.receive(
            destination,
            expected_metadata=expected_metadata,
            expected_byte_length=expected_bytes,
        )
        left.send(
            _Tensor(left_device, bytearray(actual_payload)),
            metadata=actual_metadata,
        )

        with pytest.raises(CudaIpcProtocolError, match=match):
            right.poll()
        assert bytes(destination.payload) == b"\0" * 16
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            right.send(_Tensor(right_device, bytearray(b"x")))
    finally:
        left.close()
        right.close()


def test_stream_signal_capability_mismatch_fails_explicitly() -> None:
    runtime = _SignalRuntime(supported_participants={"worker-0"})
    left_device = CudaIpcDevice("worker-0", "node-0", 0)
    right_device = CudaIpcDevice("worker-1", "node-0", 0)
    control = _MemoryControlNetwork()

    def build(local: CudaIpcDevice, peer: CudaIpcDevice) -> CudaIpcExchange:
        return CudaIpcExchange(
            runtime,
            control.view(local.participant),
            local,
            peer,
            _Stream(local, "send"),
            _Stream(local, "receive"),
            slot_count=1,
            slot_bytes=64,
            timeout_seconds=1.0,
            poll_interval_seconds=0.0005,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        left_future = executor.submit(build, left_device, right_device)
        right_future = executor.submit(build, right_device, left_device)
        with pytest.raises(CudaIpcProtocolError, match="capability mismatch"):
            left_future.result(timeout=3)
        with pytest.raises(CudaIpcProtocolError, match="capability mismatch"):
            right_future.result(timeout=3)

    assert runtime.released_local_allocations == 3
    assert runtime.released_imported_allocations == 0


def test_receive_rejects_invalid_expected_byte_lengths() -> None:
    runtime = _SignalRuntime()
    left, right, _, _left_device, right_device = _open_pair(
        slot_count=1,
        slot_bytes=8,
        runtime=runtime,
    )
    try:
        destination = _Tensor(right_device, bytearray(8))
        for invalid in (True, 0, -1, 1.5):
            with pytest.raises(
                CudaIpcTensorError, match="expected transfer byte length"
            ):
                right.receive(
                    destination,
                    expected_byte_length=invalid,  # type: ignore[arg-type]
                )
        with pytest.raises(CudaIpcTensorError, match="smaller than the expected"):
            right.receive(
                _Tensor(right_device, bytearray(4)),
                expected_byte_length=5,
            )
        with pytest.raises(CudaIpcTensorError, match="exceeds one receive slot"):
            right.receive(
                _Tensor(right_device, bytearray(16)),
                expected_byte_length=9,
            )
        assert right.stats().payloads_received == 0
        _finish_pair(left, right)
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


def test_drain_keeps_exchange_reusable_across_execution_scopes() -> None:
    left, right, runtime, left_device, right_device = _open_pair(
        slot_count=2,
        timeout_seconds=0.2,
    )
    try:
        for scope in range(3):
            left_payload = f"left-{scope}".encode()
            right_payload = f"right-{scope}".encode()
            right_destination = _Tensor(right_device, bytearray(len(left_payload)))
            left_destination = _Tensor(left_device, bytearray(len(right_payload)))

            left_send = left.send(_Tensor(left_device, bytearray(left_payload)))
            right_send = right.send(_Tensor(right_device, bytearray(right_payload)))
            right_receive = right.receive(right_destination)
            left_receive = left.receive(left_destination)

            assert left_send.sequence == scope
            assert right_send.sequence == scope
            assert right_receive.sequence == scope
            assert left_receive.sequence == scope
            _drain_pair(left, right)

            assert bytes(right_destination.payload) == left_payload
            assert bytes(left_destination.payload) == right_payload
            with pytest.raises(CudaIpcExchangeError, match="stale"):
                left.wait(left_send)
            with pytest.raises(CudaIpcExchangeError, match="stale"):
                right.wait(right_receive)

        assert runtime.synchronized_streams == 12
        _finish_pair(left, right)
        assert runtime.synchronized_streams == 16
    finally:
        left.close()
        right.close()


def test_drain_preserves_prefetched_incoming_data_for_the_next_scope() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(
        slot_count=2,
        timeout_seconds=0.2,
    )
    try:
        first_payload = b"scope-one"
        second_payload = b"scope-two-prefetched"
        first_destination = _Tensor(right_device, bytearray(len(first_payload)))
        second_destination = _Tensor(right_device, bytearray(len(second_payload)))

        left.send(_Tensor(left_device, bytearray(first_payload)))
        first_receive = right.receive(first_destination)
        left.drain()

        left.send(_Tensor(left_device, bytearray(second_payload)))
        right.drain()

        assert bytes(first_destination.payload) == first_payload
        assert bytes(second_destination.payload) == b"\x00" * len(second_payload)
        assert right.incoming_metadata(timeout_seconds=0.2) == b""

        second_receive = right.receive(second_destination)
        assert first_receive.sequence == 0
        assert second_receive.sequence == 1
        left.drain()
        right.drain()
        assert bytes(second_destination.payload) == second_payload

        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_drain_timeout_fails_closed_when_a_local_receive_is_unmatched() -> None:
    left, right, _runtime, _left_device, right_device = _open_pair(
        slot_count=1,
        timeout_seconds=0.02,
    )
    try:
        right.receive(_Tensor(right_device, bytearray(4)))
        with pytest.raises(CudaIpcDeadlineError, match="draining"):
            right.drain()
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            right.poll()
    finally:
        left.close()
        right.close()


def test_drain_rejects_peer_finish_and_fails_closed() -> None:
    left, right, _runtime, _left_device, _right_device = _open_pair(slot_count=1)
    try:
        _inject_peer_message(right, CudaIpcFinishSubmitted())
        with pytest.raises(CudaIpcProtocolError, match="remain reusable"):
            right.drain()
        with pytest.raises(CudaIpcExchangeError, match="fail-closed"):
            right.poll()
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


def test_piggyback_acknowledgements_ride_on_reverse_data_submissions() -> None:
    network = _MemoryControlNetwork()
    left, right, _runtime, left_device, right_device = _open_pair(
        slot_count=3,
        control_network=network,
        piggyback_acknowledgements=True,
    )
    try:
        assert left.piggyback_acknowledgements
        assert right.piggyback_acknowledgements
        left_payload_0 = b"left-0"
        right_payload_0 = b"right-0"
        left_payload_1 = b"left-1"
        right_destination_0 = _Tensor(
            right_device,
            bytearray(len(left_payload_0)),
        )
        left_destination_0 = _Tensor(
            left_device,
            bytearray(len(right_payload_0)),
        )
        right_destination_1 = _Tensor(
            right_device,
            bytearray(len(left_payload_1)),
        )

        left.send(_Tensor(left_device, bytearray(left_payload_0)))
        right.receive(right_destination_0)
        assert right.stats().acknowledgements_sent == 0

        right.send(_Tensor(right_device, bytearray(right_payload_0)))
        right_to_left = [
            message
            for sender, _recipient, message in network.messages
            if sender == right_device.participant
            and isinstance(message, CudaIpcDataSubmitted)
        ]
        assert right_to_left[-1].acknowledgement_through == 0

        left.poll()
        assert left.stats().acknowledgements_received == 1
        assert right.stats().acknowledgements_sent == 1
        assert not any(
            sender == right_device.participant
            and isinstance(message, CudaIpcAcknowledgementSubmitted)
            for sender, _recipient, message in network.messages
        )

        left.receive(left_destination_0)
        left.send(_Tensor(left_device, bytearray(left_payload_1)))
        left_to_right = [
            message
            for sender, _recipient, message in network.messages
            if sender == left_device.participant
            and isinstance(message, CudaIpcDataSubmitted)
        ]
        assert left_to_right[-1].acknowledgement_through == 0

        right.poll()
        assert right.stats().acknowledgements_received == 1
        assert left.stats().acknowledgements_sent == 1
        right.receive(right_destination_1)
        _drain_pair(left, right)

        assert bytes(right_destination_0.payload) == left_payload_0
        assert bytes(left_destination_0.payload) == right_payload_0
        assert bytes(right_destination_1.payload) == left_payload_1
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_cumulative_ack_confirms_prefix_and_waits_for_each_peer_event() -> None:
    runtime = _MemoryRuntime()
    network = _MemoryControlNetwork()
    left, right, _, left_device, right_device = _open_pair(
        slot_count=3,
        runtime=runtime,
        control_network=network,
        piggyback_acknowledgements=True,
    )
    try:
        payloads = [f"left-{index}".encode() for index in range(3)]
        destinations = [
            _Tensor(right_device, bytearray(len(payload))) for payload in payloads
        ]
        for payload, destination in zip(payloads, destinations, strict=True):
            left.send(_Tensor(left_device, bytearray(payload)))
            right.receive(destination)
        assert right.stats().acknowledgements_sent == 0

        right.drain()

        acknowledgements = [
            message
            for sender, _recipient, message in network.messages
            if sender == right_device.participant
            and isinstance(message, CudaIpcAcknowledgementSubmitted)
        ]
        assert acknowledgements == [CudaIpcAcknowledgementSubmitted(sequence=2, slot=2)]
        assert right.stats().acknowledgements_sent == 3

        left.poll()
        assert left.stats().acknowledgements_received == 3
        assert len(runtime.peer_event_waits) == 3
        assert len({id(waited.event) for waited in runtime.peer_event_waits}) == 3
        left.drain()
        assert [bytes(destination.payload) for destination in destinations] == payloads
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_piggyback_backpressure_flushes_both_directions_without_deadlock() -> None:
    left, right, runtime, left_device, right_device = _open_pair(
        slot_count=2,
        timeout_seconds=1.0,
        piggyback_acknowledgements=True,
    )
    try:
        left_payloads = [f"left-{index}".encode() for index in range(3)]
        right_payloads = [f"right-{index}".encode() for index in range(3)]
        left_destinations = [
            _Tensor(left_device, bytearray(len(payload))) for payload in right_payloads
        ]
        right_destinations = [
            _Tensor(right_device, bytearray(len(payload))) for payload in left_payloads
        ]
        for payload in left_payloads[:2]:
            left.send(_Tensor(left_device, bytearray(payload)))
        for payload in right_payloads[:2]:
            right.send(_Tensor(right_device, bytearray(payload)))

        left.receive(left_destinations[0])
        right.receive(right_destinations[0])
        assert left.stats().acknowledgements_sent == 0
        assert right.stats().acknowledgements_sent == 0

        with ThreadPoolExecutor(max_workers=2) as executor:
            left_future = executor.submit(
                left.send,
                _Tensor(left_device, bytearray(left_payloads[2])),
            )
            right_future = executor.submit(
                right.send,
                _Tensor(right_device, bytearray(right_payloads[2])),
            )
            left_third = left_future.result(timeout=3)
            right_third = right_future.result(timeout=3)

        assert left_third.slot == 0
        assert right_third.slot == 0
        for index in (1, 2):
            left.receive(left_destinations[index])
            right.receive(right_destinations[index])
        _drain_pair(left, right)

        assert [bytes(item.payload) for item in left_destinations] == right_payloads
        assert [bytes(item.payload) for item in right_destinations] == left_payloads
        assert len(runtime.peer_event_waits) >= 4
        _finish_pair(left, right)
    finally:
        left.close()
        right.close()


def test_finish_flushes_pending_cumulative_acknowledgement() -> None:
    network = _MemoryControlNetwork()
    left, right, _runtime, left_device, right_device = _open_pair(
        slot_count=1,
        control_network=network,
        piggyback_acknowledgements=True,
    )
    try:
        payload = b"flush-before-finish"
        destination = _Tensor(right_device, bytearray(len(payload)))
        left.send(_Tensor(left_device, bytearray(payload)))
        right.receive(destination)
        assert right.stats().acknowledgements_sent == 0
        assert not any(
            isinstance(message, CudaIpcAcknowledgementSubmitted)
            for _sender, _recipient, message in network.messages
        )

        _finish_pair(left, right)

        assert left.stats().acknowledgements_received == 1
        assert right.stats().acknowledgements_sent == 1
        assert any(
            isinstance(message, CudaIpcAcknowledgementSubmitted)
            and message.sequence == 0
            for _sender, _recipient, message in network.messages
        )
        assert bytes(destination.payload) == payload
    finally:
        left.close()
        right.close()


def test_stream_signal_completion_does_not_acknowledge_over_a_prefix_gap() -> None:
    runtime = _SignalRuntime()
    network = _MemoryControlNetwork()
    left, right, _, _, right_device = _open_pair(
        slot_count=2,
        runtime=runtime,
        control_network=network,
        piggyback_acknowledgements=True,
    )
    try:
        right.receive(
            _Tensor(right_device, bytearray(1)),
            expected_byte_length=1,
        )
        right.receive(
            _Tensor(right_device, bytearray(1)),
            expected_byte_length=1,
        )
        right._incoming_data[1] = CudaIpcDataSubmitted(
            sequence=1,
            slot=1,
            byte_length=1,
        )
        right._complete_signal_receive_pair(1)
        assert right._next_ack_sequence == 0
        right._flush_acknowledgements("test gap")
        assert not any(
            isinstance(message, CudaIpcAcknowledgementSubmitted)
            for _sender, _recipient, message in network.messages
        )

        right._incoming_data[0] = CudaIpcDataSubmitted(
            sequence=0,
            slot=0,
            byte_length=1,
        )
        right._complete_signal_receive_pair(0)
        assert right._next_ack_sequence == 2
        right._flush_acknowledgements("test prefix")
        acknowledgements = [
            message
            for sender, _recipient, message in network.messages
            if sender == right_device.participant
            and isinstance(message, CudaIpcAcknowledgementSubmitted)
        ]
        assert acknowledgements == [CudaIpcAcknowledgementSubmitted(sequence=1, slot=1)]
    finally:
        left.close()
        right.close()


def test_default_exchange_keeps_immediate_acknowledgement_wire_behavior() -> None:
    network = _MemoryControlNetwork()
    left, right, _runtime, left_device, right_device = _open_pair(
        slot_count=1,
        control_network=network,
    )
    try:
        assert not left.piggyback_acknowledgements
        payload = b"legacy"
        destination = _Tensor(right_device, bytearray(len(payload)))
        left.send(_Tensor(left_device, bytearray(payload)))
        right.receive(destination)
        assert right.stats().acknowledgements_sent == 1
        assert any(
            isinstance(message, CudaIpcAcknowledgementSubmitted)
            and message.sequence == 0
            for sender, _recipient, message in network.messages
            if sender == right_device.participant
        )
        assert all(
            message.acknowledgement_through is None
            for sender, _recipient, message in network.messages
            if sender == left_device.participant
            and isinstance(message, CudaIpcDataSubmitted)
        )
        left.poll()
        assert left.stats().acknowledgements_received == 1
        _drain_pair(left, right)
        _finish_pair(left, right)
        assert bytes(destination.payload) == payload
    finally:
        left.close()
        right.close()


def test_piggyback_acknowledgement_ahead_of_submitted_sends_fails_closed() -> None:
    left, right, _runtime, _left_device, _right_device = _open_pair(
        slot_count=2,
        piggyback_acknowledgements=True,
    )
    try:
        _inject_peer_message(
            left,
            CudaIpcAcknowledgementSubmitted(sequence=0, slot=0),
        )
        with pytest.raises(
            CudaIpcProtocolError,
            match="beyond submitted sends",
        ):
            left.poll()
    finally:
        left.close()
        right.close()


def test_piggyback_cumulative_ack_requires_terminal_ring_slot() -> None:
    left, right, _runtime, left_device, _right_device = _open_pair(
        slot_count=2,
        piggyback_acknowledgements=True,
    )
    try:
        left.send(_Tensor(left_device, bytearray(b"zero")))
        left.send(_Tensor(left_device, bytearray(b"one")))
        _inject_peer_message(
            left,
            CudaIpcAcknowledgementSubmitted(sequence=1, slot=0),
        )
        with pytest.raises(CudaIpcProtocolError, match="slot does not match"):
            left.poll()
    finally:
        left.close()
        right.close()


def test_piggyback_duplicate_cumulative_ack_fails_closed() -> None:
    left, right, _runtime, left_device, right_device = _open_pair(
        slot_count=2,
        piggyback_acknowledgements=True,
    )
    try:
        payload = b"payload"
        destination = _Tensor(right_device, bytearray(len(payload)))
        left.send(_Tensor(left_device, bytearray(payload)))
        right.receive(destination)
        acknowledgement = CudaIpcAcknowledgementSubmitted(sequence=0, slot=0)
        _inject_peer_message(left, acknowledgement)
        left.poll()
        assert left.stats().acknowledgements_received == 1
        _inject_peer_message(left, acknowledgement)
        with pytest.raises(CudaIpcProtocolError, match="out-of-order"):
            left.poll()
    finally:
        left.close()
        right.close()


def test_piggyback_data_ack_is_rejected_when_disabled_or_ahead() -> None:
    left, right, _runtime, _left_device, _right_device = _open_pair(slot_count=1)
    try:
        _inject_peer_message(
            right,
            CudaIpcDataSubmitted(
                sequence=0,
                slot=0,
                byte_length=1,
                acknowledgement_through=0,
            ),
        )
        with pytest.raises(CudaIpcProtocolError, match="disabled"):
            right.poll()
    finally:
        left.close()
        right.close()

    left, right, _runtime, _left_device, _right_device = _open_pair(
        slot_count=1,
        piggyback_acknowledgements=True,
    )
    try:
        _inject_peer_message(
            right,
            CudaIpcDataSubmitted(
                sequence=0,
                slot=0,
                byte_length=1,
                acknowledgement_through=0,
            ),
        )
        with pytest.raises(CudaIpcProtocolError, match="beyond submitted sends"):
            right.poll()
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
