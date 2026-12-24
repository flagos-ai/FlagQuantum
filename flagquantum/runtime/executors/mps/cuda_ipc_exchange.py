"""Bounded same-host CUDA IPC exchange for distributed MPS execution.

This module owns protocol state only. A CUDA adapter supplies allocation,
event, stream, and tensor operations through ``CudaIpcRuntime``. The control
plane must preserve FIFO delivery independently in each peer direction.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Generic, Literal, NoReturn, Protocol, TypeVar, Union


class CudaIpcExchangeError(RuntimeError):
    """Base error for a same-host CUDA IPC exchange."""


class CudaIpcSupportError(CudaIpcExchangeError):
    """The endpoints cannot use same-host CUDA IPC."""


class CudaIpcTensorError(CudaIpcExchangeError):
    """A borrowed tensor does not match the receive slot contract."""


class CudaIpcDeadlineError(CudaIpcExchangeError):
    """An exchange operation exceeded its monotonic deadline."""


class CudaIpcProtocolError(CudaIpcExchangeError):
    """A peer violated window, slot, sequence, or lifecycle ordering."""


class CudaIpcIncompleteTransfersError(CudaIpcExchangeError):
    """An exchange finished with undrained transfers."""


class CudaIpcRuntimeError(CudaIpcExchangeError):
    """The injected CUDA runtime or control plane failed."""


class CudaIpcCleanupError(CudaIpcExchangeError):
    """One or more CUDA IPC resources could not be released."""

    def __init__(self, failures: Sequence[str]) -> None:
        self.failures = tuple(failures)
        super().__init__("CUDA IPC cleanup failed: " + "; ".join(self.failures))


MAX_TRANSFER_METADATA_BYTES = 1024


@dataclass(frozen=True)
class CudaIpcDevice:
    """Identity of one CUDA endpoint in a trusted process topology."""

    participant: str
    host_id: str
    device_index: int

    def __post_init__(self) -> None:
        if not self.participant or self.participant.strip() != self.participant:
            raise ValueError("participant must be a non-empty trimmed string")
        if not self.host_id or self.host_id.strip() != self.host_id:
            raise ValueError("host_id must be a non-empty trimmed string")
        if self.device_index < 0:
            raise ValueError("device_index must be non-negative")


@dataclass(frozen=True)
class CudaIpcTensorMetadata:
    """Backend-neutral metadata needed to validate a borrowed tensor."""

    device_index: int
    contiguous: bool
    byte_length: int


@dataclass(frozen=True)
class CudaIpcReceiveWindowOffer:
    """Serialized receiver-owned slots and synchronization objects."""

    slot_count: int
    slot_bytes: int
    memory_handles: tuple[bytes, ...]
    data_event_handles: tuple[bytes, ...]
    acknowledgement_event_handles: tuple[bytes, ...]


@dataclass(frozen=True)
class CudaIpcDataSubmitted:
    """The sender recorded the data event for one receiver-owned slot."""

    sequence: int
    slot: int
    byte_length: int
    metadata: bytes = b""


@dataclass(frozen=True)
class CudaIpcAcknowledgementSubmitted:
    """The receiver consumed one slot and recorded its acknowledgement event."""

    sequence: int
    slot: int


@dataclass(frozen=True)
class CudaIpcFinishSubmitted:
    """One endpoint will publish no more data or acknowledgement messages."""


CudaIpcControlMessage = Union[
    CudaIpcReceiveWindowOffer,
    CudaIpcDataSubmitted,
    CudaIpcAcknowledgementSubmitted,
    CudaIpcFinishSubmitted,
]


class CudaIpcControlPlane(Protocol):
    """Reliable, per-direction FIFO control messages for one peer."""

    def publish(self, peer_participant: str, message: CudaIpcControlMessage) -> None:
        """Publish one message without changing its ordering."""

    def poll(self, peer_participant: str) -> CudaIpcControlMessage | None:
        """Return the next message without blocking, or ``None`` if unavailable."""


TensorT = TypeVar("TensorT", contravariant=True)
AllocationT = TypeVar("AllocationT")
ImportedMemoryT = TypeVar("ImportedMemoryT")
LocalEventT = TypeVar("LocalEventT")
PeerEventT = TypeVar("PeerEventT")
StreamT = TypeVar("StreamT")
_RuntimeStreamT = TypeVar("_RuntimeStreamT", contravariant=True)
_ResultT = TypeVar("_ResultT")


class CudaIpcRuntime(
    Protocol[
        TensorT,
        AllocationT,
        ImportedMemoryT,
        LocalEventT,
        PeerEventT,
        _RuntimeStreamT,
    ]
):
    """Operations required from a real CUDA IPC adapter.

    ``TensorT`` is borrowed for the duration of an asynchronous copy and its
    completion wait. The adapter must preserve its allocation lifetime until
    the exchange reports completion. Exported handles are portable bytes.
    """

    def validate_peer(self, local: CudaIpcDevice, peer: CudaIpcDevice) -> None:
        """Raise if CUDA IPC is unavailable for these same-host endpoints."""

    def tensor_metadata(self, tensor: TensorT) -> CudaIpcTensorMetadata:
        """Inspect a borrowed tensor without changing its layout or device."""

    def allocate(self, device: CudaIpcDevice, byte_length: int) -> AllocationT:
        """Allocate one receiver-owned slot."""

    def export_allocation(self, allocation: AllocationT) -> bytes:
        """Export a slot allocation as an IPC-compatible handle."""

    def release_allocation(self, allocation: AllocationT) -> None:
        """Release one local slot allocation."""

    def import_allocation(
        self, handle: bytes, device: CudaIpcDevice
    ) -> ImportedMemoryT:
        """Map a peer-owned slot into the local CUDA address space."""

    def release_imported_allocation(self, memory: ImportedMemoryT) -> None:
        """Unmap one peer-owned slot."""

    def create_event(self, device: CudaIpcDevice) -> LocalEventT:
        """Create one interprocess-capable local event."""

    def export_event(self, event: LocalEventT) -> bytes:
        """Export a local event as an IPC-compatible handle."""

    def release_local_event(self, event: LocalEventT) -> None:
        """Destroy one local event."""

    def open_event(self, handle: bytes, device: CudaIpcDevice) -> PeerEventT:
        """Open a peer event on the local device."""

    def release_peer_event(self, event: PeerEventT) -> None:
        """Close one opened peer event."""

    def copy_to_peer(
        self,
        source: TensorT,
        destination: ImportedMemoryT,
        byte_length: int,
        stream: _RuntimeStreamT,
    ) -> None:
        """Enqueue a copy from a borrowed source tensor into a peer slot."""

    def copy_from_allocation(
        self,
        source: AllocationT,
        destination: TensorT,
        byte_length: int,
        stream: _RuntimeStreamT,
    ) -> None:
        """Enqueue a copy from a local receive slot into a borrowed tensor."""

    def record_local_event(self, event: LocalEventT, stream: _RuntimeStreamT) -> None:
        """Enqueue a record on a local event."""

    def record_peer_event(self, event: PeerEventT, stream: _RuntimeStreamT) -> None:
        """Enqueue a record on an opened peer event."""

    def wait_local_event(self, stream: _RuntimeStreamT, event: LocalEventT) -> None:
        """Enqueue a stream wait on a local event."""

    def wait_peer_event(self, stream: _RuntimeStreamT, event: PeerEventT) -> None:
        """Enqueue a stream wait on an opened peer event."""

    def synchronize_local_event(self, event: LocalEventT) -> None:
        """Wait until a local event record completes."""

    def synchronize_stream(self, stream: _RuntimeStreamT) -> None:
        """Wait until all work previously enqueued on a stream completes."""


@dataclass(frozen=True)
class CudaIpcExchangeStats:
    """Local CUDA IPC counters, separate from NCCL and remote statistics."""

    payloads_sent: int
    payloads_received: int
    payload_bytes_sent: int
    payload_bytes_received: int
    acknowledgements_sent: int
    acknowledgements_received: int
    backpressure_waits: int
    host_wait_seconds: float


@dataclass
class _MutableStats:
    payloads_sent: int = 0
    payloads_received: int = 0
    payload_bytes_sent: int = 0
    payload_bytes_received: int = 0
    acknowledgements_sent: int = 0
    acknowledgements_received: int = 0
    backpressure_waits: int = 0
    host_wait_seconds: float = 0.0

    def snapshot(self) -> CudaIpcExchangeStats:
        return CudaIpcExchangeStats(
            payloads_sent=self.payloads_sent,
            payloads_received=self.payloads_received,
            payload_bytes_sent=self.payload_bytes_sent,
            payload_bytes_received=self.payload_bytes_received,
            acknowledgements_sent=self.acknowledgements_sent,
            acknowledgements_received=self.acknowledgements_received,
            backpressure_waits=self.backpressure_waits,
            host_wait_seconds=self.host_wait_seconds,
        )


@dataclass(frozen=True)
class CudaIpcTransfer:
    """Opaque lifecycle-bound ticket for one enqueued send or receive."""

    sequence: int
    slot: int
    kind: Literal["send", "receive"]
    _owner: object = field(repr=False, compare=False)


@dataclass
class _TransferRecord:
    ticket: CudaIpcTransfer
    acknowledged: bool = False
    completed: bool = False


def _positive_finite(value: float, name: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _attach_cleanup_context(error: BaseException, cleanup: BaseException) -> None:
    note = f"CUDA IPC cleanup also failed: {cleanup}"
    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(note)
        return
    existing = getattr(error, "__flagquantum_cuda_ipc_cleanup__", ())
    setattr(error, "__flagquantum_cuda_ipc_cleanup__", (*existing, note))


class CudaIpcExchange(
    Generic[
        TensorT,
        AllocationT,
        ImportedMemoryT,
        LocalEventT,
        PeerEventT,
        StreamT,
    ]
):
    """One explicitly enabled bidirectional same-host CUDA IPC link."""

    def __init__(
        self,
        runtime: CudaIpcRuntime[
            TensorT,
            AllocationT,
            ImportedMemoryT,
            LocalEventT,
            PeerEventT,
            StreamT,
        ],
        control_plane: CudaIpcControlPlane,
        local: CudaIpcDevice,
        peer: CudaIpcDevice,
        send_stream: StreamT,
        receive_stream: StreamT,
        *,
        slot_count: int,
        slot_bytes: int,
        timeout_seconds: float = 30.0,
        poll_interval_seconds: float = 0.001,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if slot_count <= 0:
            raise ValueError("slot_count must be positive")
        if slot_bytes <= 0:
            raise ValueError("slot_bytes must be positive")
        if local.host_id != peer.host_id:
            raise CudaIpcSupportError(
                "CUDA IPC requires both endpoints on the same host: "
                f"local={local.host_id}, peer={peer.host_id}"
            )
        if local.participant == peer.participant:
            raise CudaIpcProtocolError("a peer link requires distinct participants")

        self._runtime = runtime
        self._control_plane = control_plane
        self._local = local
        self._peer = peer
        self._send_stream = send_stream
        self._receive_stream = receive_stream
        self._slot_count = slot_count
        self._slot_bytes = slot_bytes
        self._timeout_seconds = _positive_finite(timeout_seconds, "timeout_seconds")
        self._poll_interval_seconds = _positive_finite(
            poll_interval_seconds, "poll_interval_seconds"
        )
        self._clock = clock
        self._sleep = sleep
        self._state: Literal["open", "failed", "closed"] = "open"
        self._finished = False
        self._drained = False
        self._peer_finished = False
        self._finish_published = False
        self._released = False
        self._cleanup_error: CudaIpcCleanupError | None = None
        self._resources: list[tuple[str, Callable[[], None]]] = []
        self._stats = _MutableStats()
        self._owner = object()

        self._local_allocations: list[AllocationT] = []
        self._local_data_events: list[LocalEventT] = []
        self._local_ack_events: list[LocalEventT] = []
        self._peer_memory: list[ImportedMemoryT] = []
        self._peer_data_events: list[PeerEventT] = []
        self._peer_ack_events: list[PeerEventT] = []

        self._next_send_sequence = 0
        self._next_receive_sequence = 0
        self._next_ack_sequence = 0
        self._next_incoming_data_sequence = 0
        self._next_received_ack_sequence = 0
        self._send_records: dict[int, _TransferRecord] = {}
        self._receive_records: dict[int, _TransferRecord] = {}
        self._receive_destinations: dict[int, tuple[TensorT, int, bytes | None]] = {}
        self._incoming_data: dict[int, CudaIpcDataSubmitted] = {}
        self._send_slot_sequences: list[int | None] = [None] * self._slot_count
        self._incoming_slot_sequences: list[int | None] = [None] * self._slot_count

        try:
            self._open_window()
        except BaseException as exc:
            try:
                self.close()
            except CudaIpcCleanupError as cleanup:
                _attach_cleanup_context(exc, cleanup)
            raise

    @property
    def slot_count(self) -> int:
        """Number of receiver-owned slots in each direction."""
        return self._slot_count

    @property
    def slot_bytes(self) -> int:
        """Fixed byte length of every exchange slot."""
        return self._slot_bytes

    @property
    def send_stream(self) -> StreamT:
        """Stream that enqueues copies into peer-owned receive slots."""
        return self._send_stream

    @property
    def receive_stream(self) -> StreamT:
        """Stream that enqueues copies from local receive slots."""
        return self._receive_stream

    def stats(self) -> CudaIpcExchangeStats:
        """Return a snapshot of local CUDA IPC statistics."""
        return self._stats.snapshot()

    def poll(self) -> None:
        """Process currently available control messages without blocking."""
        self._require_operational("poll")
        self._pump_control()

    def send(
        self,
        source: TensorT,
        *,
        metadata: bytes = b"",
        timeout_seconds: float | None = None,
    ) -> CudaIpcTransfer:
        """Enqueue one source tensor into an acknowledged peer-owned slot."""
        self._require_operational("send")
        tensor_metadata = self._tensor_metadata("inspect send source", source)
        if not tensor_metadata.contiguous:
            raise CudaIpcTensorError("CUDA IPC send source must be contiguous")
        if tensor_metadata.device_index != self._local.device_index:
            raise CudaIpcTensorError(
                "CUDA IPC send source must be on the local device: "
                f"expected={self._local.device_index}, "
                f"actual={tensor_metadata.device_index}"
            )
        byte_length = tensor_metadata.byte_length
        if byte_length <= 0 or byte_length > self._slot_bytes:
            raise CudaIpcTensorError(
                "CUDA IPC send byte length must fit one slot: "
                f"byte_length={byte_length}, slot_bytes={self._slot_bytes}"
            )
        if not isinstance(metadata, bytes):
            raise CudaIpcTensorError("CUDA IPC transfer metadata must be bytes")
        if len(metadata) > MAX_TRANSFER_METADATA_BYTES:
            raise CudaIpcTensorError(
                "CUDA IPC transfer metadata exceeds the configured bound: "
                f"byte_length={len(metadata)}, "
                f"maximum={MAX_TRANSFER_METADATA_BYTES}"
            )

        duration = self._timeout_seconds
        if timeout_seconds is not None:
            duration = _positive_finite(timeout_seconds, "timeout_seconds")
        deadline = self._deadline(duration, "an acknowledged peer receive slot")
        wait_started: float | None = None
        while True:
            self._pump_control()
            if self._peer_finished:
                raise CudaIpcExchangeError("cannot send after peer finished")
            slot = self._available_send_slot()
            if slot is not None:
                break
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise CudaIpcDeadlineError(
                    "timed out waiting for an acknowledged CUDA IPC receive slot"
                )
            if wait_started is None:
                wait_started = self._clock()
            self._stats.backpressure_waits += 1
            self._sleep(min(self._poll_interval_seconds, remaining))
        if wait_started is not None:
            self._stats.host_wait_seconds += max(0.0, self._clock() - wait_started)

        sequence = self._next_send_sequence
        self._next_send_sequence += 1
        self._runtime_call(
            f"copy send sequence {sequence} into peer slot {slot}",
            partial(
                self._runtime.copy_to_peer,
                source,
                self._peer_memory[slot],
                byte_length,
                self._send_stream,
            ),
        )
        self._runtime_call(
            f"record peer data event for send sequence {sequence}",
            partial(
                self._runtime.record_peer_event,
                self._peer_data_events[slot],
                self._send_stream,
            ),
        )
        submission = CudaIpcDataSubmitted(
            sequence=sequence,
            slot=slot,
            byte_length=byte_length,
            metadata=metadata,
        )
        self._control_call(
            f"publish data submission for send sequence {sequence}",
            partial(self._control_plane.publish, self._peer.participant, submission),
        )

        ticket = CudaIpcTransfer(
            sequence=sequence,
            slot=slot,
            kind="send",
            _owner=self._owner,
        )
        self._send_records[sequence] = _TransferRecord(ticket=ticket)
        self._send_slot_sequences[slot] = sequence
        self._stats.payloads_sent += 1
        self._stats.payload_bytes_sent += byte_length
        return ticket

    def receive(
        self,
        destination: TensorT,
        *,
        expected_metadata: bytes | None = None,
    ) -> CudaIpcTransfer:
        """Register a borrowed destination for the next ordered payload."""
        self._require_operational("receive")
        self._pump_control()
        if self._peer_finished:
            raise CudaIpcExchangeError("cannot receive after peer finished")
        tensor_metadata = self._tensor_metadata(
            "inspect receive destination",
            destination,
        )
        if not tensor_metadata.contiguous:
            raise CudaIpcTensorError("CUDA IPC receive destination must be contiguous")
        if tensor_metadata.device_index != self._local.device_index:
            raise CudaIpcTensorError(
                "CUDA IPC receive destination must be on the local device: "
                f"expected={self._local.device_index}, "
                f"actual={tensor_metadata.device_index}"
            )
        if tensor_metadata.byte_length <= 0:
            raise CudaIpcTensorError(
                "CUDA IPC receive destination must have positive byte length"
            )
        if expected_metadata is not None:
            if not isinstance(expected_metadata, bytes):
                raise CudaIpcTensorError(
                    "CUDA IPC expected transfer metadata must be bytes or None"
                )
            if len(expected_metadata) > MAX_TRANSFER_METADATA_BYTES:
                raise CudaIpcTensorError(
                    "CUDA IPC expected transfer metadata exceeds the configured "
                    "bound: "
                    f"byte_length={len(expected_metadata)}, "
                    f"maximum={MAX_TRANSFER_METADATA_BYTES}"
                )

        sequence = self._next_receive_sequence
        self._next_receive_sequence += 1
        ticket = CudaIpcTransfer(
            sequence=sequence,
            slot=sequence % self._slot_count,
            kind="receive",
            _owner=self._owner,
        )
        self._receive_records[sequence] = _TransferRecord(ticket=ticket)
        self._receive_destinations[sequence] = (
            destination,
            tensor_metadata.byte_length,
            expected_metadata,
        )
        self._advance_incoming()
        return ticket

    def incoming_metadata(self, *, timeout_seconds: float | None = None) -> bytes:
        """Wait for, but do not consume, metadata for the next ordered payload."""
        self._require_operational("inspect incoming transfer metadata")
        duration = self._timeout_seconds
        if timeout_seconds is not None:
            duration = _positive_finite(timeout_seconds, "timeout_seconds")
        deadline = self._deadline(duration, "incoming transfer metadata")
        while True:
            self._pump_control()
            message = self._incoming_data.get(self._next_ack_sequence)
            if message is not None:
                return message.metadata
            if self._peer_finished:
                raise CudaIpcExchangeError(
                    "peer finished before publishing the next incoming payload"
                )
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise CudaIpcDeadlineError(
                    "timed out waiting for incoming CUDA IPC transfer metadata"
                )
            started = self._clock()
            self._sleep(min(self._poll_interval_seconds, remaining))
            self._stats.host_wait_seconds += max(0.0, self._clock() - started)

    def wait(
        self,
        transfer: CudaIpcTransfer,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Wait for protocol acknowledgement and host-visible data completion."""
        self._require_operational("wait for a transfer")
        record = self._validate_transfer(transfer)
        self._wait_until_acknowledged(transfer, record, timeout_seconds)

        stream = self._send_stream if transfer.kind == "send" else self._receive_stream
        self._runtime_call(
            f"synchronize {transfer.kind} transfer {transfer.sequence}",
            partial(self._runtime.synchronize_stream, stream),
        )
        self._complete_transfer(transfer)

    def wait_for_enqueue(
        self,
        transfer: CudaIpcTransfer,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Wait for protocol acknowledgement without synchronizing a CUDA stream.

        A completed receive has enqueued its slot read and acknowledgement on the
        receive stream. Callers must order their consuming stream after
        :attr:`receive_stream` and protect borrowed allocations until that work
        completes. A completed send has reached its peer; the send stream still
        needs ordinary stream ordering for later slot reuse.
        """
        self._require_operational("wait for a transfer to be enqueued")
        record = self._validate_transfer(transfer)
        self._wait_until_acknowledged(transfer, record, timeout_seconds)
        self._complete_transfer(transfer)

    def _wait_until_acknowledged(
        self,
        transfer: CudaIpcTransfer,
        record: _TransferRecord,
        timeout_seconds: float | None,
    ) -> None:
        duration = self._timeout_seconds
        if timeout_seconds is not None:
            duration = _positive_finite(timeout_seconds, "timeout_seconds")
        deadline = self._deadline(
            duration, f"{transfer.kind} transfer {transfer.sequence}"
        )
        while not record.acknowledged:
            self._pump_control()
            self._advance_incoming()
            if record.acknowledged:
                return
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise CudaIpcDeadlineError(
                    f"timed out waiting for {transfer.kind} transfer "
                    f"sequence {transfer.sequence}"
                )
            started = self._clock()
            self._sleep(min(self._poll_interval_seconds, remaining))
            self._stats.host_wait_seconds += max(0.0, self._clock() - started)

    def _complete_transfer(self, transfer: CudaIpcTransfer) -> None:
        records = (
            self._send_records if transfer.kind == "send" else self._receive_records
        )
        record = records[transfer.sequence]
        record.completed = True
        if transfer.kind == "send":
            self._send_records.pop(transfer.sequence, None)
        else:
            self._receive_records.pop(transfer.sequence, None)
            self._receive_destinations.pop(transfer.sequence, None)

    def finish(self) -> None:
        """Drain transfers, synchronize both streams, and exchange shutdown."""
        self._require_open("finish")
        if self._finished and self._drained:
            return
        self._finished = True
        deadline = self._deadline(self._timeout_seconds, "finish exchange")

        while True:
            self._pump_control(stop_after_peer_finish=True)
            self._advance_incoming()
            unmatched = sorted(
                sequence
                for sequence in self._incoming_data
                if sequence not in self._receive_destinations
            )
            if unmatched:
                self._incomplete_failure(
                    "peer data submission has no matching receive: "
                    f"sequences={unmatched}"
                )

            if not self._finish_published:
                sends_acked = all(
                    record.acknowledged for record in self._send_records.values()
                )
                receives_acked = all(
                    record.acknowledged for record in self._receive_records.values()
                )
                if sends_acked and receives_acked:
                    self._runtime_call(
                        "synchronize CUDA IPC send stream before finish",
                        partial(
                            self._runtime.synchronize_stream,
                            self._send_stream,
                        ),
                    )
                    self._runtime_call(
                        "synchronize CUDA IPC receive stream before finish",
                        partial(
                            self._runtime.synchronize_stream,
                            self._receive_stream,
                        ),
                    )
                    for record in self._send_records.values():
                        record.completed = True
                    for record in self._receive_records.values():
                        record.completed = True
                    self._send_records.clear()
                    self._receive_records.clear()
                    self._receive_destinations.clear()
                    if any(
                        sequence is not None for sequence in self._send_slot_sequences
                    ) or any(
                        sequence is not None
                        for sequence in self._incoming_slot_sequences
                    ):
                        self._protocol_failure(
                            "finish found active slots without matching transfers"
                        )
                    finish = CudaIpcFinishSubmitted()
                    self._control_call(
                        "publish CUDA IPC finish",
                        partial(
                            self._control_plane.publish,
                            self._peer.participant,
                            finish,
                        ),
                    )
                    self._finish_published = True

            if self._finish_published and self._peer_finished:
                self._drained = True
                return
            if self._peer_finished and not self._finish_published:
                self._protocol_failure(
                    "peer finished before local transfers were acknowledged"
                )

            remaining = deadline - self._clock()
            if remaining <= 0:
                raise CudaIpcDeadlineError(
                    "timed out finishing CUDA IPC exchange: "
                    f"pending={self._pending_description() or 'peer finish'}"
                )
            started = self._clock()
            self._sleep(min(self._poll_interval_seconds, remaining))
            self._stats.host_wait_seconds += max(0.0, self._clock() - started)

    def close(self) -> None:
        """Release every acquired resource and preserve cleanup failures."""
        if self._released:
            if self._cleanup_error is not None:
                raise self._cleanup_error
            return
        self._released = True
        failures: list[str] = []
        for label, release in reversed(self._resources):
            try:
                release()
            except Exception as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")
        self._resources.clear()
        self._state = "closed"
        if failures:
            self._cleanup_error = CudaIpcCleanupError(failures)
            raise self._cleanup_error

    def __enter__(
        self,
    ) -> CudaIpcExchange[
        TensorT,
        AllocationT,
        ImportedMemoryT,
        LocalEventT,
        PeerEventT,
        StreamT,
    ]:
        self._require_open("enter context")
        return self

    def __exit__(
        self,
        exc_type: object,
        exc: BaseException | None,
        tb: object,
    ) -> Literal[False]:
        if exc is not None:
            pending = self._pending_description()
            if pending:
                _attach_cleanup_context(
                    exc,
                    CudaIpcIncompleteTransfersError(
                        f"context exited with unfinished transfers: {pending}"
                    ),
                )
            try:
                self.close()
            except CudaIpcCleanupError as cleanup:
                _attach_cleanup_context(exc, cleanup)
            return False

        finish_error: CudaIpcExchangeError | None = None
        try:
            self.finish()
        except CudaIpcExchangeError as error:
            finish_error = error
        close_error: CudaIpcCleanupError | None = None
        try:
            self.close()
        except CudaIpcCleanupError as error:
            close_error = error
        if finish_error is not None and close_error is not None:
            _attach_cleanup_context(finish_error, close_error)
        if finish_error is not None:
            raise finish_error
        if close_error is not None:
            raise close_error
        return False

    def _open_window(self) -> None:
        try:
            self._runtime_call(
                "validate same-host CUDA IPC support",
                partial(self._runtime.validate_peer, self._local, self._peer),
            )
        except CudaIpcRuntimeError as exc:
            raise CudaIpcSupportError(
                f"CUDA IPC capability check failed for peer={self._peer.participant}"
            ) from exc

        for slot in range(self._slot_count):
            allocation = self._runtime_call(
                f"allocate receive slot {slot}",
                partial(self._runtime.allocate, self._local, self._slot_bytes),
            )
            self._local_allocations.append(allocation)
            self._add_resource(
                f"local receive allocation slot={slot}",
                partial(self._runtime.release_allocation, allocation),
            )
            local_data = self._runtime_call(
                f"create data event slot {slot}",
                partial(self._runtime.create_event, self._local),
            )
            self._local_data_events.append(local_data)
            self._add_resource(
                f"local data event slot={slot}",
                partial(self._runtime.release_local_event, local_data),
            )
            local_ack = self._runtime_call(
                f"create acknowledgement event slot {slot}",
                partial(self._runtime.create_event, self._local),
            )
            self._local_ack_events.append(local_ack)
            self._add_resource(
                f"local acknowledgement event slot={slot}",
                partial(self._runtime.release_local_event, local_ack),
            )

        offers = self._runtime_call(
            "export receiver window",
            self._make_offer,
        )
        self._control_call(
            "publish receiver window offer",
            partial(self._control_plane.publish, self._peer.participant, offers),
        )
        remote_offer = self._poll_offer(
            self._deadline(self._timeout_seconds, "receive window offer")
        )
        self._validate_offer(remote_offer)

        for slot, handle in enumerate(remote_offer.memory_handles):
            memory = self._runtime_call(
                f"import peer receive allocation slot {slot}",
                partial(
                    self._runtime.import_allocation,
                    handle,
                    self._local,
                ),
            )
            self._peer_memory.append(memory)
            self._add_resource(
                f"peer receive allocation slot={slot}",
                partial(self._runtime.release_imported_allocation, memory),
            )
        for slot, handle in enumerate(remote_offer.data_event_handles):
            event = self._runtime_call(
                f"open peer data event slot {slot}",
                partial(self._runtime.open_event, handle, self._local),
            )
            self._peer_data_events.append(event)
            self._add_resource(
                f"peer data event slot={slot}",
                partial(self._runtime.release_peer_event, event),
            )
        for slot, handle in enumerate(remote_offer.acknowledgement_event_handles):
            event = self._runtime_call(
                f"open peer acknowledgement event slot {slot}",
                partial(self._runtime.open_event, handle, self._local),
            )
            self._peer_ack_events.append(event)
            self._add_resource(
                f"peer acknowledgement event slot={slot}",
                partial(self._runtime.release_peer_event, event),
            )

    def _make_offer(self) -> CudaIpcReceiveWindowOffer:
        return CudaIpcReceiveWindowOffer(
            slot_count=self._slot_count,
            slot_bytes=self._slot_bytes,
            memory_handles=tuple(
                self._runtime.export_allocation(allocation)
                for allocation in self._local_allocations
            ),
            data_event_handles=tuple(
                self._runtime.export_event(event) for event in self._local_data_events
            ),
            acknowledgement_event_handles=tuple(
                self._runtime.export_event(event) for event in self._local_ack_events
            ),
        )

    def _poll_offer(self, deadline: float) -> CudaIpcReceiveWindowOffer:
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise CudaIpcDeadlineError(
                    f"timed out waiting for peer={self._peer.participant} "
                    "receive window offer"
                )
            message = self._control_call(
                "poll receive window offer",
                partial(self._control_plane.poll, self._peer.participant),
            )
            if message is not None:
                if not isinstance(message, CudaIpcReceiveWindowOffer):
                    self._protocol_failure(
                        "expected receive window offer, received "
                        f"{type(message).__name__}"
                    )
                return message
            self._sleep(min(self._poll_interval_seconds, remaining))

    def _validate_offer(self, offer: CudaIpcReceiveWindowOffer) -> None:
        if offer.slot_count != self._slot_count or offer.slot_bytes != self._slot_bytes:
            self._protocol_failure(
                "receive window dimensions do not match: "
                f"expected=({self._slot_count},{self._slot_bytes}), "
                f"actual=({offer.slot_count},{offer.slot_bytes})"
            )
        collections = (
            ("memory", offer.memory_handles),
            ("data event", offer.data_event_handles),
            ("acknowledgement event", offer.acknowledgement_event_handles),
        )
        for label, handles in collections:
            if len(handles) != self._slot_count or any(
                not isinstance(handle, bytes) or not handle for handle in handles
            ):
                self._protocol_failure(
                    f"{label} handles must contain {self._slot_count} "
                    "non-empty byte strings"
                )

    def _runtime_call(
        self,
        operation: str,
        action: Callable[[], _ResultT],
    ) -> _ResultT:
        try:
            return action()
        except Exception as exc:
            self._state = "failed"
            raise CudaIpcRuntimeError(
                f"{operation} failed: {type(exc).__name__}: {exc}"
            ) from exc

    def _control_call(
        self,
        operation: str,
        action: Callable[[], _ResultT],
    ) -> _ResultT:
        try:
            return action()
        except Exception as exc:
            self._state = "failed"
            raise CudaIpcRuntimeError(
                f"{operation} failed: {type(exc).__name__}: {exc}"
            ) from exc

    def _add_resource(self, label: str, release: Callable[[], None]) -> None:
        self._resources.append((label, release))

    def _deadline(self, timeout_seconds: float, _operation: str) -> float:
        duration = _positive_finite(timeout_seconds, "timeout_seconds")
        return self._clock() + duration

    def _protocol_failure(self, message: str) -> NoReturn:
        self._state = "failed"
        raise CudaIpcProtocolError(message)

    def _incomplete_failure(self, message: str) -> NoReturn:
        self._state = "failed"
        raise CudaIpcIncompleteTransfersError(message)

    def _require_open(self, action: str) -> None:
        if self._state == "closed":
            raise CudaIpcExchangeError(f"cannot {action} after close")
        if self._state == "failed":
            raise CudaIpcExchangeError(f"cannot {action} after fail-closed error")

    def _require_operational(self, action: str) -> None:
        self._require_open(action)
        if self._finished:
            raise CudaIpcExchangeError(f"cannot {action} after finish")

    def _validate_transfer(self, transfer: CudaIpcTransfer) -> _TransferRecord:
        if (
            not isinstance(transfer, CudaIpcTransfer)
            or transfer._owner is not self._owner
        ):
            raise CudaIpcExchangeError(
                "transfer ticket does not belong to this CUDA IPC exchange"
            )
        records = (
            self._send_records if transfer.kind == "send" else self._receive_records
        )
        record = records.get(transfer.sequence)
        if (
            record is None
            or record.ticket is not transfer
            or record.completed
            or record.ticket.kind != transfer.kind
            or record.ticket.slot != transfer.slot
        ):
            raise CudaIpcExchangeError(
                f"CUDA IPC {transfer.kind} ticket sequence {transfer.sequence} "
                "is unknown, stale, or from an earlier lifecycle"
            )
        return record

    def _tensor_metadata(
        self, operation: str, tensor: TensorT
    ) -> CudaIpcTensorMetadata:
        return self._runtime_call(
            operation,
            partial(self._runtime.tensor_metadata, tensor),
        )

    def _available_send_slot(self) -> int | None:
        slot = self._next_send_sequence % self._slot_count
        if self._send_slot_sequences[slot] is None:
            return slot
        return None

    def _pump_control(self, *, stop_after_peer_finish: bool = False) -> None:
        while True:
            message = self._control_call(
                "poll CUDA IPC control plane",
                partial(self._control_plane.poll, self._peer.participant),
            )
            if message is None:
                return
            if isinstance(message, CudaIpcDataSubmitted):
                self._accept_data_submission(message)
            elif isinstance(message, CudaIpcAcknowledgementSubmitted):
                self._accept_acknowledgement(message)
            elif isinstance(message, CudaIpcFinishSubmitted):
                self._accept_peer_finish(message)
                if stop_after_peer_finish:
                    return
            elif isinstance(message, CudaIpcReceiveWindowOffer):
                self._protocol_failure(
                    "received a duplicate receive window offer after startup"
                )
            else:
                self._protocol_failure(
                    "received unknown CUDA IPC control message "
                    f"{type(message).__name__}"
                )

    def _accept_peer_finish(self, message: CudaIpcFinishSubmitted) -> None:
        del message
        if self._peer_finished:
            self._protocol_failure("received duplicate peer finish message")
        self._peer_finished = True

    def _accept_data_submission(self, message: CudaIpcDataSubmitted) -> None:
        if self._peer_finished:
            self._protocol_failure("received data submission after peer finish")
        if message.sequence != self._next_incoming_data_sequence:
            self._protocol_failure(
                "out-of-order data submission: "
                f"expected={self._next_incoming_data_sequence}, "
                f"actual={message.sequence}"
            )
        if not 1 <= message.byte_length <= self._slot_bytes:
            self._protocol_failure(
                "invalid data submission byte length: "
                f"sequence={message.sequence}, byte_length={message.byte_length}, "
                f"slot_bytes={self._slot_bytes}"
            )
        if not 0 <= message.slot < self._slot_count:
            self._protocol_failure(
                f"data submission slot out of range: slot={message.slot}"
            )
        expected_slot = message.sequence % self._slot_count
        if message.slot != expected_slot:
            self._protocol_failure(
                "data submission does not follow the receive-window ring: "
                f"sequence={message.sequence}, expected_slot={expected_slot}, "
                f"actual_slot={message.slot}"
            )
        if self._incoming_slot_sequences[message.slot] is not None:
            self._protocol_failure(
                "peer reused a receive slot before local acknowledgement: "
                f"slot={message.slot}, "
                f"active_sequence={self._incoming_slot_sequences[message.slot]}, "
                f"new_sequence={message.sequence}"
            )
        self._incoming_slot_sequences[message.slot] = message.sequence
        self._incoming_data[message.sequence] = message
        self._next_incoming_data_sequence += 1
        self._advance_incoming()

    def _accept_acknowledgement(self, message: CudaIpcAcknowledgementSubmitted) -> None:
        if self._peer_finished:
            self._protocol_failure("received acknowledgement after peer finish")
        if message.sequence != self._next_received_ack_sequence:
            self._protocol_failure(
                "out-of-order acknowledgement: "
                f"expected={self._next_received_ack_sequence}, "
                f"actual={message.sequence}"
            )
        if not 0 <= message.slot < self._slot_count:
            self._protocol_failure(
                f"acknowledgement slot out of range: slot={message.slot}"
            )
        record = self._send_records.get(message.sequence)
        if (
            record is None
            or record.ticket.kind != "send"
            or record.ticket.slot != message.slot
            or record.acknowledged
        ):
            self._protocol_failure(
                "acknowledgement does not match an active send: "
                f"sequence={message.sequence}, slot={message.slot}"
            )
        self._runtime_call(
            f"wait for peer acknowledgement sequence {message.sequence}",
            partial(
                self._runtime.wait_peer_event,
                self._send_stream,
                self._peer_ack_events[message.slot],
            ),
        )
        record.acknowledged = True
        self._send_slot_sequences[message.slot] = None
        self._next_received_ack_sequence += 1
        self._stats.acknowledgements_received += 1

    def _advance_incoming(self) -> None:
        while True:
            sequence = self._next_ack_sequence
            message = self._incoming_data.get(sequence)
            destination_entry = self._receive_destinations.get(sequence)
            record = self._receive_records.get(sequence)
            if message is None or destination_entry is None or record is None:
                return

            destination, capacity, expected_metadata = destination_entry
            if expected_metadata is not None and message.metadata != expected_metadata:
                self._state = "failed"
                raise CudaIpcProtocolError(
                    "received transfer metadata does not match the expected "
                    f"metadata: sequence={sequence}"
                )
            if message.byte_length > capacity:
                self._state = "failed"
                raise CudaIpcTensorError(
                    "receive destination is smaller than the submitted payload: "
                    f"sequence={sequence}, byte_length={message.byte_length}, "
                    f"destination_bytes={capacity}"
                )
            self._runtime_call(
                f"wait for peer data event sequence {sequence}",
                partial(
                    self._runtime.wait_local_event,
                    self._receive_stream,
                    self._local_data_events[message.slot],
                ),
            )
            self._runtime_call(
                f"copy received sequence {sequence} from local slot {message.slot}",
                partial(
                    self._runtime.copy_from_allocation,
                    self._local_allocations[message.slot],
                    destination,
                    message.byte_length,
                    self._receive_stream,
                ),
            )
            self._runtime_call(
                f"record acknowledgement event sequence {sequence}",
                partial(
                    self._runtime.record_local_event,
                    self._local_ack_events[message.slot],
                    self._receive_stream,
                ),
            )
            acknowledgement = CudaIpcAcknowledgementSubmitted(
                sequence=sequence,
                slot=message.slot,
            )
            self._control_call(
                f"publish acknowledgement sequence {sequence}",
                partial(
                    self._control_plane.publish,
                    self._peer.participant,
                    acknowledgement,
                ),
            )
            del self._incoming_data[sequence]
            self._incoming_slot_sequences[message.slot] = None
            record.acknowledged = True
            self._next_ack_sequence += 1
            self._stats.payloads_received += 1
            self._stats.payload_bytes_received += message.byte_length
            self._stats.acknowledgements_sent += 1

    def _pending_description(self) -> str:
        parts: list[str] = []
        if self._send_records:
            parts.append(f"sends={sorted(self._send_records)}")
        if self._receive_records:
            parts.append(f"receives={sorted(self._receive_records)}")
        if self._incoming_data:
            parts.append(f"incoming={sorted(self._incoming_data)}")
        return ", ".join(parts)
