"""Bounded same-host CUDA IPC exchange for distributed MPS execution.

This module owns protocol state only. A CUDA adapter supplies allocation,
event, stream, and tensor operations through ``CudaIpcRuntime``. The control
plane must preserve FIFO delivery independently in each peer direction.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Generic, Literal, NoReturn, TypeVar, cast

from flagquantum.runtime.executors.mps.cuda_ipc_contract import (
    MAX_TRANSFER_METADATA_BYTES,
    AllocationT,
    CudaIpcAcknowledgementSubmitted,
    CudaIpcCleanupError,
    CudaIpcControlMessage,
    CudaIpcControlPlane,
    CudaIpcDataSubmitted,
    CudaIpcDeadlineError,
    CudaIpcDevice,
    CudaIpcExchangeError,
    CudaIpcFinishSubmitted,
    CudaIpcIncompleteTransfersError,
    CudaIpcProtocolError,
    CudaIpcReceiveWindowOffer,
    CudaIpcRuntime,
    CudaIpcRuntimeError,
    CudaIpcSupportError,
    CudaIpcTensorError,
    CudaIpcTensorMetadata,
    ImportedMemoryT,
    LocalEventT,
    PeerEventT,
    StreamT,
    TensorT,
)

__all__ = [
    "MAX_TRANSFER_METADATA_BYTES",
    "AllocationT",
    "CudaIpcAcknowledgementSubmitted",
    "CudaIpcCleanupError",
    "CudaIpcControlMessage",
    "CudaIpcControlPlane",
    "CudaIpcDataSubmitted",
    "CudaIpcDeadlineError",
    "CudaIpcDevice",
    "CudaIpcExchange",
    "CudaIpcExchangeError",
    "CudaIpcExchangeStats",
    "CudaIpcFinishSubmitted",
    "CudaIpcIncompleteTransfersError",
    "CudaIpcProtocolError",
    "CudaIpcReceiveWindowOffer",
    "CudaIpcRuntime",
    "CudaIpcRuntimeError",
    "CudaIpcSupportError",
    "CudaIpcTensorError",
    "CudaIpcTensorMetadata",
    "CudaIpcTransfer",
    "ImportedMemoryT",
    "LocalEventT",
    "PeerEventT",
    "StreamT",
    "TensorT",
]

_ResultT = TypeVar("_ResultT")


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
    control_polls: int = 0
    control_messages_published: int = 0
    control_messages_received: int = 0
    control_poll_seconds: float = 0.0
    control_publish_seconds: float = 0.0
    slot_wait_seconds: float = 0.0
    acknowledgement_wait_seconds: float = 0.0
    metadata_wait_seconds: float = 0.0
    drain_wait_seconds: float = 0.0
    finish_wait_seconds: float = 0.0
    stream_synchronize_seconds: float = 0.0
    copy_send_seconds: float = 0.0
    copy_receive_seconds: float = 0.0
    event_record_seconds: float = 0.0
    event_wait_seconds: float = 0.0
    tensor_metadata_seconds: float = 0.0
    stream_signal_waits: int = 0
    stream_signal_writes: int = 0
    stream_signal_enqueue_seconds: float = 0.0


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
    control_polls: int = 0
    control_messages_published: int = 0
    control_messages_received: int = 0
    control_poll_seconds: float = 0.0
    control_publish_seconds: float = 0.0
    slot_wait_seconds: float = 0.0
    acknowledgement_wait_seconds: float = 0.0
    metadata_wait_seconds: float = 0.0
    drain_wait_seconds: float = 0.0
    finish_wait_seconds: float = 0.0
    stream_synchronize_seconds: float = 0.0
    copy_send_seconds: float = 0.0
    copy_receive_seconds: float = 0.0
    event_record_seconds: float = 0.0
    event_wait_seconds: float = 0.0
    tensor_metadata_seconds: float = 0.0
    stream_signal_waits: int = 0
    stream_signal_writes: int = 0
    stream_signal_enqueue_seconds: float = 0.0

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
            control_polls=self.control_polls,
            control_messages_published=self.control_messages_published,
            control_messages_received=self.control_messages_received,
            control_poll_seconds=self.control_poll_seconds,
            control_publish_seconds=self.control_publish_seconds,
            slot_wait_seconds=self.slot_wait_seconds,
            acknowledgement_wait_seconds=self.acknowledgement_wait_seconds,
            metadata_wait_seconds=self.metadata_wait_seconds,
            drain_wait_seconds=self.drain_wait_seconds,
            finish_wait_seconds=self.finish_wait_seconds,
            stream_synchronize_seconds=self.stream_synchronize_seconds,
            copy_send_seconds=self.copy_send_seconds,
            copy_receive_seconds=self.copy_receive_seconds,
            event_record_seconds=self.event_record_seconds,
            event_wait_seconds=self.event_wait_seconds,
            tensor_metadata_seconds=self.tensor_metadata_seconds,
            stream_signal_waits=self.stream_signal_waits,
            stream_signal_writes=self.stream_signal_writes,
            stream_signal_enqueue_seconds=self.stream_signal_enqueue_seconds,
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


@dataclass
class _PendingSignalReceive:
    slot: int
    capacity: int
    byte_length: int
    expected_metadata: bytes | None
    enqueued: bool = False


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
        piggyback_acknowledgements: bool = False,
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
        if not isinstance(piggyback_acknowledgements, bool):
            raise ValueError("piggyback_acknowledgements must be a bool")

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
        self._piggyback_acknowledgements = piggyback_acknowledgements
        self._clock = clock
        self._sleep = sleep
        self._state: Literal["open", "failed", "closed"] = "open"
        self._finished = False
        self._drained = False
        self._peer_finished = False
        self._finish_published = False
        self._device_work_pending = False
        self._released = False
        self._cleanup_error: CudaIpcCleanupError | None = None
        self._resources: list[tuple[str, Callable[[], None]]] = []
        self._stats = _MutableStats()
        self._owner = object()

        self._local_allocations: list[AllocationT] = []
        self._local_data_events: list[LocalEventT] = []
        self._local_ack_events: list[LocalEventT] = []
        self._peer_memory: list[ImportedMemoryT] = []
        self._local_signal_allocations: list[AllocationT] = []
        self._peer_signal_allocations: list[ImportedMemoryT] = []
        self._local_signal_addresses: list[tuple[int, int]] = []
        self._peer_signal_addresses: list[tuple[int, int]] = []
        self._peer_data_events: list[PeerEventT] = []
        self._peer_ack_events: list[PeerEventT] = []
        self._stream_signals_supported = False
        self._stream_signals_enabled = False
        self._signal_address_method: Callable[..., int] | None = None
        self._signal_wait_method: Callable[..., None] | None = None
        self._signal_write_method: Callable[..., None] | None = None
        self._signal_receives: dict[int, _PendingSignalReceive] = {}
        self._ready_acknowledgement_sequences: set[int] = set()

        self._next_send_sequence = 0
        self._next_receive_sequence = 0
        self._next_ack_sequence = 0
        self._last_acknowledgement_sequence_published = -1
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

    @property
    def stream_signals_enabled(self) -> bool:
        """Whether both endpoints agreed to use CUDA stream memory signals."""
        return self._stream_signals_enabled

    @property
    def piggyback_acknowledgements(self) -> bool:
        """Whether acknowledgements may ride on reverse data submissions."""
        return self._piggyback_acknowledgements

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
        if self._stream_signals_enabled:
            return self._send_stream_signaled(
                source,
                byte_length=byte_length,
                metadata=metadata,
            )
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
            self._flush_acknowledgements(
                "flush CUDA IPC acknowledgements before backpressure wait"
            )
            if wait_started is None:
                wait_started = self._clock()
            self._stats.backpressure_waits += 1
            self._sleep(min(self._poll_interval_seconds, remaining))
        if wait_started is not None:
            elapsed = max(0.0, self._clock() - wait_started)
            self._stats.host_wait_seconds += elapsed
            self._stats.slot_wait_seconds += elapsed

        sequence = self._next_send_sequence
        self._next_send_sequence += 1
        self._runtime_timed_call(
            f"copy send sequence {sequence} into peer slot {slot}",
            partial(
                self._runtime.copy_to_peer,
                source,
                self._peer_memory[slot],
                byte_length,
                self._send_stream,
            ),
            "copy_send_seconds",
        )
        self._device_work_pending = True
        self._runtime_timed_call(
            f"record peer data event for send sequence {sequence}",
            partial(
                self._runtime.record_peer_event,
                self._peer_data_events[slot],
                self._send_stream,
            ),
            "event_record_seconds",
        )
        ticket = CudaIpcTransfer(
            sequence=sequence,
            slot=slot,
            kind="send",
            _owner=self._owner,
        )
        self._send_records[sequence] = _TransferRecord(ticket=ticket)
        self._send_slot_sequences[slot] = sequence
        self._publish_data_submission(
            sequence=sequence,
            slot=slot,
            byte_length=byte_length,
            metadata=metadata,
        )
        self._stats.payloads_sent += 1
        self._stats.payload_bytes_sent += byte_length
        return ticket

    def receive(
        self,
        destination: TensorT,
        *,
        expected_metadata: bytes | None = None,
        expected_byte_length: int | None = None,
        timeout_seconds: float | None = None,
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
        if expected_byte_length is not None:
            if (
                isinstance(expected_byte_length, bool)
                or not isinstance(expected_byte_length, int)
                or expected_byte_length <= 0
            ):
                raise CudaIpcTensorError(
                    "CUDA IPC expected transfer byte length must be a positive "
                    "integer"
                )
            if expected_byte_length > tensor_metadata.byte_length:
                raise CudaIpcTensorError(
                    "receive destination is smaller than the expected payload: "
                    f"expected_bytes={expected_byte_length}, "
                    f"destination_bytes={tensor_metadata.byte_length}"
                )
            if expected_byte_length > self._slot_bytes:
                raise CudaIpcTensorError(
                    "expected transfer byte length exceeds one receive slot: "
                    f"byte_length={expected_byte_length}, "
                    f"slot_bytes={self._slot_bytes}"
                )

        if self._stream_signals_enabled:
            if timeout_seconds is not None:
                _positive_finite(timeout_seconds, "timeout_seconds")
            if expected_byte_length is None:
                submission = self._next_incoming_submission(
                    timeout_seconds=timeout_seconds
                )
                if (
                    expected_metadata is not None
                    and submission.metadata != expected_metadata
                ):
                    self._state = "failed"
                    raise CudaIpcProtocolError(
                        "received transfer metadata does not match the expected "
                        "metadata before stream-signaled receive registration"
                    )
                expected_metadata = submission.metadata
                expected_byte_length = submission.byte_length
            return self._receive_stream_signaled(
                destination,
                capacity=tensor_metadata.byte_length,
                expected_metadata=expected_metadata,
                expected_byte_length=expected_byte_length,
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
        return self._next_incoming_submission(timeout_seconds=timeout_seconds).metadata

    def _next_incoming_submission(
        self, *, timeout_seconds: float | None = None
    ) -> CudaIpcDataSubmitted:
        """Wait for, but do not consume, the next ordered data submission."""
        self._require_operational("inspect incoming transfer metadata")
        duration = self._timeout_seconds
        if timeout_seconds is not None:
            duration = _positive_finite(timeout_seconds, "timeout_seconds")
        deadline = self._deadline(duration, "incoming transfer metadata")
        while True:
            self._pump_control()
            if self._stream_signals_enabled and self._incoming_data:
                sequence = min(self._incoming_data)
            elif self._stream_signals_enabled:
                sequence = self._next_incoming_data_sequence
            else:
                sequence = self._next_ack_sequence
            message = self._incoming_data.get(sequence)
            if message is not None:
                return message
            if self._peer_finished:
                raise CudaIpcExchangeError(
                    "peer finished before publishing the next incoming payload"
                )
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise CudaIpcDeadlineError(
                    "timed out waiting for incoming CUDA IPC transfer metadata"
                )
            self._flush_acknowledgements(
                "flush CUDA IPC acknowledgements before metadata wait"
            )
            started = self._clock()
            self._sleep(min(self._poll_interval_seconds, remaining))
            elapsed = max(0.0, self._clock() - started)
            self._stats.host_wait_seconds += elapsed
            self._stats.metadata_wait_seconds += elapsed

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
        self._runtime_timed_call(
            f"synchronize {transfer.kind} transfer {transfer.sequence}",
            partial(self._runtime.synchronize_stream, stream),
            "stream_synchronize_seconds",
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
            self._flush_acknowledgements(
                "flush CUDA IPC acknowledgements before acknowledgement wait"
            )
            started = self._clock()
            self._sleep(min(self._poll_interval_seconds, remaining))
            elapsed = max(0.0, self._clock() - started)
            self._stats.host_wait_seconds += elapsed
            self._stats.acknowledgement_wait_seconds += elapsed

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

    def drain(self) -> None:
        """Drain submitted transfers while keeping the link reusable.

        Every locally submitted send and receive must be matched and
        acknowledged, and both CUDA streams must complete before this method
        returns. Sequence numbers, the receive window, and imported peer
        resources remain live for the next execution scope. Incoming data that
        was already queued for a later scope stays queued as long as the peer
        used receive-window slots in order.
        """
        self._require_operational("drain")
        deadline = self._deadline(self._timeout_seconds, "drain exchange")

        while True:
            self._pump_control()
            self._advance_incoming()
            self._flush_acknowledgements("flush CUDA IPC acknowledgements during drain")
            if self._peer_finished:
                self._protocol_failure(
                    "peer finished while the CUDA IPC link was expected "
                    "to remain reusable"
                )

            sends_pending = sorted(
                sequence
                for sequence, record in self._send_records.items()
                if not record.acknowledged
            )
            receives_pending = sorted(
                sequence
                for sequence, record in self._receive_records.items()
                if not record.acknowledged
            )
            if not sends_pending and not receives_pending and not self._signal_receives:
                if any(sequence is not None for sequence in self._send_slot_sequences):
                    self._protocol_failure(
                        "drain found active send slots without matching transfers"
                    )
                if self._device_work_pending:
                    self._runtime_timed_call(
                        "synchronize CUDA IPC send stream during drain",
                        partial(
                            self._runtime.synchronize_stream,
                            self._send_stream,
                        ),
                        "stream_synchronize_seconds",
                    )
                    self._runtime_timed_call(
                        "synchronize CUDA IPC receive stream during drain",
                        partial(
                            self._runtime.synchronize_stream,
                            self._receive_stream,
                        ),
                        "stream_synchronize_seconds",
                    )
                    self._device_work_pending = False
                for record in self._send_records.values():
                    record.completed = True
                for record in self._receive_records.values():
                    record.completed = True
                self._send_records.clear()
                self._receive_records.clear()
                self._receive_destinations.clear()
                return

            remaining = deadline - self._clock()
            if remaining <= 0:
                self._state = "failed"
                raise CudaIpcDeadlineError(
                    "timed out draining CUDA IPC exchange: "
                    f"pending={self._pending_description()}"
                )
            started = self._clock()
            self._sleep(min(self._poll_interval_seconds, remaining))
            elapsed = max(0.0, self._clock() - started)
            self._stats.host_wait_seconds += elapsed
            self._stats.drain_wait_seconds += elapsed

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
            self._flush_acknowledgements(
                "flush CUDA IPC acknowledgements during finish"
            )
            unmatched = sorted(
                sequence
                for sequence in self._incoming_data
                if sequence not in self._receive_destinations
                or sequence in self._signal_receives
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
                if sends_acked and receives_acked and not self._signal_receives:
                    self._runtime_timed_call(
                        "synchronize CUDA IPC send stream before finish",
                        partial(
                            self._runtime.synchronize_stream,
                            self._send_stream,
                        ),
                        "stream_synchronize_seconds",
                    )
                    self._runtime_timed_call(
                        "synchronize CUDA IPC receive stream before finish",
                        partial(
                            self._runtime.synchronize_stream,
                            self._receive_stream,
                        ),
                        "stream_synchronize_seconds",
                    )
                    self._device_work_pending = False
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
                    self._publish_control(
                        "publish CUDA IPC finish",
                        finish,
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
            elapsed = max(0.0, self._clock() - started)
            self._stats.host_wait_seconds += elapsed
            self._stats.finish_wait_seconds += elapsed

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

        self._stream_signals_supported = self._runtime_supports_stream_signals()
        if self._stream_signals_supported:
            self._signal_address_method = self._signal_runtime_method(
                "stream_memory_address"
            )
            self._signal_wait_method = self._signal_runtime_method(
                "wait_stream_value64"
            )
            self._signal_write_method = self._signal_runtime_method(
                "write_stream_value64"
            )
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
            if self._stream_signals_supported:
                signal_allocation = self._runtime_call(
                    f"allocate receive stream signal slot {slot}",
                    partial(self._runtime.allocate, self._local, 16),
                )
                self._local_signal_allocations.append(signal_allocation)
                self._add_resource(
                    f"local receive stream signal allocation slot={slot}",
                    partial(
                        self._runtime.release_allocation,
                        signal_allocation,
                    ),
                )
                self._runtime_call(
                    f"initialize receive stream signal slot {slot}",
                    partial(
                        self._signal_runtime_method("initialize_stream_signal"),
                        signal_allocation,
                    ),
                )
                self._local_signal_addresses.append(
                    self._resolve_signal_addresses(
                        f"local stream signal slot {slot}",
                        signal_allocation,
                    )
                )

        offers = self._runtime_call(
            "export receiver window",
            self._make_offer,
        )
        self._publish_control(
            "publish receiver window offer",
            offers,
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
                    owner_device_index=self._peer.device_index,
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
        if self._stream_signals_enabled:
            for slot, handle in enumerate(remote_offer.stream_signal_handles):
                signal_memory = self._runtime_call(
                    f"import peer stream signal slot {slot}",
                    partial(
                        self._runtime.import_allocation,
                        handle,
                        self._local,
                        owner_device_index=self._peer.device_index,
                    ),
                )
                self._peer_signal_allocations.append(signal_memory)
                self._peer_signal_addresses.append(
                    self._resolve_signal_addresses(
                        f"peer stream signal slot {slot}",
                        signal_memory,
                    )
                )
                self._add_resource(
                    f"peer stream signal allocation slot={slot}",
                    partial(
                        self._runtime.release_imported_allocation,
                        signal_memory,
                    ),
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
            stream_signals_supported=self._stream_signals_supported,
            stream_signal_handles=(
                tuple(
                    self._runtime.export_allocation(allocation)
                    for allocation in self._local_signal_allocations
                )
                if self._stream_signals_supported
                else ()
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
            message = self._poll_control("poll receive window offer")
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
        if offer.stream_signals_supported != self._stream_signals_supported:
            self._protocol_failure(
                "CUDA IPC stream-signal capability mismatch between peers: "
                f"local={self._stream_signals_supported}, "
                f"peer={offer.stream_signals_supported}"
            )
        if offer.stream_signals_supported:
            handles = offer.stream_signal_handles
            if len(handles) != self._slot_count or any(
                not isinstance(handle, bytes) or not handle for handle in handles
            ):
                self._protocol_failure(
                    "stream signal handles must contain "
                    f"{self._slot_count} non-empty byte strings"
                )
            self._stream_signals_enabled = True
        elif offer.stream_signal_handles:
            self._protocol_failure(
                "peer advertised stream signal handles without stream signal support"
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

    def _runtime_timed_call(
        self,
        operation: str,
        action: Callable[[], _ResultT],
        stats_field: str,
    ) -> _ResultT:
        started = self._clock()
        try:
            return self._runtime_call(operation, action)
        finally:
            elapsed = max(0.0, self._clock() - started)
            setattr(
                self._stats,
                stats_field,
                getattr(self._stats, stats_field) + elapsed,
            )

    def _publish_control(
        self,
        operation: str,
        message: CudaIpcControlMessage,
    ) -> None:
        started = self._clock()
        try:
            self._control_call(
                operation,
                partial(self._control_plane.publish, self._peer.participant, message),
            )
            self._stats.control_messages_published += 1
        finally:
            self._stats.control_publish_seconds += max(0.0, self._clock() - started)

    def _publish_data_submission(
        self,
        *,
        sequence: int,
        slot: int,
        byte_length: int,
        metadata: bytes,
    ) -> None:
        acknowledgement_through: int | None = None
        if self._piggyback_acknowledgements:
            pending_through = self._next_ack_sequence - 1
            if pending_through > self._last_acknowledgement_sequence_published:
                acknowledgement_through = pending_through
        submission = CudaIpcDataSubmitted(
            sequence=sequence,
            slot=slot,
            byte_length=byte_length,
            metadata=metadata,
            acknowledgement_through=acknowledgement_through,
        )
        self._publish_control(
            f"publish data submission for send sequence {sequence}",
            submission,
        )
        if acknowledgement_through is not None:
            self._record_acknowledgements_published(acknowledgement_through)

    def _flush_acknowledgements(self, operation: str) -> None:
        if not self._piggyback_acknowledgements:
            return
        through = self._next_ack_sequence - 1
        if through <= self._last_acknowledgement_sequence_published:
            return
        acknowledgement = CudaIpcAcknowledgementSubmitted(
            sequence=through,
            slot=through % self._slot_count,
        )
        self._publish_control(
            f"{operation} through sequence {through}",
            acknowledgement,
        )
        self._record_acknowledgements_published(through)

    def _record_acknowledgements_published(self, through: int) -> None:
        previous = self._last_acknowledgement_sequence_published
        if through <= previous:
            self._protocol_failure(
                "acknowledgement publication did not advance: "
                f"previous={previous}, through={through}"
            )
        self._last_acknowledgement_sequence_published = through
        self._stats.acknowledgements_sent += through - previous

    def _record_ready_acknowledgement(self, sequence: int) -> None:
        if sequence < self._next_ack_sequence:
            self._protocol_failure(
                "duplicate local acknowledgement readiness: "
                f"next={self._next_ack_sequence}, actual={sequence}"
            )
        self._ready_acknowledgement_sequences.add(sequence)
        while self._next_ack_sequence in self._ready_acknowledgement_sequences:
            self._ready_acknowledgement_sequences.remove(self._next_ack_sequence)
            self._next_ack_sequence += 1

    def _poll_control(self, operation: str) -> CudaIpcControlMessage | None:
        started = self._clock()
        try:
            message = self._control_call(
                operation,
                partial(self._control_plane.poll, self._peer.participant),
            )
            self._stats.control_polls += 1
            if message is not None:
                self._stats.control_messages_received += 1
            return message
        finally:
            self._stats.control_poll_seconds += max(0.0, self._clock() - started)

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
        return self._runtime_timed_call(
            operation,
            partial(self._runtime.tensor_metadata, tensor),
            "tensor_metadata_seconds",
        )

    def _runtime_supports_stream_signals(self) -> bool:
        probe = getattr(
            self._runtime,
            "supports_stream_memory_signals",
            None,
        )
        required = (
            "initialize_stream_signal",
            "stream_memory_address",
            "wait_stream_value64",
            "write_stream_value64",
        )
        if not callable(probe) or any(
            not callable(getattr(self._runtime, name, None)) for name in required
        ):
            return False
        try:
            supported = probe(self._local)
        except Exception:
            return False
        if not isinstance(supported, bool):
            raise CudaIpcRuntimeError("supports_stream_memory_signals must return bool")
        return supported

    def _signal_runtime_method(self, name: str) -> Callable[..., _ResultT]:
        method = getattr(self._runtime, name, None)
        if not callable(method):
            raise CudaIpcSupportError(
                f"CUDA IPC runtime does not expose {name} for stream signals"
            )
        return cast(Callable[..., _ResultT], method)

    def _resolve_signal_addresses(
        self,
        label: str,
        memory: AllocationT | ImportedMemoryT,
    ) -> tuple[int, int]:
        resolver = self._signal_address_method
        if resolver is None:
            raise CudaIpcSupportError(
                "CUDA IPC stream signal address resolver is unavailable"
            )
        ready = self._runtime_call(
            f"resolve {label} ready address",
            partial(resolver, memory, 0),
        )
        free = self._runtime_call(
            f"resolve {label} free address",
            partial(resolver, memory, 1),
        )
        return ready, free

    def _stream_signal_wait(
        self,
        stream: StreamT,
        address: int,
        value: int,
    ) -> None:
        started = self._clock()
        try:
            wait = self._signal_wait_method
            if wait is None:
                raise CudaIpcSupportError("CUDA IPC stream signal wait is unavailable")
            try:
                wait(stream, address, value)
            except Exception as exc:
                self._state = "failed"
                raise CudaIpcRuntimeError(
                    "enqueue CUDA IPC stream signal wait failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self._stats.stream_signal_waits += 1
        finally:
            self._stats.stream_signal_enqueue_seconds += max(
                0.0, self._clock() - started
            )

    def _stream_signal_write(
        self,
        stream: StreamT,
        address: int,
        value: int,
    ) -> None:
        started = self._clock()
        try:
            write = self._signal_write_method
            if write is None:
                raise CudaIpcSupportError("CUDA IPC stream signal write is unavailable")
            try:
                write(stream, address, value)
            except Exception as exc:
                self._state = "failed"
                raise CudaIpcRuntimeError(
                    "enqueue CUDA IPC stream signal write failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            self._stats.stream_signal_writes += 1
        finally:
            self._stats.stream_signal_enqueue_seconds += max(
                0.0, self._clock() - started
            )

    def _send_stream_signaled(
        self,
        source: TensorT,
        *,
        byte_length: int,
        metadata: bytes,
    ) -> CudaIpcTransfer:
        sequence = self._next_send_sequence
        self._next_send_sequence += 1
        slot = sequence % self._slot_count
        if sequence >= self._slot_count:
            self._stream_signal_wait(
                self._send_stream,
                self._peer_signal_addresses[slot][1],
                sequence - self._slot_count + 1,
            )
        self._runtime_timed_call(
            f"copy send sequence {sequence} into peer slot {slot}",
            partial(
                self._runtime.copy_to_peer,
                source,
                self._peer_memory[slot],
                byte_length,
                self._send_stream,
            ),
            "copy_send_seconds",
        )
        self._device_work_pending = True
        self._stream_signal_write(
            self._send_stream,
            self._peer_signal_addresses[slot][0],
            sequence + 1,
        )
        ticket = CudaIpcTransfer(
            sequence=sequence,
            slot=slot,
            kind="send",
            _owner=self._owner,
        )
        self._send_records[sequence] = _TransferRecord(ticket=ticket)
        self._send_slot_sequences[slot] = sequence
        self._publish_data_submission(
            sequence=sequence,
            slot=slot,
            byte_length=byte_length,
            metadata=metadata,
        )
        self._stats.payloads_sent += 1
        self._stats.payload_bytes_sent += byte_length
        return ticket

    def _receive_stream_signaled(
        self,
        destination: TensorT,
        *,
        capacity: int,
        expected_metadata: bytes | None,
        expected_byte_length: int,
    ) -> CudaIpcTransfer:
        sequence = self._next_receive_sequence
        self._next_receive_sequence += 1
        slot = sequence % self._slot_count
        ticket = CudaIpcTransfer(
            sequence=sequence,
            slot=slot,
            kind="receive",
            _owner=self._owner,
        )
        self._receive_records[sequence] = _TransferRecord(
            ticket=ticket,
            acknowledged=True,
        )
        self._receive_destinations[sequence] = (
            destination,
            capacity,
            expected_metadata,
        )
        self._signal_receives[sequence] = _PendingSignalReceive(
            slot=slot,
            capacity=capacity,
            byte_length=expected_byte_length,
            expected_metadata=expected_metadata,
        )
        self._validate_signal_receive_expectations(sequence)

        self._stream_signal_wait(
            self._receive_stream,
            self._local_signal_addresses[slot][0],
            sequence + 1,
        )
        self._runtime_timed_call(
            f"copy received sequence {sequence} from local slot {slot}",
            partial(
                self._runtime.copy_from_allocation,
                self._local_allocations[slot],
                destination,
                expected_byte_length,
                self._receive_stream,
            ),
            "copy_receive_seconds",
        )
        self._device_work_pending = True
        self._stream_signal_write(
            self._receive_stream,
            self._local_signal_addresses[slot][1],
            sequence + 1,
        )
        self._signal_receives[sequence].enqueued = True
        self._complete_signal_receive_pair(sequence)
        self._stats.payloads_received += 1
        self._stats.payload_bytes_received += expected_byte_length
        return ticket

    def _validate_signal_receive_expectations(self, sequence: int) -> None:
        expectation = self._signal_receives.get(sequence)
        message = self._incoming_data.get(sequence)
        if expectation is None or message is None:
            return
        if (
            expectation.expected_metadata is not None
            and message.metadata != expectation.expected_metadata
        ):
            self._state = "failed"
            raise CudaIpcProtocolError(
                "received transfer metadata does not match the expected "
                f"metadata: sequence={sequence}"
            )
        if message.byte_length != expectation.byte_length:
            self._state = "failed"
            raise CudaIpcProtocolError(
                "data submission byte length does not match the pre-enqueued "
                f"CUDA IPC receive: sequence={sequence}, "
                f"expected={expectation.byte_length}, actual={message.byte_length}"
            )
        if message.byte_length > expectation.capacity:
            self._state = "failed"
            raise CudaIpcTensorError(
                "receive destination is smaller than the submitted payload: "
                f"sequence={sequence}, byte_length={message.byte_length}, "
                f"destination_bytes={expectation.capacity}"
            )

    def _complete_signal_receive_pair(self, sequence: int) -> None:
        expectation = self._signal_receives.get(sequence)
        message = self._incoming_data.get(sequence)
        if expectation is None or message is None or not expectation.enqueued:
            return
        self._validate_signal_receive_expectations(sequence)
        del self._incoming_data[sequence]
        del self._signal_receives[sequence]
        self._record_ready_acknowledgement(sequence)
        if not self._piggyback_acknowledgements:
            acknowledgement = CudaIpcAcknowledgementSubmitted(
                sequence=sequence,
                slot=expectation.slot,
            )
            self._publish_control(
                f"publish stream-signal acknowledgement sequence {sequence}",
                acknowledgement,
            )
            self._stats.acknowledgements_sent += 1

    def _available_send_slot(self) -> int | None:
        slot = self._next_send_sequence % self._slot_count
        if self._send_slot_sequences[slot] is None:
            return slot
        return None

    def _pump_control(self, *, stop_after_peer_finish: bool = False) -> None:
        while True:
            message = self._poll_control("poll CUDA IPC control plane")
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
        if (
            not self._stream_signals_enabled
            and self._incoming_slot_sequences[message.slot] is not None
        ):
            self._protocol_failure(
                "peer reused a receive slot before local acknowledgement: "
                f"slot={message.slot}, "
                f"active_sequence={self._incoming_slot_sequences[message.slot]}, "
                f"new_sequence={message.sequence}"
            )
        if message.acknowledgement_through is not None:
            if not self._piggyback_acknowledgements:
                self._protocol_failure(
                    "received a piggybacked acknowledgement while "
                    "acknowledgement piggybacking is disabled"
                )
            self._accept_cumulative_acknowledgement(message.acknowledgement_through)
        if not self._stream_signals_enabled:
            self._incoming_slot_sequences[message.slot] = message.sequence
        self._incoming_data[message.sequence] = message
        self._next_incoming_data_sequence += 1
        if self._stream_signals_enabled:
            self._complete_signal_receive_pair(message.sequence)
        else:
            self._advance_incoming()

    def _accept_acknowledgement(self, message: CudaIpcAcknowledgementSubmitted) -> None:
        if self._peer_finished:
            self._protocol_failure("received acknowledgement after peer finish")
        if self._piggyback_acknowledgements:
            if not 0 <= message.slot < self._slot_count:
                self._protocol_failure(
                    f"acknowledgement slot out of range: slot={message.slot}"
                )
            expected_slot = message.sequence % self._slot_count
            if message.slot != expected_slot:
                self._protocol_failure(
                    "cumulative acknowledgement slot does not match its sequence: "
                    f"through={message.sequence}, expected_slot={expected_slot}, "
                    f"actual_slot={message.slot}"
                )
            self._accept_cumulative_acknowledgement(message.sequence)
            return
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
        if not self._stream_signals_enabled:
            self._runtime_timed_call(
                f"wait for peer acknowledgement sequence {message.sequence}",
                partial(
                    self._runtime.wait_peer_event,
                    self._send_stream,
                    self._peer_ack_events[message.slot],
                ),
                "event_wait_seconds",
            )
        record.acknowledged = True
        if self._send_slot_sequences[message.slot] == message.sequence:
            self._send_slot_sequences[message.slot] = None
        self._next_received_ack_sequence += 1
        self._stats.acknowledgements_received += 1

    def _accept_cumulative_acknowledgement(self, through: int) -> None:
        first = self._next_received_ack_sequence
        if through < first:
            self._protocol_failure(
                "out-of-order acknowledgement: " f"expected>={first}, actual={through}"
            )
        if through >= self._next_send_sequence:
            self._protocol_failure(
                "acknowledgement advances beyond submitted sends: "
                f"through={through}, submitted={self._next_send_sequence}"
            )
        sequences = tuple(range(first, through + 1))
        for sequence in sequences:
            slot = sequence % self._slot_count
            record = self._send_records.get(sequence)
            if (
                record is None
                or record.ticket.kind != "send"
                or record.ticket.slot != slot
                or record.acknowledged
            ):
                self._protocol_failure(
                    "acknowledgement does not match an active send: "
                    f"sequence={sequence}, slot={slot}"
                )
        if not self._stream_signals_enabled:
            for sequence in sequences:
                slot = sequence % self._slot_count
                self._runtime_timed_call(
                    f"wait for peer acknowledgement sequence {sequence}",
                    partial(
                        self._runtime.wait_peer_event,
                        self._send_stream,
                        self._peer_ack_events[slot],
                    ),
                    "event_wait_seconds",
                )
        for sequence in sequences:
            slot = sequence % self._slot_count
            record = self._send_records[sequence]
            record.acknowledged = True
            if self._send_slot_sequences[slot] == sequence:
                self._send_slot_sequences[slot] = None
        self._next_received_ack_sequence = through + 1
        self._stats.acknowledgements_received += len(sequences)

    def _advance_incoming(self) -> None:
        if self._stream_signals_enabled:
            return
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
            self._runtime_timed_call(
                f"wait for peer data event sequence {sequence}",
                partial(
                    self._runtime.wait_local_event,
                    self._receive_stream,
                    self._local_data_events[message.slot],
                ),
                "event_wait_seconds",
            )
            self._runtime_timed_call(
                f"copy received sequence {sequence} from local slot {message.slot}",
                partial(
                    self._runtime.copy_from_allocation,
                    self._local_allocations[message.slot],
                    destination,
                    message.byte_length,
                    self._receive_stream,
                ),
                "copy_receive_seconds",
            )
            self._device_work_pending = True
            self._runtime_timed_call(
                f"record acknowledgement event sequence {sequence}",
                partial(
                    self._runtime.record_local_event,
                    self._local_ack_events[message.slot],
                    self._receive_stream,
                ),
                "event_record_seconds",
            )
            del self._incoming_data[sequence]
            self._incoming_slot_sequences[message.slot] = None
            record.acknowledged = True
            self._record_ready_acknowledgement(sequence)
            self._stats.payloads_received += 1
            self._stats.payload_bytes_received += message.byte_length
            if not self._piggyback_acknowledgements:
                acknowledgement = CudaIpcAcknowledgementSubmitted(
                    sequence=sequence,
                    slot=message.slot,
                )
                self._publish_control(
                    f"publish acknowledgement sequence {sequence}",
                    acknowledgement,
                )
                self._stats.acknowledgements_sent += 1

    def _pending_description(self) -> str:
        parts: list[str] = []
        if self._send_records:
            parts.append(f"sends={sorted(self._send_records)}")
        if self._receive_records:
            parts.append(f"receives={sorted(self._receive_records)}")
        if self._incoming_data:
            parts.append(f"incoming={sorted(self._incoming_data)}")
        if self._signal_receives:
            parts.append(f"stream_receives={sorted(self._signal_receives)}")
        return ", ".join(parts)
