"""Shared state and helpers for the same-host CUDA IPC exchange mixins."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Generic, Literal, NoReturn, TypeVar, cast

from .cuda_ipc_contract import (
    AllocationT,
    CudaIpcAcknowledgementSubmitted,
    CudaIpcCleanupError,
    CudaIpcControlMessage,
    CudaIpcControlPlane,
    CudaIpcDataSubmitted,
    CudaIpcDevice,
    CudaIpcExchangeError,
    CudaIpcIncompleteTransfersError,
    CudaIpcProtocolError,
    CudaIpcRuntime,
    CudaIpcRuntimeError,
    CudaIpcSupportError,
    CudaIpcTensorMetadata,
    ImportedMemoryT,
    LocalEventT,
    PeerEventT,
    StreamT,
    TensorT,
)
from .cuda_ipc_exchange_types import (
    CudaIpcTransfer,
    _MutableStats,
    _PendingSignalReceive,
    _positive_finite,
    _TransferRecord,
)

_ResultT = TypeVar("_ResultT")


class _ExchangeCoreMixin(
    Generic[TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT]
):
    """State annotations and protocol helpers shared by exchange mixins."""

    _runtime: CudaIpcRuntime[
        TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT
    ]
    _control_plane: CudaIpcControlPlane
    _local: CudaIpcDevice
    _peer: CudaIpcDevice
    _send_stream: StreamT
    _receive_stream: StreamT
    _slot_count: int
    _slot_bytes: int
    _timeout_seconds: float
    _poll_interval_seconds: float
    _piggyback_acknowledgements: bool
    _clock: Callable[[], float]
    _sleep: Callable[[float], None]
    _state: Literal["open", "failed", "closed"]
    _finished: bool
    _drained: bool
    _peer_finished: bool
    _finish_published: bool
    _device_work_pending: bool
    _released: bool
    _cleanup_error: CudaIpcCleanupError | None
    _resources: list[tuple[str, Callable[[], None]]]
    _stats: _MutableStats
    _owner: object
    _local_allocations: list[AllocationT]
    _local_data_events: list[LocalEventT]
    _local_ack_events: list[LocalEventT]
    _peer_memory: list[ImportedMemoryT]
    _local_signal_allocations: list[AllocationT]
    _peer_signal_allocations: list[ImportedMemoryT]
    _local_signal_addresses: list[tuple[int, int]]
    _peer_signal_addresses: list[tuple[int, int]]
    _peer_data_events: list[PeerEventT]
    _peer_ack_events: list[PeerEventT]
    _stream_signals_supported: bool
    _stream_signals_enabled: bool
    _signal_address_method: Callable[..., int] | None
    _signal_wait_method: Callable[..., None] | None
    _signal_write_method: Callable[..., None] | None
    _signal_receives: dict[int, _PendingSignalReceive]
    _ready_acknowledgement_sequences: set[int]
    _next_send_sequence: int
    _next_receive_sequence: int
    _next_ack_sequence: int
    _last_acknowledgement_sequence_published: int
    _next_incoming_data_sequence: int
    _next_received_ack_sequence: int
    _send_records: dict[int, _TransferRecord]
    _receive_records: dict[int, _TransferRecord]
    _receive_destinations: dict[int, tuple[TensorT, int, bytes | None]]
    _incoming_data: dict[int, CudaIpcDataSubmitted]
    _send_slot_sequences: list[int | None]
    _incoming_slot_sequences: list[int | None]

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

    def _wait_for_control_progress(self, timeout_seconds: float) -> None:
        wait_readable = getattr(self._control_plane, "wait_readable", None)
        if not callable(wait_readable):
            self._sleep(timeout_seconds)
            return
        self._control_call(
            "wait for CUDA IPC control-plane readiness",
            partial(wait_readable, self._peer.participant, timeout_seconds),
        )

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

    def _available_send_slot(self) -> int | None:
        slot = self._next_send_sequence % self._slot_count
        if self._send_slot_sequences[slot] is None:
            return slot
        return None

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
