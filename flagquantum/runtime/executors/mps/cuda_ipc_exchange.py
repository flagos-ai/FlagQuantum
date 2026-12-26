"""Bounded same-host CUDA IPC exchange for distributed MPS execution.

This module owns protocol state only. A CUDA adapter supplies allocation,
event, stream, and tensor operations through ``CudaIpcRuntime``. The control
plane must preserve FIFO delivery independently in each peer direction.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import partial
from typing import Generic, Literal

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

from .cuda_ipc_exchange_control import _ExchangeControlMixin
from .cuda_ipc_exchange_types import (
    CudaIpcExchangeStats,
    CudaIpcTransfer,
    _attach_cleanup_context,
    _MutableStats,
    _PendingSignalReceive,
    _positive_finite,
    _TransferRecord,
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


class CudaIpcExchange(
    _ExchangeControlMixin[
        TensorT,
        AllocationT,
        ImportedMemoryT,
        LocalEventT,
        PeerEventT,
        StreamT,
    ],
    Generic[
        TensorT,
        AllocationT,
        ImportedMemoryT,
        LocalEventT,
        PeerEventT,
        StreamT,
    ],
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

    def _wait_for_control_progress(self, timeout_seconds: float) -> None:
        wait_readable = getattr(self._control_plane, "wait_readable", None)
        if not callable(wait_readable):
            self._sleep(timeout_seconds)
            return
        self._control_call(
            "wait for CUDA IPC control-plane readiness",
            partial(wait_readable, self._peer.participant, timeout_seconds),
        )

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
            self._wait_for_control_progress(
                min(self._poll_interval_seconds, remaining)
            )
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
            self._wait_for_control_progress(
                min(self._poll_interval_seconds, remaining)
            )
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
            self._wait_for_control_progress(
                min(self._poll_interval_seconds, remaining)
            )
            elapsed = max(0.0, self._clock() - started)
            self._stats.host_wait_seconds += elapsed
            self._stats.acknowledgement_wait_seconds += elapsed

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
            self._wait_for_control_progress(
                min(self._poll_interval_seconds, remaining)
            )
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
            self._wait_for_control_progress(
                min(self._poll_interval_seconds, remaining)
            )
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
