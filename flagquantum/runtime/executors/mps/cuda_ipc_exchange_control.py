"""Control-message handling for same-host CUDA IPC exchanges."""

from __future__ import annotations

from functools import partial
from typing import Generic

from .cuda_ipc_contract import (
    AllocationT,
    CudaIpcAcknowledgementSubmitted,
    CudaIpcDataSubmitted,
    CudaIpcFinishSubmitted,
    CudaIpcProtocolError,
    CudaIpcReceiveWindowOffer,
    CudaIpcTensorError,
    ImportedMemoryT,
    LocalEventT,
    PeerEventT,
    StreamT,
    TensorT,
)
from .cuda_ipc_exchange_window import _ExchangeWindowMixin


class _ExchangeControlMixin(
    _ExchangeWindowMixin[
        TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT
    ],
    Generic[TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT],
):
    """Pump, validate, and apply ordered control-plane messages."""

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
