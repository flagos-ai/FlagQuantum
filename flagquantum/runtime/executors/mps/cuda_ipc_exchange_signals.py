"""Stream memory-signal protocol operations for CUDA IPC exchanges."""

from __future__ import annotations

from functools import partial
from typing import Generic

from .cuda_ipc_contract import (
    AllocationT,
    CudaIpcAcknowledgementSubmitted,
    CudaIpcProtocolError,
    CudaIpcRuntimeError,
    CudaIpcSupportError,
    CudaIpcTensorError,
    ImportedMemoryT,
    LocalEventT,
    PeerEventT,
    StreamT,
    TensorT,
)
from .cuda_ipc_exchange_core import _ExchangeCoreMixin
from .cuda_ipc_exchange_types import (
    CudaIpcTransfer,
    _PendingSignalReceive,
    _TransferRecord,
)


class _ExchangeSignalMixin(
    _ExchangeCoreMixin[
        TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT
    ],
    Generic[TensorT, AllocationT, ImportedMemoryT, LocalEventT, PeerEventT, StreamT],
):
    """Enqueue and complete CUDA stream memory-signal transfers."""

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
