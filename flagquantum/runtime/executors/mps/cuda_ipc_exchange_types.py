"""Value types and lifecycle records for same-host CUDA IPC exchanges."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal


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
