"""Shared errors, metadata, and runtime protocols for CUDA IPC exchanges."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar, Union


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
    stream_signals_supported: bool = False
    stream_signal_handles: tuple[bytes, ...] = ()


@dataclass(frozen=True)
class CudaIpcDataSubmitted:
    """The sender recorded the data event for one receiver-owned slot."""

    sequence: int
    slot: int
    byte_length: int
    metadata: bytes = b""
    acknowledgement_through: int | None = None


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
        self,
        handle: bytes,
        device: CudaIpcDevice,
        *,
        owner_device_index: int | None = None,
    ) -> ImportedMemoryT:
        """Map a peer-owned slot into the local CUDA address space.

        ``owner_device_index`` is the peer device's ordinal in the importing
        process. Processes may expose the same physical GPUs at different
        ordinals through ``CUDA_VISIBLE_DEVICES``. When omitted, adapters use
        the ordinal encoded in the exported handle.
        """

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
