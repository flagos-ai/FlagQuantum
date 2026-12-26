"""Route MPS point-to-point tensors through same-host CUDA IPC when available."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import torch

from .cuda_ipc_exchange import CudaIpcTensorError
from .errors import add_exception_note
from .p2p_transport import TORCH_DISTRIBUTED_P2P, MPSTensorTransport

CUDA_IPC_TENSOR_PRIMITIVE = "cuda_ipc_tensor"


class _CudaIpcTensorLink(Protocol):
    """Ordered tensor endpoint for one same-host peer rank."""

    def send(
        self,
        tensor: torch.Tensor,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Send one logical tensor."""

    def receive(
        self,
        *,
        device: torch.device | str,
        timeout_seconds: float | None = None,
    ) -> torch.Tensor:
        """Receive one logical tensor onto ``device``."""


@dataclass(frozen=True)
class CudaIpcMPSTransportStats:
    """Logical messages actually routed through each point-to-point primitive."""

    cuda_ipc_messages_sent: int
    cuda_ipc_messages_received: int
    cuda_ipc_bytes_sent: int
    cuda_ipc_bytes_received: int
    fallback_messages_sent: int
    fallback_messages_received: int
    fallback_bytes_sent: int
    fallback_bytes_received: int
    drain_count: int = 0


@dataclass
class _MutableTransportStats:
    cuda_ipc_messages_sent: int = 0
    cuda_ipc_messages_received: int = 0
    cuda_ipc_bytes_sent: int = 0
    cuda_ipc_bytes_received: int = 0
    fallback_messages_sent: int = 0
    fallback_messages_received: int = 0
    fallback_bytes_sent: int = 0
    fallback_bytes_received: int = 0
    drain_count: int = 0

    def snapshot(self) -> CudaIpcMPSTransportStats:
        return CudaIpcMPSTransportStats(
            cuda_ipc_messages_sent=self.cuda_ipc_messages_sent,
            cuda_ipc_messages_received=self.cuda_ipc_messages_received,
            cuda_ipc_bytes_sent=self.cuda_ipc_bytes_sent,
            cuda_ipc_bytes_received=self.cuda_ipc_bytes_received,
            fallback_messages_sent=self.fallback_messages_sent,
            fallback_messages_received=self.fallback_messages_received,
            fallback_bytes_sent=self.fallback_bytes_sent,
            fallback_bytes_received=self.fallback_bytes_received,
            drain_count=self.drain_count,
        )


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel()) * int(tensor.element_size())


def _pipelined_boundary_capacity_bytes(link: object) -> int:
    capacity = getattr(link, "pipelined_boundary_capacity_bytes", None)
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
        return 0
    return capacity


class CudaIpcMPSTensorTransport:
    """Route selected peers through ordered CUDA IPC and the rest through fallback.

    The mapping contains links only for same-host peers whose exchange has
    already been established. Every other peer uses ``fallback_transport``.
    Each route preserves FIFO order through one ordered CUDA IPC link per peer
    rank. Returned tensors carry stream dependencies on the caller's current
    PyTorch stream, and the owning exchange drains queued copies at finish.
    """

    # CUDA IPC sends can enqueue copies without first waiting for the peer's
    # matching receive. Forward passes only use the pipelined batch protocol
    # after checking that the routed links cover the complete same-host rank
    # group and can enqueue the globally bounded site tensor without
    # backpressure.
    supports_pipelined_boundary_batches = True

    def __init__(
        self,
        ipc_links: Mapping[int, _CudaIpcTensorLink],
        *,
        fallback_transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
        timeout_seconds: float = 60.0,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        if not isinstance(ipc_links, Mapping):
            raise TypeError("ipc_links must be a mapping from peer rank to link")
        checked: dict[int, _CudaIpcTensorLink] = {}
        for rank, link in ipc_links.items():
            if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                raise ValueError("CUDA IPC peer ranks must be non-negative integers")
            if not callable(getattr(link, "send", None)) or not callable(
                getattr(link, "receive", None)
            ):
                raise TypeError(
                    f"CUDA IPC link for rank {rank} must define send and receive"
                )
            checked[rank] = link
        self._ipc_links = checked
        self._fallback = fallback_transport
        self._timeout_seconds = float(timeout_seconds)
        self._stats = _MutableTransportStats()
        self._failed = False

    @property
    def ipc_peer_ranks(self) -> tuple[int, ...]:
        """Peer ranks whose tensors are routed through CUDA IPC."""
        return tuple(sorted(self._ipc_links))

    def can_pipeline_boundary_batch(
        self,
        *,
        tensor_bytes: int,
        world_size: int,
        rank: int,
        local_world_size: int | None = None,
        include_cross_host: bool = False,
    ) -> bool:
        """Return whether this rank can enqueue its same-host batch work.

        The executor supplies a tensor-size bound derived from ``max_bond``.
        Ranks in one local group must all be connected by CUDA IPC because the
        distributed fallback uses blocking sends. A multi-node forward may
        still pipeline each host's disjoint gates and execute its cross-host
        boundary separately. Capacity is symmetric for a negotiated exchange,
        so every rank makes the same deterministic decision for a valid job.
        """

        if (
            isinstance(tensor_bytes, bool)
            or not isinstance(tensor_bytes, int)
            or tensor_bytes <= 0
            or isinstance(world_size, bool)
            or not isinstance(world_size, int)
            or world_size <= 1
            or (
                local_world_size is not None
                and (
                    isinstance(local_world_size, bool)
                    or not isinstance(local_world_size, int)
                    or local_world_size <= 0
                    or local_world_size > world_size
                    or world_size % local_world_size != 0
                )
            )
            or isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 0 <= rank < world_size
        ):
            return False
        resolved_local_world_size = (
            world_size if local_world_size is None else local_world_size
        )
        node_start = (rank // resolved_local_world_size) * resolved_local_world_size
        expected_peers = set(range(node_start, node_start + resolved_local_world_size))
        expected_peers.remove(rank)
        if set(self._ipc_links) != expected_peers:
            return False
        local_eligible = all(
            _pipelined_boundary_capacity_bytes(link) >= tensor_bytes
            for link in self._ipc_links.values()
        )
        if not local_eligible or not include_cross_host:
            return local_eligible
        if resolved_local_world_size == world_size:
            return True
        if not bool(
            getattr(
                self._fallback,
                "supports_pipelined_boundary_batches",
                False,
            )
        ):
            return False
        eligibility = getattr(
            self._fallback,
            "can_pipeline_boundary_batch",
            None,
        )
        if not callable(eligibility):
            return False
        try:
            return bool(
                eligibility(
                    tensor_bytes=tensor_bytes,
                    world_size=world_size,
                    rank=rank,
                    local_world_size=resolved_local_world_size,
                    include_cross_host=True,
                )
            )
        except TypeError:
            return False

    @property
    def communication_primitive(self) -> str:
        """Primitive or composition that actually transferred tensors."""
        used_cuda_ipc = (
            self._stats.cuda_ipc_messages_sent + self._stats.cuda_ipc_messages_received
            > 0
        )
        used_fallback = (
            self._stats.fallback_messages_sent + self._stats.fallback_messages_received
            > 0
        )
        primitives: list[str] = []
        if used_cuda_ipc:
            primitives.append(CUDA_IPC_TENSOR_PRIMITIVE)
        if used_fallback:
            primitives.append(self._fallback.communication_primitive)
        return "+".join(primitives) if primitives else "no_point_to_point_transfer"

    def stats(self) -> CudaIpcMPSTransportStats:
        """Return logical message and payload counters for each route."""
        return self._stats.snapshot()

    def drain(self) -> None:
        """Finish queued IPC work while retaining reusable peer links."""
        self._require_operational("drain")
        self._stats.drain_count += 1
        errors: list[Exception] = []
        for peer in sorted(self._ipc_links):
            drain = getattr(self._ipc_links[peer], "drain", None)
            if not callable(drain):
                continue
            try:
                drain()
            except Exception as exc:
                errors.append(exc)
        fallback_drain = getattr(self._fallback, "drain", None)
        if callable(fallback_drain):
            try:
                fallback_drain()
            except Exception as exc:
                errors.append(exc)
        if errors:
            self._failed = True
            primary = errors[0]
            for index, error in enumerate(errors[1:], start=1):
                note = (
                    f"CUDA IPC transport drain failure {index}: "
                    f"{type(error).__name__}: {error}"
                )
                add_exception_note(primary, note)
            raise primary

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        """Send one logical tensor to ``dst`` through its selected route."""
        self._require_operational("send")
        link = self._ipc_links.get(dst)
        byte_length = _tensor_bytes(tensor)
        if link is not None:
            link.send(tensor, timeout_seconds=self._timeout_seconds)
            self._stats.cuda_ipc_messages_sent += 1
            self._stats.cuda_ipc_bytes_sent += byte_length
            return
        self._fallback.send(tensor, dst=dst)
        self._stats.fallback_messages_sent += 1
        self._stats.fallback_bytes_sent += byte_length

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        """Receive one logical tensor from ``src`` on the reference device."""
        self._require_operational("receive")
        link = self._ipc_links.get(src)
        if link is None:
            received = self._fallback.receive(src=src, reference=reference)
            self._stats.fallback_messages_received += 1
            self._stats.fallback_bytes_received += _tensor_bytes(received)
            return received
        received = link.receive(
            device=reference.device,
            timeout_seconds=self._timeout_seconds,
        )
        if not isinstance(received, torch.Tensor):
            self._failed = True
            raise TypeError("CUDA IPC MPS receive must return a torch.Tensor")
        if received.dtype != reference.dtype:
            self._failed = True
            raise CudaIpcTensorError(
                "CUDA IPC MPS tensor dtype does not match the local reference: "
                f"received={received.dtype}, expected={reference.dtype}"
            )
        if received.device != reference.device:
            self._failed = True
            raise CudaIpcTensorError(
                "CUDA IPC MPS tensor device does not match the local reference: "
                f"received={received.device}, expected={reference.device}"
            )
        self._stats.cuda_ipc_messages_received += 1
        self._stats.cuda_ipc_bytes_received += _tensor_bytes(received)
        return received

    def _require_operational(self, action: str) -> None:
        if self._failed:
            raise CudaIpcTensorError(
                f"cannot {action} MPS tensor after a CUDA IPC contract failure"
            )


__all__ = (
    "CUDA_IPC_TENSOR_PRIMITIVE",
    "CudaIpcMPSTensorTransport",
    "CudaIpcMPSTransportStats",
)
