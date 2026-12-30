"""Point-to-point tensor transport boundary for rank-owned MPS forward."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

import torch

from .transport import (
    _known_shape_p2p,
    _overlap_known_receive,
    _recv_tensor_p2p,
    _send_tensor_p2p,
)

TORCH_DISTRIBUTED_P2P_PRIMITIVE = "torch.distributed_point_to_point"


class MPSTensorTransport(Protocol):
    """Logical tensor transfer used by MPS boundary gates and canonicalization."""

    @property
    def communication_primitive(self) -> str:
        """Primitive or composition that actually transferred tensors."""

    supports_pipelined_boundary_batches: bool

    def can_pipeline_boundary_batch(
        self,
        *,
        tensor_bytes: int,
        world_size: int,
        rank: int,
        local_world_size: int | None = None,
        include_cross_host: bool = False,
    ) -> bool:
        """Whether every peer route can complete one pipelined batch safely."""

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        """Send one logical tensor to an adjacent rank."""

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        """Receive one logical tensor using the reference device and dtype."""


class TorchDistributedMPSTensorTransport:
    """Default point-to-point transport backed by ``torch.distributed``."""

    communication_primitive = TORCH_DISTRIBUTED_P2P_PRIMITIVE
    supports_pipelined_boundary_batches = False

    def can_pipeline_boundary_batch(
        self,
        *,
        tensor_bytes: int,
        world_size: int,
        rank: int,
        local_world_size: int | None = None,
        include_cross_host: bool = False,
    ) -> bool:
        del tensor_bytes, world_size, rank, local_world_size, include_cross_host
        return False

    def __init__(self, process_group: object | None = None) -> None:
        self.process_group = process_group

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        _send_tensor_p2p(tensor, dst=dst, process_group=self.process_group)

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        return _recv_tensor_p2p(
            src=src,
            reference=reference,
            process_group=self.process_group,
        )


class _CappedGateTransport(TorchDistributedMPSTensorTransport):
    """Track the bond dimensions of an ordered zero-cutoff circuit."""

    def __init__(
        self,
        rank: int,
        process_group: object | None,
        sites: int,
        batch: int,
        cap: int,
        *,
        share_splits: bool = False,
    ) -> None:
        super().__init__(process_group)
        self.rank = rank
        self.batch = batch
        self.cap = cap
        self.share_splits = share_splits
        self.shared_projection = False
        self.shared_count = 0
        self.parity_order: torch.Tensor | None = None
        self.parity_count = 0
        self.dimensions = [1] * (sites + 1)
        self.left_before = self.before = self.after = (batch, 1, 2, 1)
        self._pending: tuple[int, torch.Tensor] | None = None

    @contextmanager
    def prefetch(self, src: int, site: int, reference: torch.Tensor) -> Iterator[None]:
        """Receive the next right site during the preceding local split."""
        if self._pending is not None:
            raise RuntimeError("previous MPS boundary receive was not consumed")
        shape = (self.batch, self.dimensions[site], 2, self.dimensions[site + 1])
        buffer = reference.new_empty(shape)
        with _overlap_known_receive(buffer, src, self.process_group):
            yield
        self._pending = (src, buffer)

    def advance(self, left: int, *, boundary: bool, product: bool = False) -> None:
        # All ranks replay the cuts, even for local gates elsewhere. Migration
        # changes ownership but leaves this site-indexed dimension table intact.
        dims = self.dimensions
        right = dims[left + 2]
        width = 2 * min(dims[left], right)
        if product:
            width = min(width, 2 * dims[left + 1])
        inner = min(self.cap, width)
        self.shared_projection = boundary and self.share_splits and width > self.cap
        if self.shared_projection:
            self.shared_count += 1
        if boundary:
            self.left_before = (self.batch, dims[left], 2, dims[left + 1])
            self.before = (self.batch, dims[left + 1], 2, right)
            self.after = (self.batch, inner, 2, right)
        dims[left + 1] = inner

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        # The right owner sends the original site and receives its update.
        expected = self.before if dst < self.rank else self.after
        if tuple(tensor.shape) != expected:
            raise RuntimeError(
                f"expected MPS site {expected}, got {tuple(tensor.shape)}"
            )
        _known_shape_p2p(
            tensor.contiguous(),
            peer=dst,
            sending=True,
            process_group=self.process_group,
        )

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        if self._pending is not None:
            peer, buffer = self._pending
            if peer != src or tuple(buffer.shape) != self.before:
                raise RuntimeError("unexpected prefetched MPS boundary")
            self._pending = None
            return buffer
        site = reference.new_empty(self.before if src > self.rank else self.after)
        _known_shape_p2p(
            site, peer=src, sending=False, process_group=self.process_group
        )
        return site


class _SquareTransferTransport(TorchDistributedMPSTensorTransport):
    """Payload-only transport scoped to a shape-preserving canonicalization sweep."""

    def __init__(self, rank: int, process_group: object | None):
        super().__init__(process_group)
        self.rank = rank

    def send(self, tensor: torch.Tensor, *, dst: int) -> None:
        if (
            tensor.ndim != 4
            or tensor.shape[1] != tensor.shape[2]
            or tensor.shape[3] != 1
        ):
            raise RuntimeError(
                f"expected a square MPS transfer, got {tuple(tensor.shape)}"
            )
        _known_shape_p2p(
            tensor.contiguous(),
            peer=dst,
            sending=True,
            process_group=self.process_group,
        )

    def receive(self, *, src: int, reference: torch.Tensor) -> torch.Tensor:
        bond = reference.shape[1 if src < self.rank else 3]
        transfer = reference.new_empty((reference.shape[0], bond, bond, 1))
        _known_shape_p2p(
            transfer, peer=src, sending=False, process_group=self.process_group
        )
        return transfer


TORCH_DISTRIBUTED_P2P = TorchDistributedMPSTensorTransport()


__all__ = (
    "MPSTensorTransport",
    "TORCH_DISTRIBUTED_P2P",
    "TORCH_DISTRIBUTED_P2P_PRIMITIVE",
    "TorchDistributedMPSTensorTransport",
)
