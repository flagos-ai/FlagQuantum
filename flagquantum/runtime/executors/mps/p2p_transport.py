"""Point-to-point tensor transport boundary for rank-owned MPS forward."""

from __future__ import annotations

from typing import Protocol

import torch

from .transport import _known_shape_p2p, _recv_tensor_p2p, _send_tensor_p2p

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


class _SquareTransferTransport(TorchDistributedMPSTensorTransport):
    """Payload-only transport scoped to an exact canonicalization sweep."""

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
