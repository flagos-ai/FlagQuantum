"""Bounded process-local storage for immutable accelerator matching tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from flagquantum.qec._surgery.byte_cache import _ByteCache

if TYPE_CHECKING:
    import torch

    from flagquantum.qec.dem.graph import DecodingGraph


@dataclass(frozen=True)
class _TableKey:
    graph: DecodingGraph
    widths: tuple[int, ...]
    window: int
    commit: int
    device: torch.device


@dataclass(frozen=True)
class _DeviceTables:
    pairs: torch.Tensor
    plan: torch.Tensor
    block: int
    count_mask: torch.Tensor | None = None
    retry_mask: bytes = b""

    @property
    def size(self) -> int:
        return (
            self.pairs.nbytes
            + self.plan.nbytes
            + len(self.retry_mask)
            + (0 if self.count_mask is None else self.count_mask.nbytes)
        )


class _PairCache(_ByteCache[_DeviceTables]):
    """Store immutable accelerator matching tables."""


_pair_tables = _PairCache()
