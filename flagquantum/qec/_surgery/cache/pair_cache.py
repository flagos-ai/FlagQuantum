"""Bounded process-local storage for accelerator matching tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from flagquantum.qec._surgery.cache.byte_cache import _ByteCache

if TYPE_CHECKING:
    import torch

    from flagquantum.qec._surgery.accelerators.triton_decisions import _Decisions
    from flagquantum.qec.dem.graph import DecodingGraph


@dataclass(frozen=True)
class _TableKey:
    graph: DecodingGraph
    widths: tuple[int, ...]
    window: int
    commit: int
    device: torch.device

    @classmethod
    def for_schedule(
        cls,
        graph: DecodingGraph,
        widths: tuple[int, ...],
        window: int,
        commit: int,
        device: torch.device,
    ) -> _TableKey:
        # No intermediate cut can fire beyond the last round. Keep invalid
        # schedules distinct so a warm hit cannot bypass their validation.
        if 1 <= commit < window and window > len(widths):
            window, commit = len(widths) + 1, 1
        return cls(graph, widths, window, commit, device)


@dataclass(frozen=True)
class _DeviceTables:
    pairs: torch.Tensor
    plan: torch.Tensor
    block: int
    count_mask: torch.Tensor | None = None
    retry_mask: bytes = b""
    sources: torch.Tensor | None = None
    other: _DeviceTables | None = None

    @property
    def size(self) -> int:
        return (
            self.pairs.nbytes
            + self.plan.nbytes
            + len(self.retry_mask)
            + (0 if self.sources is None else self.sources.nbytes)
            + (0 if self.other is None else self.other.size)
            + (0 if self.count_mask is None else self.count_mask.nbytes)
        )


class _PairCache(_ByteCache[_DeviceTables]):
    """Store immutable accelerator matching tables."""


_pair_tables = _PairCache()

# Mutable native decisions are scoped to one stream and have their own
# budget. Keep Triton optional for CPU and Metal callers.
_decision_tables: _ByteCache[_Decisions] = _ByteCache(limit=4, budget=24 * 1024**2)
