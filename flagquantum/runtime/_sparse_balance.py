"""Coordinated assignment of unprocessed sparse blocks in bounded windows."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

import torch
import torch.distributed as dist

from .distributed.context import TorchDistributedContext

# Keep the calibration prefix on the original owner and leave enough work
# after it to justify a single collective.
PREFIX = 12
MIN_BLOCKS = PREFIX + 8


Interval = int | Literal["auto"] | None


def _even(costs: list[int]) -> bool:
    return max(costs) * 100 <= min(costs) * 115


@dataclass
class _Cadence:
    """Use shared integer observations only, never rank-local clocks."""

    width: int = PREFIX
    stable: int = 0

    def update(self, previous: list[int], current: list[int]) -> str:
        if not previous:
            if not _even(current):
                self.width = 8
                return "skew"
            return "initial"
        # Common-mode changes do not affect relative rank throughput.
        ratios = [
            Fraction(new, old) for new, old in zip(current, previous, strict=True)
        ]
        if _even(previous) != _even(current) or max(ratios) * 4 > min(ratios) * 5:
            self.width = 8
            self.stable = 0
            return "change"
        # A sustained skew is predictable but costly if it reverses.
        # Limit the number of blocks exposed to a stale assignment.
        if not _even(current):
            self.width = 8
            self.stable = 0
            return "skew"
        self.stable += 1
        if self.stable >= 2 and self.width < 32:
            self.width = min(32, self.width * 2)
            self.stable = 0
            return "extend"
        return "hold"


def _assign_tail(start: int, stop: int, offset: int, costs: list[int]) -> list[int]:
    """Greedy earliest finish, with a dead band and bounded speed ratios."""
    world = len(costs)
    fastest = min(costs)
    if fastest <= 0:
        raise RuntimeError("sparse pilot failed on another rank")
    if _even(costs):
        return [(block + offset) % world for block in range(start, stop)]
    weights = [min(ns, 4 * fastest) for ns in costs]
    assigned = [0] * world
    owners = []
    for block in range(start, stop):
        preferred = (block + offset) % world
        rank = min(
            range(world),
            key=lambda r: ((assigned[r] + 1) * weights[r], (r - preferred) % world),
        )
        assigned[rank] += 1
        owners.append(rank)
    return owners


@dataclass
class Balance:
    ctx: TorchDistributedContext
    blocks: int
    offset: int
    interval: Interval = None
    cadence: _Cadence = field(default_factory=_Cadence)
    pending: bool = True
    seconds: float = 0.0
    costs: list[int] = field(default_factory=list)
    tail: list[int] = field(default_factory=list)
    windows: list[dict[str, object]] = field(default_factory=list)

    def exchange(self, ns_per_block: int) -> None:
        started = time.perf_counter()
        sample = torch.tensor([ns_per_block], device=self.ctx.device, dtype=torch.int64)
        values = [torch.empty_like(sample) for _ in range(self.ctx.world_size)]
        self.pending = False
        dist.all_gather(values, sample, group=self.ctx.process_group)
        self.costs = torch.cat(values).cpu().tolist()
        self.seconds += time.perf_counter() - started

    def redistribute(self, cost: int, owned: list[int]) -> None:
        previous = self.costs
        self.exchange(cost)
        if min(self.costs) <= 0:
            raise RuntimeError("sparse pilot failed on another rank")
        interval = self.interval
        decision = "fixed"
        if interval == "auto":
            decision = self.cadence.update(previous, self.costs)
            interval = self.cadence.width
        world = self.ctx.world_size
        start = PREFIX * world + len(self.tail)
        stop = self.blocks
        # Fold short tails into the last window. All ranks use the same
        # global boundaries even when they receive different block counts.
        if interval is not None and stop - start >= (interval + 8) * world:
            stop = start + interval * world
        owners = _assign_tail(start, stop, self.offset, self.costs)
        self.pending = stop < self.blocks
        window: dict[str, object] = dict(
            start=start, stop=stop, ns_per_block=self.costs
        )
        if self.interval == "auto":
            window.update(interval=interval, decision=decision)
        self.windows.append(window)
        self.tail.extend(owners)
        owned.extend(
            block for block, rank in enumerate(owners, start) if rank == self.ctx.rank
        )

    def report(self) -> dict[str, object]:
        start = PREFIX * self.ctx.world_size
        moved = sum(
            owner != (i + self.offset) % self.ctx.world_size
            for i, owner in enumerate(self.tail, start)
        )
        return dict(
            prefix_blocks_per_rank=PREFIX,
            ns_per_block=self.windows[0]["ns_per_block"],
            windows=self.windows,
            tail_owners=self.tail,
            moved_blocks=moved,
        )
