"""Bounded, event-driven CUDA microbatching with age-limited coalescing."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from types import TracebackType

import torch
from torch import Tensor

from flagquantum.qec.decoders._batch_bp import BPPlan
from flagquantum.qec.decoders._cuda_pipeline import (
    CudaPipeline,
    HostBatch,
    Ticket,
    _validate,
)
from flagquantum.qec.dem.model import _count


@dataclass(frozen=True)
class Completion:
    """One request in original row order. Check status before using predictions."""

    request_id: int
    batch: HostBatch
    status: Tensor
    capacity: int
    used: int
    wait_ms: float
    latency_ms: float


@dataclass(eq=False)
class _Request:
    index: int
    rows: Tensor
    start: float


@dataclass
class _Lane:
    pipe: CudaPipeline
    staging: Tensor
    requests: list[_Request]
    sent: float = 0
    ticket: Ticket | None = None

    def collect(self) -> list[Completion]:
        if self.ticket is None or not self.ticket.ready():
            return []
        batch, status = self.ticket._collect()
        used = sum(len(r.rows) for r in self.requests)
        offset = 0
        results = []
        for item in self.requests:
            span = slice(offset, offset + len(item.rows))
            part = HostBatch(
                batch.predictions[span],
                batch.converged[span],
                batch.iterations[span],
                batch.retried[span],
                batch.valid[span],
            )
            results.append(
                Completion(
                    item.index,
                    part,
                    status[span],
                    len(self.staging),
                    used,
                    1000 * (self.sent - item.start),
                    1000 * (time.monotonic() - item.start),
                )
            )
            offset += len(item.rows)
        self.requests.clear()
        self.ticket = None
        return results


class MicroBatcher:
    """Poll from a single producer. Ready lanes retire independently.

    Requests are indivisible. Each lane first serves the oldest request that
    fits, then fills holes from younger requests. The largest lane can always
    serve the head. max_wait_ms limits intentional batching delay only while
    a compatible lane is idle. Optional target_ms adjusts the admitted
    backlog above total graph capacity using the slowest request per replay.
    It is a feedback threshold, not a deadline. Call poll regularly, or drain at end of input.
    """

    def __init__(
        self,
        plan: BPPlan,
        *,
        capacities: tuple[int, ...] = (4, 12),
        max_wait_ms: float = 2.0,
        max_rows: int = 32,
        target_ms: float | None = None,
    ) -> None:
        if not capacities or any(not _count(n, name="capacity") for n in capacities):
            raise ValueError("positive capacities required")
        if not math.isfinite(max_wait_ms) or max_wait_ms < 0:
            raise ValueError("invalid batching delay")
        if _count(max_rows, name="queue limit") < max(capacities):
            raise ValueError("queue must fit the largest request")
        if target_ms is not None and (not math.isfinite(target_ms) or target_ms <= 0):
            raise ValueError("expected positive latency target")
        _validate(plan, sum(capacities), 1, *capacities)
        self._target = target_ms
        self._ceiling = max_rows
        self._floor = min(max_rows, sum(capacities))
        self._healthy = 0
        self._width = plan._graph.num_detectors
        self._lanes = [
            _Lane(
                CudaPipeline(plan, n, depth=1),
                torch.empty((n, self._width), dtype=torch.bool, device="cpu"),
                [],
            )
            for n in sorted(capacities, reverse=True)
        ]
        self._wait = max_wait_ms / 1000
        self._limit = max_rows
        self._pending: list[_Request] = []
        self._next = 0
        self._active = 0

    @property
    def outstanding_rows(self) -> int:
        return self._active

    @property
    def admission_limit(self) -> int:
        """Current row budget. Accepted work survives a budget reduction."""
        return self._limit

    def _adapt(self, latency_ms: float) -> None:
        # One observation per graph replay, irrespective of request count.
        if self._target is None:
            return
        if latency_ms > self._target:
            self._limit = max(self._floor, self._limit - 2)
            self._healthy = 0
        elif latency_ms <= 0.9 * self._target:
            self._healthy += 1
            if self._healthy == 8:
                self._limit = min(self._ceiling, self._limit + 1)
                self._healthy = 0
        else:
            self._healthy = 0

    def submit(self, rows: Tensor) -> int:
        """Snapshot a request. Apply backpressure before copying when full."""
        if not self._lanes:
            raise RuntimeError("batcher is closed")
        if (
            not isinstance(rows, Tensor)
            or rows.device.type != "cpu"
            or rows.layout != torch.strided
            or rows.dtype != torch.bool
            or rows.ndim != 2
            or rows.size(1) != self._width
            or not 0 < len(rows) <= len(self._lanes[0].staging)
        ):
            raise ValueError("expected nonempty CPU bool rows within lane capacity")
        if self._active + len(rows) > self._limit:
            raise BufferError("microbatch queue full")
        now = time.monotonic()
        index = self._next
        self._pending.append(_Request(index, rows.clone(), now))
        self._active += len(rows)
        self._next += 1
        return index

    def poll(self, *, flush: bool = False) -> list[Completion]:
        """Reap all ready lanes before scheduling more work without waiting."""
        results = self.collect_ready()
        self.dispatch(flush=flush)
        return results

    def collect_ready(self) -> list[Completion]:
        """Reap only. A saturated producer can refill before the next dispatch."""
        results = []
        for lane in self._lanes:
            finished = lane.collect()
            if finished and self._target is not None:
                self._adapt(max(item.latency_ms for item in finished))
            results.extend(finished)
        self._active -= sum(len(r.status) for r in results)
        return results

    def _pack(self, room: int) -> list[_Request]:
        """Keep the oldest fitting request, then maximize occupied rows.

        Limit subset search to small graphs and bounded lookahead. For each
        attainable size retain the earliest combination of request IDs.
        """
        if room <= 32:
            choices: dict[int, tuple[int, ...]] = {}
            for i, item in enumerate(self._pending):
                size = len(item.rows)
                if size > room:
                    continue
                if not choices:
                    choices[size] = (i,)
                    if size == room:
                        break
                    continue
                for used, indexes in tuple(choices.items()):
                    total = used + size
                    if total <= room:
                        path = (*indexes, i)
                        choices[total] = min(path, choices.get(total, path))
                if room in choices or i >= 31:
                    break
            if choices:
                return [self._pending[i] for i in choices[max(choices)]]
            return []
        selected = []
        for item in self._pending:
            if len(item.rows) <= room:
                selected.append(item)
                room -= len(item.rows)
                if not room:
                    break
        return selected

    def dispatch(self, *, flush: bool = False) -> None:
        """Schedule pending requests on idle lanes without reaping active ones."""
        idle = [lane for lane in self._lanes if lane.ticket is None]
        while self._pending and idle:
            total = sum(len(item.rows) for item in self._pending)
            # Prefer the smallest idle graph covering the backlog, otherwise
            # use the largest free lane. Never wait for a busy large graph.
            lane = next(
                (
                    candidate
                    for candidate in reversed(idle)
                    if len(candidate.staging) >= total
                ),
                idle[0],
            )
            idle.remove(lane)
            batch = self._pack(len(lane.staging))
            room = len(lane.staging) - sum(len(item.rows) for item in batch)
            if not batch:
                break
            if (
                room
                and not flush
                and self._active < self._limit
                and time.monotonic() - batch[0].start < self._wait
            ):
                break
            offset = 0
            for item in batch:
                lane.staging[offset : offset + len(item.rows)].copy_(item.rows)
                offset += len(item.rows)
            lane.staging[offset:].zero_()
            lane.sent = time.monotonic()
            lane.ticket = lane.pipe.submit(lane.staging)
            lane.requests = batch
            for item in batch:
                self._pending.remove(item)

    def drain(self) -> list[Completion]:
        results = []
        while self._active:
            finished = self.poll(flush=True)
            results.extend(finished)
            if not finished:
                time.sleep(0.0001)
        return results

    def close(self) -> None:
        """Drain and discard uncollected results, then release graph pools."""
        try:
            self.drain()
        finally:
            for lane in self._lanes:
                lane.pipe.close()
            self._lanes.clear()

    def __enter__(self) -> MicroBatcher:
        return self

    def __exit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
