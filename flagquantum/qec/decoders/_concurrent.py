"""Bounded host decoding with independent CPU lanes and one NPU."""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal

import numpy as np

from flagquantum.qec.decoders._batch_bp import BPPlan
from flagquantum.qec.decoders._pressure import GuardedDecoder
from flagquantum.qec.decoders._realtime import Bits, RealtimeDecoder


@dataclass(frozen=True)
class Completion:
    predictions: Bits
    device: Literal["cpu", "npu"]
    unresolved: int
    started_ns: int
    finished_ns: int
    predicted_ns: int


def _run(lane: RealtimeDecoder, rows: Bits, estimate: int) -> Completion:
    started = perf_counter_ns()
    out = np.empty((len(rows), lane.outputs), dtype=bool)
    if isinstance(lane, GuardedDecoder):
        lane._dispatch("npu", rows, out)
        return Completion(
            out, "npu", lane.last_unresolved, started, perf_counter_ns(), estimate
        )
    lane.serve(rows, out, 0, route="cpu")
    return Completion(
        out, "cpu", lane.last_unresolved, started, perf_counter_ns(), estimate
    )


def _choose_npu(
    count: int,
    slack: int,
    cpu_row: float,
    cpu_lanes: int,
    idle_cpu: bool,
    npu_ns: float,
) -> bool:
    """Preserve a feasible FIFO head and drain overdue bursts at capacity."""
    if count < 8 or not np.isfinite(npu_ns):
        return False
    if cpu_row <= slack < npu_ns:
        return False
    return not idle_cpu or count * cpu_row > cpu_lanes * npu_ns


class ConcurrentDecoder:
    """One producer owns submission and FIFO or indexed polling. All inputs are copied.

    Use one polling mode for the stream lifetime. Use a CPU FP64 BP plan. Pass
    representative rows to calibrate before serving. Pass ``npu_index=None``
    for CPU-only service. Keep unaccepted rows upstream. Drain pending results
    before close. A worker exception is fatal to this stream and propagates to
    the caller.
    """

    def __init__(
        self, plan: BPPlan, *, workers: int = 3, npu_index: int | None = 0
    ) -> None:
        if type(workers) is not int or not 1 <= workers <= 32 or plan._priors.is_cuda:
            raise ValueError("expected a CPU plan and 1 to 32 CPU workers")
        self._npu = (
            GuardedDecoder(plan, npu_index=npu_index) if npu_index is not None else None
        )
        self._cpu = [RealtimeDecoder(plan, batch=8) for _ in range(workers)]
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._device = ThreadPoolExecutor(max_workers=1)
        self._busy: dict[RealtimeDecoder, Future[Completion]] = {}
        self._order: deque[Future[Completion]] = deque()
        self._offsets: dict[Future[Completion], int] = {}
        self._next_offset = 0
        self._indexed: bool | None = None
        self._pending = 0
        self._closed = False
        self._cpu_ns = 0.0
        self._cost: dict[int, float] = {}
        self._error: BaseException | None = None
        self._competing = False
        self._npu_row_ns = 0.0
        self._available = True

    @property
    def pending(self) -> int:
        return self._pending

    def calibrate(self, rows: Bits) -> None:
        if self._closed or self._pending or self._error is not None:
            raise RuntimeError("calibration requires an idle open decoder")
        self._cpu_ns = 0.0
        if self._npu is not None:
            self._device.submit(self._npu.calibrate, rows).result()
            self._npu_row_ns = self._npu._baseline[128] / 128
            self._available = True
            self._cost = self._npu._baseline.copy()
            self._cpu_ns = self._npu._easy + self._npu.retry_rate * (
                self._npu._hard - self._npu._easy
            )
        else:
            out = np.empty((8, self._cpu[0].outputs), dtype=bool)
            started = perf_counter_ns()
            for begin in range(0, len(rows), 8):
                count = min(8, len(rows) - begin)
                self._cpu[0].serve(
                    rows[begin : begin + count], out[:count], 0, route="cpu"
                )
            self._cpu_ns = (perf_counter_ns() - started) / len(rows)
            self._npu_row_ns = 0.0
            self._available = False
            self._cost = {}

    @property
    def predicted_rate(self) -> float:
        """Estimate busy-lane capacity in shots/s at the recent batch mix."""
        if not self._cpu_ns:
            raise RuntimeError("decoder is not calibrated")
        npu = 1e9 / self._npu_row_ns if self._npu_row_ns else 0.0
        return len(self._cpu) * 1e9 / self._cpu_ns + (npu if self._available else 0)

    def update_load(self, *, competing: bool) -> None:
        if type(competing) is not bool:
            raise ValueError("expected a boolean load sample")
        self._competing = competing

    def _check(self) -> None:
        if self._closed or not self._cpu_ns:
            raise RuntimeError("expected an open calibrated decoder")
        if self._error is not None:
            raise RuntimeError("decoder worker failed") from self._error

    def _collect(self) -> None:
        for lane, future in list(self._busy.items()):
            if not future.done():
                continue
            try:
                result = future.result()
            except BaseException as exc:
                self._error = exc
                raise
            del self._busy[lane]
            n = len(result.predictions)
            elapsed = result.finished_ns - result.started_ns
            if lane is self._npu:
                size = next(s for s in self._npu._sizes if s >= n)
                self._npu_row_ns += 0.125 * (elapsed / n - self._npu_row_ns)
                self._available = self._npu.mode != "bypass"
                self._cost[size] += 0.125 * (elapsed - self._cost[size])
            else:
                self._cpu_ns += 0.04 * (elapsed / n - self._cpu_ns)

    def submit(self, rows: Bits, slack_ns: int) -> int:
        """Accept a prefix or return zero. Slack belongs to the oldest ready row."""
        self._check()
        if (
            not isinstance(rows, np.ndarray)
            or rows.dtype != np.bool_
            or rows.ndim != 2
            or rows.shape[1]
            != (self._npu.width if self._npu is not None else self._cpu[0].width)
            or not rows.flags.c_contiguous
            or not len(rows)
        ):
            raise ValueError("expected a nonempty contiguous bool shot matrix")
        self._collect()
        count = min(len(rows), 128 - self._pending)
        if not count:
            return 0
        cpu = next((lane for lane in self._cpu if lane not in self._busy), None)
        cost = float("inf")
        if self._npu is not None and self._npu not in self._busy and count >= 8:
            self._npu.update_load(competing=self._competing)
            grant = self._npu.admit(0, count)
            if self._npu.mode != "bypass":
                size = next(s for s in self._npu._sizes if s >= grant)
                cost = self._cost[size]
                if self._npu.mode == "probe":
                    cost = self._npu._baseline[size]
                count = grant
        lane: RealtimeDecoder
        if _choose_npu(
            count, slack_ns, self._cpu_ns, len(self._cpu), cpu is not None, cost
        ):
            assert self._npu is not None
            lane = self._npu
            pool = self._device
        elif cpu is not None:
            lane = cpu
            pool = self._pool
            # Avoid holding a near-deadline head behind a long CPU batch.
            limit = max(1, int(slack_ns / (1.4 * self._cpu_ns))) if slack_ns > 0 else 8
            count = min(count, 8, limit)
            cost = count * self._cpu_ns
        else:
            return 0
        job = pool.submit(_run, lane, rows[:count].copy(), int(cost))
        self._busy[lane] = job
        self._order.append(job)
        self._offsets[job] = self._next_offset
        self._next_offset += count
        self._pending += count
        return count

    def poll(self, timeout: float = 0.0) -> list[Completion]:
        """Wait at most timeout seconds for progress. Publish only a FIFO prefix."""
        return [item for _, item in self._poll(timeout, indexed=False)]

    def poll_indexed(self, timeout: float = 0.0) -> list[tuple[int, Completion]]:
        """Publish independent completed batches without waiting for the head.

        The first element is a zero-based row offset in the accepted stream.
        Scatter results by offset. Use one polling mode for the stream lifetime.
        """
        return self._poll(timeout, indexed=True)

    def _poll(self, timeout: float, *, indexed: bool) -> list[tuple[int, Completion]]:
        self._check()
        if not np.isfinite(timeout) or timeout < 0:
            raise ValueError("expected finite nonnegative timeout")
        if self._indexed is not None and self._indexed != indexed:
            raise RuntimeError("cannot mix ordered and indexed polling")
        self._indexed = indexed
        available = (
            any(job.done() for job in self._order)
            if indexed
            else bool(self._order and self._order[0].done())
        )
        if timeout and self._busy and not available:
            wait(
                tuple(self._busy.values()), timeout=timeout, return_when=FIRST_COMPLETED
            )
        self._collect()
        ready = []
        # Only publish jobs checked by _collect, including exception handling.
        blocked = set(self._busy.values())
        for job in tuple(self._order):
            if job in blocked:
                if indexed:
                    continue
                break
            self._order.remove(job)
            result = job.result()
            self._pending -= len(result.predictions)
            ready.append((self._offsets.pop(job), result))
        return ready

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True)
            self._device.shutdown(wait=True)
            for lane in self._cpu:
                lane.close()
            if self._npu is not None:
                self._npu.close()
