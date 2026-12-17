"""Bounded FIFO service for host-resident correlated matching."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter_ns

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec.adapters._correlated import CorrelatedMatcher

Bits = NDArray[np.bool_]
Times = NDArray[np.int64]


@dataclass(frozen=True)
class Delivery:
    """A contiguous range of input indices, with original arrival timestamps."""

    offset: int
    predictions: Bits
    arrivals_ns: Times
    started_ns: int
    finished_ns: int


def _batch_size(ready: int, limit: int, slack: int, cost: int) -> int:
    """Protect a feasible head. Drain overdue bursts at capacity."""
    if slack < cost:
        return min(ready, limit)
    return min(ready, limit, slack // cost)


class MatchingStream:
    """One producer and one FIFO reader, possibly the same thread.

    Submit accepts a prefix only. Retain and retry the suffix with unchanged
    perf_counter_ns arrivals. Pending includes finished but unread predictions.
    Call finish to stop accepting and flush partial batches, then read until
    empty and close. A worker failure is terminal and surfaces on the caller.
    """

    def __init__(
        self,
        dem_text: str,
        *,
        workers: int = 2,
        capacity: int = 64,
        max_batch: int = 16,
        deadline_ns: int = 1_000_000,
        hold_ns: int = 150_000,
        row_ns: int = 35_000,
    ) -> None:
        for value in (workers, capacity, max_batch, deadline_ns, row_ns):
            if type(value) is not int or value < 1:
                raise ValueError("expected positive integer settings")
        if type(hold_ns) is not int or not 0 <= hold_ns < deadline_ns:
            raise ValueError("hold must be nonnegative and below the deadline")
        if max_batch > capacity:
            raise ValueError("batch exceeds capacity")
        lanes = [CorrelatedMatcher(dem_text) for _ in range(workers)]
        self._rows = np.empty((capacity, lanes[0].num_detectors), dtype=bool)
        self._times = np.empty(capacity, dtype=np.int64)
        self._limit = max_batch
        self._deadline = deadline_ns
        self._hold = hold_ns
        self._cost = row_ns
        self._cv = Condition()
        self._accepted = self._assigned = self._read = 0
        self._last = -1
        self._done: dict[int, Delivery] = {}
        self._finishing = False
        self._error: BaseException | None = None
        self._threads: list[Thread] = []
        try:
            for lane in lanes:
                thread = Thread(target=self._worker, args=(lane,), daemon=True)
                thread.start()
                self._threads.append(thread)
        except BaseException:
            self.close()
            raise

    @property
    def pending(self) -> int:
        with self._cv:
            return self._accepted - self._read

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError("matching worker failed") from self._error

    def submit(self, rows: Bits, arrivals_ns: Times) -> int:
        """Copy as many already-arrived rows as fit, returning zero when full."""
        if (
            not isinstance(rows, np.ndarray)
            or rows.dtype != np.bool_
            or rows.ndim != 2
            or rows.shape[1] != self._rows.shape[1]
            or not isinstance(arrivals_ns, np.ndarray)
            or arrivals_ns.dtype != np.int64
            or arrivals_ns.shape != (len(rows),)
        ):
            raise ValueError("expected boolean detector rows and int64 arrival times")
        with self._cv:
            self._check()
            if self._finishing:
                raise RuntimeError("input is closed")
            cap = len(self._times)
            n = min(len(rows), cap - (self._accepted - self._read))
            if not n:
                return 0
            times = arrivals_ns[:n]
            if (
                int(times[0]) < max(0, self._last)
                or int(times[-1]) > perf_counter_ns()
                or (n > 1 and np.any(times[1:] < times[:-1]))
            ):
                raise ValueError("expected ordered elapsed arrivals")
            pos = self._accepted % cap
            first = min(n, cap - pos)
            self._rows[pos : pos + first] = rows[:first]
            self._times[pos : pos + first] = times[:first]
            if first < n:
                self._rows[: n - first] = rows[first:n]
                self._times[: n - first] = times[first:]
            self._last = int(times[-1])
            self._accepted += n
            self._cv.notify_all()
            return n

    def _take(self) -> tuple[int, Bits, Times] | None:
        with self._cv:
            while self._error is None:
                ready = self._accepted - self._assigned
                if not ready:
                    if self._finishing:
                        return None
                    self._cv.wait()
                    continue
                start = self._assigned
                cap = len(self._times)
                pos = start % cap
                age = perf_counter_ns() - int(self._times[pos])
                slack = self._deadline - age
                wait = min(self._hold - age, slack - (ready + 1) * self._cost)
                if wait > 0 and ready < self._limit and not self._finishing:
                    self._cv.wait(wait / 1e9)
                    continue
                n = _batch_size(ready, self._limit, slack, self._cost)
                self._assigned += n
                if n < ready:
                    self._cv.notify_all()
                # In-flight slots are reserved until FIFO delivery.
                if pos + n <= cap:
                    return (
                        start,
                        self._rows[pos : pos + n],
                        self._times[pos : pos + n].copy(),
                    )
                idx = np.arange(pos, pos + n) % cap
                return start, self._rows[idx], self._times[idx]
            return None

    def _worker(self, lane: CorrelatedMatcher) -> None:
        try:
            while (job := self._take()) is not None:
                offset, rows, times = job
                t = perf_counter_ns()
                y = lane.decode_batch(rows)
                end = perf_counter_ns()
                with self._cv:
                    self._cost = max(1, (7 * self._cost + (end - t) // len(rows)) // 8)
                    self._done[offset] = Delivery(offset, y, times, t, end)
                    self._cv.notify_all()
        except BaseException as exc:
            with self._cv:
                if self._error is None:
                    self._error = exc
                self._cv.notify_all()

    def read(self, timeout: float | None = None) -> Delivery | None:
        """Wait up to timeout seconds for the FIFO head, or poll with zero."""
        with self._cv:
            self._cv.wait_for(
                lambda: (
                    self._read in self._done
                    or self._error is not None
                    or (self._finishing and self._accepted == self._read)
                ),
                timeout,
            )
            self._check()
            result = self._done.pop(self._read, None)
            if result is not None:
                self._read += len(result.predictions)
            return result

    def finish(self) -> None:
        with self._cv:
            self._finishing = True
            self._cv.notify_all()

    def close(self) -> None:
        """Join workers. Remaining completed predictions can still be read."""
        self.finish()
        for thread in self._threads:
            thread.join()
        self._check()
