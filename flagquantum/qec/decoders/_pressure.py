"""Bounded admission and service-time feedback for shared Ascend devices."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal

import numpy as np

from flagquantum.qec.decoders._adaptive import AdaptiveDecoder, Device
from flagquantum.qec.decoders._batch_bp import BPPlan
from flagquantum.qec.decoders._realtime import Bits

Mode = Literal["normal", "limited", "bypass", "probe"]


@dataclass
class _Pressure:
    """Use shape-normalized device service times, excluding queue delay."""

    mode: Mode = "normal"
    slow: int = 0
    healthy: int = 0
    resume_ns: int = 0
    shared: bool = False

    def observe(self, ratio: float, now: int) -> None:
        self.slow = self.slow + 1 if ratio >= (1.35 if self.shared else 1.55) else 0
        self.healthy = self.healthy + 1 if ratio <= 1.20 else 0
        if ratio >= 3 or (self.mode == "probe" and ratio >= 1.55):
            self.mode = "bypass"
            self.resume_ns = now + 200_000_000
            self.healthy = self.slow = 0
        elif self.slow >= 2:
            self.mode = "limited"
        elif self.healthy >= 3:
            self.mode = "normal"
        elif self.mode == "probe":
            self.mode = "limited"

    def refresh(self, now: int) -> None:
        if self.mode == "bypass" and now >= self.resume_ns:
            self.mode = "probe"


class GuardedDecoder(AdaptiveDecoder):
    """Single consumer. The producer retains all unaccepted FIFO rows.

    Call admit with the current queue depth before enqueueing. A short
    grant is backpressure, not a drop. Already accepted work always drains.
    No telemetry queries are performed on the dispatch thread.
    """

    def __init__(self, plan: BPPlan, *, npu_index: int = 0) -> None:
        super().__init__(plan, 128, small_batch=32, npu_index=npu_index)
        self._pressure = _Pressure()
        self._baseline: dict[int, float] = {}
        self._pad_rows = np.zeros((96, self.width), dtype=bool)
        self.last_npu_ns = 0
        self.last_ratio = 0.0
        self.last_shape = 0

    def calibrate(self, rows: Bits) -> None:
        self._baseline.clear()
        super().calibrate(rows)
        self._baseline = {s: self._cost["npu", s] for s in self._sizes}
        self._pressure = _Pressure()
        self.last_ratio = 0.0

    @property
    def mode(self) -> Mode:
        return self._pressure.mode

    def update_load(self, *, competing: bool) -> None:
        """Report external compute activity, excluding this process."""
        if type(competing) is not bool:
            raise ValueError("expected a boolean load sample")
        self._pressure.shared = competing

    def admit(self, pending: int, offered: int) -> int:
        """Return producer credits. Zero means retry after draining work."""
        if self._closed or not self._baseline:
            raise RuntimeError("expected an open calibrated decoder")
        if any(type(x) is not int or x < 0 for x in (pending, offered)):
            raise ValueError("expected nonnegative queue counts")
        now = perf_counter_ns()
        saturated = pending + offered >= self.batch
        if saturated and self.mode == "bypass":
            # CPU cannot drain a full queue on its own. Cap the time before
            # a full-size probe, even if pressure arrived during cooldown.
            self._pressure.resume_ns = min(self._pressure.resume_ns, now + 8_000_000)
        self._pressure.refresh(now)
        limit = {"normal": 128, "limited": 96, "bypass": 16, "probe": 96}[self.mode]
        if saturated and self.mode in ("limited", "probe"):
            # Preserve full batch throughput while the upstream is blocked.
            limit = self.batch
        return min(offered, max(0, limit - pending))

    def _npu_cost(self, size: int) -> float:
        if self.mode == "bypass":
            return float("inf")
        if self.mode == "probe":
            # A long stall can inflate the online cost beyond the CPU cost
            # for every size. Re-test with the pre-stall calibration.
            return self._baseline[size]
        cost = super()._npu_cost(size)
        if size == 64:
            cost = min(cost, super()._npu_cost(96))
        return cost

    def _dispatch(self, device: Device, rows: Bits, out: Bits) -> int:
        # Calibration must measure real shapes without padding or feedback.
        if device != "npu" or not self._baseline:
            return super()._dispatch(device, rows, out)
        n = len(rows)
        shape = next(s for s in self._sizes if s >= n)
        if shape == 64 and self._baseline[96] < self._baseline[64]:
            self._pad_rows[:n] = rows
            self._pad_rows[n:] = False
            assert self._npu is not None
            start = perf_counter_ns()
            answer = self._npu.decode(self._pad_rows)
            out[:] = answer.predictions[:n]
            self.last_unresolved = int(answer.retried[:n].sum())
            elapsed = perf_counter_ns() - start
            shape = 96
        else:
            elapsed = super()._dispatch(device, rows, out)
        self.last_npu_ns = elapsed
        self.last_shape = shape
        self.last_ratio = elapsed / self._baseline[shape]
        if self.mode == "probe" and self.last_ratio <= 1.2:
            for size, cost in self._baseline.items():
                self._cost["npu", size] = cost
        self._pressure.observe(self.last_ratio, perf_counter_ns())
        return elapsed

    def dispatch(self, rows: Bits, out: Bits, slack_ns: int) -> tuple[int, Device]:
        if not self._baseline:
            raise RuntimeError("expected an open calibrated decoder")
        self._pressure.refresh(perf_counter_ns())
        self.last_npu_ns = self.last_shape = 0
        return super().dispatch(rows, out, slack_ns)
