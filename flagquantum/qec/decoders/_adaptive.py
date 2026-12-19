"""Calibrated host FIFO for CPU, CUDA and opt-in Ascend decoding."""

from __future__ import annotations

from time import perf_counter_ns
from typing import Literal

import numpy as np

from flagquantum.qec.decoders._ascend_bp import AscendDecoder
from flagquantum.qec.decoders._batch_bp import BPPlan
from flagquantum.qec.decoders._realtime import Bits, RealtimeDecoder

Device = Literal["cpu", "cuda", "npu"]


def _pick(count: int, slack: int, cpu: float, cuda: float, npu: float) -> Device:
    """Prefer a feasible head, then drain overdue work at higher throughput."""
    best = min(cuda, npu)
    if count == 1 or count * cpu <= best * 1.1 or cpu <= slack < best:
        return "cpu"
    return "cuda" if cuda <= npu else "npu"


class AdaptiveDecoder(RealtimeDecoder):
    """One consumer per instance. Calibrate with representative bool rows.

    A CUDA FP64 plan enables CUDA. Setting npu_index explicitly opts into
    guarded FP32 Ascend BP and native OSD. Both use the same decoder model.
    No devices are probed on live requests. Slack is in nanoseconds.
    """

    def __init__(
        self,
        plan: BPPlan,
        batch: int = 128,
        *,
        small_batch: int | None = None,
        npu_index: int | None = None,
    ) -> None:
        super().__init__(plan, batch, small_batch=small_batch)
        self._npu = (
            AscendDecoder(
                plan.decoder,
                index=npu_index,
                native_osd=True,
                osd_order=plan._osd_order,
            )
            if npu_index is not None
            else None
        )
        # Unlike padded CUDA graphs, Ascend execution scales with actual rows.
        self._sizes = (
            tuple(
                sorted(
                    {
                        batch,
                        *(n for n in (8, 16, 32, 48, 64, 96, 128, 192) if n < batch),
                    }
                )
            )
            if self._npu is not None
            else ()
        )
        self._cost: dict[tuple[Device, int], float] = {}
        self.retry_rate = 0.0
        self._easy = self._hard = 0.0

    def _dispatch(self, device: Device, rows: Bits, out: Bits) -> int:
        start = perf_counter_ns()
        if device == "npu":
            assert self._npu is not None
            answer = self._npu.decode(rows)
            out[:] = answer.predictions
            self.last_unresolved = int(answer.retried.sum())
        else:
            super().serve(rows, out, 0, route=device)
        return perf_counter_ns() - start

    def calibrate(self, rows: Bits) -> None:
        """Measure each accelerator shape and CPU hit/miss costs outside service."""
        if self._closed:
            raise RuntimeError("decoder closed")
        out = np.empty((self.batch, self.outputs), dtype=bool)
        self._validate(rows, out)
        if len(rows) < self.batch:
            raise ValueError("calibration requires at least one full batch")
        samples: list[list[int]] = [[], []]
        self._dispatch("cpu", rows[:1], out[:1])
        for i in range(len(rows)):
            elapsed = self._dispatch("cpu", rows[i : i + 1], out[:1])
            samples[self.last_unresolved].append(elapsed)
        rate = len(samples[1]) / len(rows)
        costs: dict[tuple[Device, int], float] = {}
        lanes: tuple[tuple[Device, bool], tuple[Device, bool]] = (
            ("cuda", self._gpu is not None),
            ("npu", self._npu is not None),
        )
        for device, available in lanes:
            if not available:
                continue
            sizes = self._sizes if device == "npu" else (self._small_batch, self.batch)
            for size in sizes:
                if not size:
                    continue
                self._dispatch(device, rows[:size], out[:size])
                times = []
                for i in range(5):
                    j = (i * size) % (len(rows) - size + 1)
                    times.append(self._dispatch(device, rows[j : j + size], out[:size]))
                costs[device, size] = float(np.median(times))
        self._easy, self._hard = (
            float(np.mean(group or samples[1 - i])) for i, group in enumerate(samples)
        )
        self.retry_rate = rate
        self._cost = costs

    def _npu_cost(self, size: int) -> float:
        return self._cost.get(("npu", size), float("inf"))

    def dispatch(self, rows: Bits, out: Bits, slack_ns: int) -> tuple[int, Device]:
        """Serve a ready prefix, preserving FIFO order without waiting for arrivals."""
        if self._closed or not self._easy:
            raise RuntimeError("expected an open calibrated decoder")
        count = self._validate(rows, out)
        size = self._small_batch if count <= self._small_batch else self.batch
        cpu = self._easy + self.retry_rate * (self._hard - self._easy)
        cuda = self._cost.get(("cuda", size), float("inf"))
        npu_size = next((n for n in self._sizes if n >= count), size)
        npu = self._npu_cost(npu_size)
        device = _pick(count, slack_ns, cpu, cuda, npu)
        # Shortening every variable-size NPU batch to save the head can
        # starve the tail. Drain the full queue under sustained pressure.
        if npu < cuda and count > 1 and count * cpu > 2 * npu:
            device = "npu"
        elif device == "cpu" and cpu <= slack_ns < npu:
            # A shorter prefix may meet the deadline and still beat serial CPU.
            for n in reversed(self._sizes):
                if (
                    n < count
                    and self._npu_cost(n) <= slack_ns
                    and n * cpu > 1.1 * self._npu_cost(n)
                ):
                    device, count, npu_size = "npu", n, n
                    break
        if device == "cpu":
            count = 1
        elif device == "npu":
            size = npu_size
        elapsed = self._dispatch(device, rows[:count], out[:count])
        # Weight by shot count, so isolated outliers do not flip a busy queue.
        weight = 1.0 - 0.98**count
        self.retry_rate += weight * (self.last_unresolved / count - self.retry_rate)
        if device == "cpu":
            if self.last_unresolved:
                self._hard += 0.02 * (elapsed - self._hard)
            else:
                self._easy += 0.02 * (elapsed - self._easy)
        elif device == "cuda" or count >= size * 0.75:
            key = (device, size)
            self._cost[key] += 0.125 * (elapsed - self._cost[key])
        return count, device
