"""Single-consumer FIFO dispatch for host-resident FP64 sum-product BP+OSD."""

from __future__ import annotations

from time import perf_counter_ns
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders._cuda_pipeline import CudaPipeline

Bits = NDArray[np.bool_]
Route = Literal["cpu", "cuda", "auto"]


def _use_cuda(ready: int, slack_ns: int, cpu_ns: float, gpu_ns: float) -> bool:
    """Drain overload in batches. Protect a still-feasible head deadline."""
    if ready < 2 or ready * cpu_ns <= gpu_ns * 1.1:
        return False
    return not (cpu_ns <= slack_ns < gpu_ns)


class RealtimeDecoder:
    """Serve a prefix of already-arrived shots without waiting to fill a batch.

    Use one instance per consumer. Pass a CPU or CUDA FP64 BP plan. CUDA
    plans provide the same model and options to both engines. A CPU plan
    stays on CPU. Optional small_batch reserves a second CUDA graph with
    independent latency tracking for lightly loaded queues. With small_batch=1,
    fused_single opts into the experimental eight-round CUDA kernel.
    panel_single selects 16-pivot OSD panels for 16..511 detectors on that
    one-row path only. fast_order enables stable FP64 CUDA sorting for
    1..8192 mechanisms on the same path. Warm up before measuring.
    """

    def __init__(
        self,
        plan: bp.BPPlan,
        batch: int = 32,
        *,
        small_batch: int | None = None,
        fused_single: bool = False,
        panel_single: bool = False,
        fast_order: bool = False,
    ) -> None:
        from flagquantum.qec.decoders._native_osd import CpuLane

        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise ValueError("batch must be a positive integer")
        if small_batch is not None and (
            type(small_batch) is not int or not 0 < small_batch < batch
        ):
            raise ValueError("small_batch must be positive and below batch")
        if not plan.decoder.osd or plan._priors.dtype != torch.float64:
            raise CapabilityError("realtime decoding requires FP64 BP with OSD")
        if fused_single and (small_batch != 1 or not plan._priors.is_cuda):
            raise ValueError("fused_single requires a CUDA plan and small_batch=1")
        if fast_order and (small_batch != 1 or not plan._priors.is_cuda):
            raise ValueError("fast_order requires a CUDA plan and small_batch=1")
        if panel_single and (small_batch != 1 or not plan._priors.is_cuda):
            raise ValueError("panel_single requires a CUDA plan and small_batch=1")
        graph = plan._graph
        self.width = graph.num_detectors
        self.outputs = plan.decoder.model.num_observables
        self.batch = batch
        self._cpu = CpuLane(
            self.width,
            self.outputs,
            graph.columns,
            [e.observables for e in plan.decoder.model.errors],
            plan._osd_order == "least_reliable_first",
            graph.priors,
            plan.decoder.max_iterations,
        )
        self._gpu = CudaPipeline(plan, batch, depth=1) if plan._priors.is_cuda else None
        self._small = (
            CudaPipeline(
                plan,
                small_batch,
                depth=1,
                fused_single=fused_single,
                panel_single=panel_single,
                fast_order=fast_order,
            )
            if self._gpu is not None and small_batch is not None
            else None
        )
        self._small_batch = small_batch or 0
        self.small_gpu_ns = 0.0
        self._pad = torch.zeros((batch, self.width), dtype=torch.bool)
        self._host = self._pad.numpy()
        self.cpu_ns = 0.0
        self.gpu_ns = 0.0
        self.last_unresolved = 0
        self._closed = False

    def serve(
        self, rows: Bits, out: Bits, slack_ns: int, *, route: Route = "auto"
    ) -> tuple[int, Route]:
        """Write a prefix into caller-owned memory and return its length and device.

        slack_ns is the oldest queued shot's deadline minus the current time.
        Use forced routes for calibration. The first auto batch with multiple
        rows probes CUDA once after a CPU measurement. No input is retained.
        """
        if self._closed:
            raise RuntimeError("decoder closed")
        if route not in ("auto", "cuda", "cpu"):
            raise ValueError("invalid route")
        if route == "cuda" and self._gpu is None:
            raise CapabilityError("CUDA route requires a CUDA plan")
        count = self._validate(rows, out)
        small = self._small is not None and count <= self._small_batch
        cost = self.small_gpu_ns if small else self.gpu_ns
        use_gpu = route == "cuda" or (
            route == "auto"
            and self._gpu is not None
            and _use_cuda(count, slack_ns, self.cpu_ns, cost)
        )
        start = perf_counter_ns()
        if use_gpu:
            lane = self._small if small else self._gpu
            assert lane is not None
            width = self._small_batch if small else self.batch
            self._host[:count] = rows[:count]
            self._host[count:width] = False
            result = lane.submit(self._pad[:width]).result()
            out[:count] = result.predictions.numpy()[:count]
            self.last_unresolved = int(result.retried.numpy()[:count].sum())
            elapsed = perf_counter_ns() - start
            estimate = 0.875 * cost + 0.125 * elapsed if cost else float(elapsed)
            if small:
                self.small_gpu_ns = estimate
            else:
                self.gpu_ns = estimate
            return count, "cuda"
        # Re-evaluate queue pressure after each CPU shot in adaptive mode.
        if route == "auto" and self._gpu is not None:
            count = 1
        self.last_unresolved = self._cpu.run(rows[:count], out[:count])
        per_row = (perf_counter_ns() - start) / count
        self.cpu_ns = 0.875 * self.cpu_ns + 0.125 * per_row if self.cpu_ns else per_row
        return count, "cpu"

    def _validate(self, rows: Bits, out: Bits) -> int:
        if (
            rows.ndim != 2
            or rows.shape[1] != self.width
            or not len(rows)
            or out.ndim != 2
            or out.shape[1] != self.outputs
            or rows.dtype != np.bool_
            or out.dtype != np.bool_
            or not out.flags.writeable
            or not rows.flags.c_contiguous
            or not out.flags.c_contiguous
            or np.shares_memory(rows, out)
        ):
            raise ValueError(
                "expected disjoint contiguous bool input and writable output"
            )
        count = min(len(rows), self.batch)
        if len(out) < count:
            raise ValueError("insufficient output capacity")
        return count

    def close(self) -> None:
        if not self._closed and self._gpu is not None:
            self._gpu.close()
        if not self._closed and self._small is not None:
            self._small.close()
        self._closed = True
