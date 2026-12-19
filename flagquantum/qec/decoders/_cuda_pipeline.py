"""Fixed-shape CUDA graph pipeline for high-retry FP64 BP workloads."""

from __future__ import annotations

from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from flagquantum.compute.local import get_platform_runtime
from flagquantum.compute.local.pytorch import (
    create_cuda_graph,
    cuda_current_stream,
    cuda_device_context,
    cuda_event_query,
    cuda_event_record,
    cuda_graph_context,
    cuda_stream_context,
)
from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders._osd_cuda import PAGE_OVERFLOW, _library
from flagquantum.qec.decoders._osd_cuda import solve as solve_full
from flagquantum.qec.decoders._osd_cuda import solve_paged as solve
from flagquantum.qec.dem.model import _count

if TYPE_CHECKING:
    from ._single_bp import SingleBP


@dataclass(frozen=True, eq=False)
class HostBatch:
    """Owned CPU results, independent of subsequent replays."""

    predictions: Tensor
    converged: Tensor
    iterations: Tensor
    retried: Tensor
    valid: Tensor
    mechanisms: Tensor | None = None


def _fixed(
    plan: bp.BPPlan,
    bits: Tensor,
    audit: bool,
    *,
    retry: bool = False,
    single: SingleBP | None = None,
    panel_single: bool = False,
    fast_order: bool = False,
) -> tuple[Tensor, ...]:
    # No CPU inspection or variable-length nonzero in the captured region.
    # Frozen BP decisions must win even if later rounds changed their totals.
    pred, ok, steps, totals = (
        bp._run_chunk(plan, bits) if single is None else single.run(bits)
    )
    if panel_single or fast_order:
        chosen, status = solve_full(
            plan, bits, totals, panel_single=panel_single, fast_order=fast_order
        )
    else:
        chosen, status = (solve_full if retry else solve)(plan, bits, totals)
    obs = bp._parity(chosen, plan._logical_sources, plan._logical_targets, pred.size(1))
    values = (torch.where(ok[:, None], pred, obs), ok, steps, status.masked_fill(ok, 0))
    return (*values, chosen & ~ok[:, None]) if audit else values


def _validate(plan: bp.BPPlan, batch: int, depth: int, *lanes: int) -> None:
    if not isinstance(plan, bp.BPPlan):
        raise TypeError("expected a BPPlan")
    if not _count(batch, name="batch") or not _count(depth, name="depth"):
        raise ValueError("batch and depth must be positive")
    if (
        plan._priors.device.type != "cuda"
        or plan._priors.dtype != torch.float64
        or plan._offsets is None
        or not plan.decoder.osd
    ):
        raise CapabilityError("pipeline requires CUDA FP64, fused checks and OSD")
    if batch * depth <= min(plan.chunk_rows, plan.cuda_osd_rows):
        return
    # Paged slots share no dense slab. Reserve one full, noncaptured
    # retry in addition to every resident graph and its BP workspace.
    d, m = plan._graph.num_detectors, plan._graph.num_mechanisms
    budget = plan.chunk_rows * plan.workspace_per_row
    slot_bytes = plan.workspace_per_row + 64 * m + 256 * d
    if not (
        all(2 <= n <= 32 for n in lanes or (batch,))
        and 32768 <= d <= 32 * (12288 - 96)
        and m > 8192
        and len(plan._updates) <= 4
        and plan.cuda_osd_bytes + batch * depth * slot_bytes <= budget
        and hasattr(_library(), "paged_forward")
    ):
        raise CapabilityError("pipeline slots exceed the plan workspace budget")


class _Slot:
    """One stream, graph-private allocation pool and pinned buffer pair."""

    def __init__(
        self,
        plan: bp.BPPlan,
        batch: int,
        audit: bool,
        single: SingleBP | None = None,
        panel_single: bool = False,
        fast_order: bool = False,
    ) -> None:
        # Captured kernels reference the sorted edge tensor until collection.
        self.single = single
        dev = plan._priors.device
        platform = get_platform_runtime("cuda")
        self.stream: Any = platform.stream(dev)
        self.stream.wait_stream(cuda_current_stream(dev))
        self.done: Any = platform.event(dev)
        self.busy = False
        self.host = torch.empty(
            (batch, plan._graph.num_detectors),
            dtype=torch.bool,
            device="cpu",
            pin_memory=True,
        )
        self.graph = create_cuda_graph()
        with cuda_stream_context(self.stream):
            self.bits = torch.zeros_like(self.host, device=dev)
            # Initialize Triton, CUDA library handles and allocator before capture.
            _fixed(
                plan,
                self.bits,
                audit,
                single=single,
                panel_single=panel_single,
                fast_order=fast_order,
            )
        self.stream.synchronize()
        with cuda_graph_context(self.graph, self.stream):
            self.outputs = _fixed(
                plan,
                self.bits,
                audit,
                single=single,
                panel_single=panel_single,
                fast_order=fast_order,
            )
        self.buffers = tuple(
            torch.empty_like(v, device="cpu", pin_memory=True) for v in self.outputs
        )

    def enqueue(self, rows: Tensor) -> None:
        self.host.copy_(rows)
        with cuda_stream_context(self.stream):
            self.bits.copy_(self.host, non_blocking=True)
            self.graph.replay()
            for dst, src in zip(self.buffers, self.outputs, strict=True):
                dst.copy_(src, non_blocking=True)
            cuda_event_record(self.done, self.stream)
        self.busy = True


class Ticket:
    """Single-consumer handle. Collect even failed requests to release their slots."""

    def __init__(self, slot: _Slot, plan: bp.BPPlan) -> None:
        self._slot: _Slot | None = slot
        # Captured kernels retain raw pointers into the immutable topology.
        self._plan = plan

    def ready(self) -> bool:
        return self._slot is None or cuda_event_query(self._slot.done)

    def result_bit(self) -> bool:
        """Collect one prediction without allocating an owned HostBatch.

        A shape or audit mismatch leaves the ticket available for result().
        Delegate exceptional statuses to the regular replay and error path.
        """
        slot = self._slot
        if slot is None:
            raise RuntimeError("ticket already collected")
        if len(slot.buffers) != 4 or slot.buffers[0].shape != (1, 1):
            raise ValueError(
                "result_bit requires one row, one observable and audit=False"
            )
        slot.done.synchronize()
        if slot.buffers[3].item():
            return bool(self.result().predictions.item())
        try:
            return bool(slot.buffers[0].item())
        finally:
            self._slot = None
            slot.busy = False

    def result(self) -> HostBatch:
        batch, status = self._collect()
        bad = status.nonzero().flatten()
        if len(bad):
            row = int(bad[0])
            reason = (
                "non-finite BP posterior"
                if status[row] == 1
                else "no set of mechanisms explains this syndrome"
            )
            raise CapabilityError(f"batch BP row {row}: {reason}")
        return batch

    def _collect(self) -> tuple[HostBatch, Tensor]:
        """Preserve individual error codes when a slot carries several requests."""
        slot = self._slot
        if slot is None:
            raise RuntimeError("ticket already collected")
        slot.done.synchronize()
        self._slot = None
        try:
            pred, ok, steps, status, *extra = slot.buffers
            # The original input is still owned by this slot. Only failed
            # shots need a full GPU matrix, one at a time, outside capture.
            for i in (status == PAGE_OVERFLOW).nonzero().flatten().tolist():
                with cuda_stream_context(slot.stream):
                    replay = _fixed(
                        self._plan, slot.bits[i : i + 1], bool(extra), retry=True
                    )
                    for dst, src in zip(slot.buffers, replay, strict=True):
                        dst[i : i + 1].copy_(src)
                    del replay
            batch = HostBatch(
                pred.clone(),
                ok.clone(),
                steps.clone(),
                ~ok,
                status == 0,
                extra[0].clone() if extra else None,
            )
            return batch, status.clone()
        finally:
            slot.busy = False


class CudaPipeline:
    """Bounded single-producer queue. Construct before concurrent CUDA work.

    The plan, batch size and number of slots are fixed for the lifetime of
    this object. Each submit snapshots CPU inputs before returning. Collect a
    ticket before reusing its slot. Kernel failures never trigger a CPU retry.
    """

    def __init__(
        self,
        plan: bp.BPPlan,
        batch: int,
        *,
        depth: int = 2,
        audit: bool = False,
        fused_single: bool = False,
        panel_single: bool = False,
        fast_order: bool = False,
    ) -> None:
        _validate(plan, batch, depth)
        if fast_order and (batch != 1 or not 1 <= plan._graph.num_mechanisms <= 8192):
            raise ValueError("fast_order requires batch=1 and 1..8192 mechanisms")
        if panel_single and (batch != 1 or not 16 <= plan._graph.num_detectors < 512):
            raise ValueError("panel_single requires batch=1 and 16..511 detectors")
        single = None
        if fused_single:
            if batch != 1:
                raise ValueError("fused_single requires batch=1")
            from ._single_bp import SingleBP

            single = SingleBP(plan)
        self._plan = plan
        self._slots: list[_Slot] = []
        self._shape = (batch, plan._graph.num_detectors)
        with cuda_device_context(plan._priors.device):
            self._slots = [
                _Slot(plan, batch, audit, single, panel_single, fast_order)
                for _ in range(depth)
            ]

    def submit(self, rows: Tensor) -> Ticket:
        if not self._slots:
            raise RuntimeError("pipeline is closed")
        if (
            not isinstance(rows, Tensor)
            or rows.device.type != "cpu"
            or rows.dtype != torch.bool
            or rows.layout != torch.strided
            or rows.shape != self._shape
        ):
            raise ValueError(f"expected CPU bool syndromes of shape {self._shape}")
        for slot in self._slots:
            if not slot.busy:
                with cuda_device_context(self._plan._priors.device):
                    slot.enqueue(rows)
                return Ticket(slot, self._plan)
        raise RuntimeError("pipeline full: collect a ticket before submitting")

    def close(self) -> None:
        """Drain outstanding GPU work. Uncollected tickets remain readable."""
        for slot in self._slots:
            slot.stream.synchronize()
        self._slots.clear()

    def __enter__(self) -> CudaPipeline:
        return self

    def __exit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
