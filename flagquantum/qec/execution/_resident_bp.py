"""Device-resident sampling and fixed-iteration BP for independent DEMs."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from threading import current_thread

import torch

from ...errors import CapabilityError
from ...simulation.stabilizer._dem_sampling import _EmbeddedStream
from ..decoders import _batch_bp as bp
from ..dem import DetectorErrorModel
from .dem_sampling import _shots


@dataclass(frozen=True, eq=False)
class DecodedBatch:
    """Predictions are usable only where valid is true."""

    predictions: torch.Tensor
    observables: torch.Tensor
    converged: torch.Tensor
    iterations: torch.Tensor
    valid: torch.Tensor

    def counts(self) -> torch.Tensor:
        wrong = (self.predictions != self.observables).any(dim=1)
        ok = self.valid
        return torch.stack(((ok & ~wrong).sum(), (ok & wrong).sum(), (~ok).sum()))


def _resident_osd_rows(plan: bp.BPPlan, budget: int) -> int:
    """Size sequential FP64 BP and OSD on one stream, without retry overlap."""
    d, m = plan._graph.num_detectors, plan._graph.num_mechanisms
    if plan._ordered_edges is None or not (512 <= d <= 4096 and m > 8192):
        return min(plan.chunk_rows, plan.cuda_osd_rows)

    # Retain the general allowance for beliefs, detector and logical parity,
    # predictions and masks throughout both phases. The fused update has two
    # FP64 edge arrays; reserve a third for temporary storage. All are dead
    # when _fixed passes the final beliefs to the packed solver.
    common = 128 + 32 * (
        m + d + plan.decoder.model.num_observables + plan._logical_sources.numel()
    )
    messages = 24 * plan._variables.numel()
    solver = plan.cuda_osd_bytes - plan.workspace_per_row
    return min(65535, budget // (common + max(messages, solver)))


class ResidentBP:
    """Prepare sampling and BP from a single model on the current accelerator.

    Optional CUDA OSD keeps BP decisions on converged rows. Use the creating thread and
    stream throughout. Consume batches incrementally to bound live memory.
    """

    def __init__(
        self,
        model: DetectorErrorModel | str,
        *,
        seed: int | None = None,
        max_iterations: int = 5,
        precision: torch.dtype = torch.float32,
        fuse_checks: bool = False,
        budget_bytes: int = 256 * 1024**2,
        lookup: bool = False,
        osd: bool = False,
        optimize: bool = True,
    ) -> None:
        self._pid = os.getpid()
        self._thread = current_thread()
        if isinstance(model, str):
            from ...simulation.stabilizer._embedded_sampler import (
                _prepare_text_experiment,
                _text_experiment_dem,
            )

            experiment, d, o = _prepare_text_experiment(model, seed)
            gpu = experiment._gpu
            model = DetectorErrorModel.from_stim_text(
                _text_experiment_dem(model, False, False)
            )
            if (model.num_detectors, model.num_observables) != (d, o):
                raise CapabilityError("Circuit and BP model dimensions differ")
        else:
            stream = model.compile_sampler(seed=seed)._active()
            gpu = stream._gpu if isinstance(stream, _EmbeddedStream) else None
        if gpu is None:
            raise CapabilityError(
                "Resident BP requires embedded sampling with FQ_STABILIZER_DEVICE=cuda or mps"
            )
        self.engine = gpu
        d = model.num_detectors
        if d == 0:
            raise CapabilityError("Resident BP requires detectors")
        if lookup and (d > 12 or (1 << d) * (model.num_observables + 6) > budget_bytes):
            raise CapabilityError(
                "BP lookup requires at most 12 detectors and space for the decision table"
            )
        if osd:
            if (
                self.engine.device.type != "cuda"
                or precision != torch.float64
                or not fuse_checks
            ):
                raise CapabilityError(
                    "Resident OSD requires CUDA FP64 and fused checks"
                )
            from ..decoders._osd_cuda import _library

            _library()
        self.plan = bp.prepare_bp(
            model,
            osd=osd,
            max_iterations=max_iterations,
            kernel="native",
            device=self.engine.device,
            precision=precision,
            fuse_checks=fuse_checks,
            budget_bytes=budget_bytes,
        )
        if optimize:
            self.plan = bp._wide_plan(self.plan)
        rows = self.plan.chunk_rows
        if osd:
            rows = _resident_osd_rows(self.plan, budget_bytes)
            if not rows:
                raise CapabilityError("Insufficient workspace for one OSD row")
        self.table: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        if lookup:
            # Enumerate every syndrome with the same frozen BP decisions.
            dev = self.engine.device
            self.weights = 2 ** torch.arange(d, device=dev, dtype=torch.int32)
            pred = torch.empty(
                (1 << d, model.num_observables), device=dev, dtype=torch.bool
            )
            ok = torch.empty(1 << d, device=dev, dtype=torch.bool)
            steps = torch.empty(1 << d, device=dev, dtype=torch.int32)
            valid = torch.empty_like(ok)
            for start in range(0, 1 << d, rows):
                stop = min(start + rows, 1 << d)
                indices = torch.arange(start, stop, device=dev, dtype=torch.int32)
                bits = (indices[:, None] & self.weights).bool()
                (
                    pred[start:stop],
                    ok[start:stop],
                    steps[start:stop],
                    valid[start:stop],
                ) = self._predict(bits)
            self.table = pred, ok, steps, valid

        if self.table is not None:
            rows = min(
                65536,
                self.plan.chunk_rows
                * self.plan.workspace_per_row
                // (8 * self.engine.widths[0] + self.engine.widths[1] + 32),
            )
            rows = max(1, rows)
        self.rows = rows

    def _check_owner(self) -> None:
        if self._pid != os.getpid() or self._thread is not current_thread():
            raise RuntimeError("Resident BP belongs to its creating thread and process")

    def _predict(
        self, bits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.plan.decoder.osd:
            from ..decoders._cuda_pipeline import _fixed

            pred, ok, steps, status = _fixed(self.plan, bits, False, retry=True)
            return pred, ok, steps, status == 0
        pred, ok, steps, _ = bp._run_chunk(self.plan, bits)
        return pred, ok, steps, ok

    def _decode(self, bits: torch.Tensor, obs: torch.Tensor) -> DecodedBatch:
        if self.table is None:
            pred, ok, steps, valid = self._predict(bits)
        else:
            indices = (bits * self.weights).sum(1, dtype=torch.int32).long()
            pred, ok, steps, valid = (
                field.index_select(0, indices) for field in self.table
            )
        return DecodedBatch(pred, obs, ok, steps, valid)

    def batches(self, shots: int) -> Iterator[DecodedBatch]:
        """Yield device results without reading convergence on the host."""
        self._check_owner()
        count = _shots(shots)
        for bits, obs in self.engine.device_batches(count, self.rows):
            yield self._decode(bits, obs)

    def counts(self, shots: int) -> torch.Tensor:
        """Return [valid correct, valid wrong, unresolved] on device."""
        result = torch.zeros(3, device=self.engine.device, dtype=torch.int64)
        for batch in self.batches(shots):
            result += batch.counts()
        return result


class CapturedCounts:
    """Replay BP and reductions on fixed CUDA buffers, keeping draws fresh."""

    @classmethod
    def for_shots(cls, pipe: ResidentBP, shots: int) -> CapturedCounts:
        """Balance a repeated draw across equal graph launches to limit padding."""
        if not _shots(shots):
            raise ValueError("Capture requires a positive reference shot count")
        batches = (shots + pipe.rows - 1) // pipe.rows
        return cls(pipe, (shots + batches - 1) // batches)

    def __init__(self, pipe: ResidentBP, rows: int) -> None:
        from ...compute.local import get_platform_runtime
        from ...compute.local.pytorch import (
            create_cuda_graph,
            cuda_current_stream,
            cuda_device_context,
            cuda_graph_context,
            cuda_stream_context,
        )

        pipe._check_owner()
        device = pipe.engine.device
        if device.type != "cuda":
            raise CapabilityError("Captured BP requires CUDA")
        if type(rows) is not int or not 1 <= rows <= pipe.rows:
            raise ValueError("Capture size exceeds BP row budget")
        self.pipe = pipe
        self.rows = rows
        d, o, _ = pipe.engine.widths
        with cuda_device_context(device):
            self.owner = cuda_current_stream(device)
            self.bits = torch.zeros((rows, d), device=device, dtype=torch.bool)
            self.obs = torch.zeros((rows, o), device=device, dtype=torch.bool)
            self.valid = torch.ones(rows, device=device, dtype=torch.bool)
            stream = get_platform_runtime("cuda").stream(device)
            stream.wait_stream(self.owner)
            with cuda_stream_context(stream):
                self._compute()
            stream.synchronize()
            self.graph = create_cuda_graph()
            with cuda_graph_context(self.graph, stream):
                self.output = self._compute()

    def _compute(self) -> torch.Tensor:
        batch = self.pipe._decode(self.bits, self.obs)
        ok = batch.valid
        wrong = (batch.predictions != self.obs).any(dim=1)
        return torch.stack(
            (
                (self.valid & ok & ~wrong).sum(),
                (self.valid & ok & wrong).sum(),
                (self.valid & ~ok).sum(),
            )
        )

    def counts(self, shots: int) -> torch.Tensor:
        from ...compute.local.pytorch import cuda_current_stream, cuda_device_context

        self.pipe._check_owner()
        device = self.pipe.engine.device
        with cuda_device_context(device):
            if cuda_current_stream(device) != self.owner:
                raise RuntimeError("Captured counts belong to the creating CUDA stream")
            result = torch.zeros(3, device=device, dtype=torch.int64)
            # Random keys are created outside capture. Padding is ignored
            # even if a previous call left nonzero data in unused rows.
            for bits, obs in self.pipe.engine.device_batches(_shots(shots), self.rows):
                n = len(bits)
                self.bits[:n].copy_(bits)
                self.obs[:n].copy_(obs)
                self.valid[:n].fill_(True)
                if n < self.rows:
                    self.valid[n:].fill_(False)
                self.graph.replay()
                result += self.output
            return result
