"""Optional eight-round FP64 BP for one-row CUDA graph capture."""

from __future__ import annotations

import ctypes as ct
from pathlib import Path

import torch
from torch import Tensor

from flagquantum.compute.local.pytorch import (
    cuda_current_stream_handle,
    cuda_device_context,
)
from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp


class SingleBP:
    """Keep the library and immutable edge ordering alive with the graph."""

    def __init__(self, plan: bp.BPPlan) -> None:
        d, m = plan._graph.num_detectors, plan._graph.num_mechanisms
        if (
            not plan._priors.is_cuda
            or plan._priors.dtype != torch.float64
            or plan._offsets is None
            or plan._osd_starts is None
            or plan.decoder.max_iterations != 8
            or not 0 < plan._max_degree <= 512
            or min(d, m) <= 0
            or max(d, m, plan._variables.numel()) >= 2**30
        ):
            raise CapabilityError(
                "single BP requires eight fused FP64 CUDA rounds and check degree 1..512"
            )
        try:
            self.library = ct.CDLL(
                str(Path(__file__).with_name("_single_bp_kernels.so"))
            )
            self.library.run_bp.argtypes = (
                [ct.c_void_p] + [ct.c_int] * 3 + [ct.c_void_p] * 13
            )
        except (OSError, AttributeError) as exc:
            raise CapabilityError(
                "build the optional single_bp.cu library first"
            ) from exc
        self.plan = plan
        self.edges = torch.argsort(plan._variables, stable=True)
        self.width = ((plan._max_degree + 31) // 32) * 32

    def run(self, bits: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        plan = self.plan
        d = plan._graph.num_detectors
        if (
            bits.shape != (1, d)
            or bits.dtype != torch.bool
            or not bits.is_contiguous()
            or bits.device != plan._priors.device
        ):
            raise ValueError("expected one contiguous boolean row on the plan device")
        selected = (plan._priors < 0).view(1, -1)
        totals = torch.empty_like(plan._priors).view(1, -1)
        messages = plan._priors.new_zeros(plan._variables.numel())
        incoming = torch.empty_like(messages)
        bad = bits.new_zeros(9, dtype=torch.int32)
        steps = bits.new_empty(1, dtype=torch.int32)
        ok = bits.new_empty(1)
        assert plan._offsets is not None and plan._osd_starts is not None
        args = (
            plan._offsets,
            plan._variables,
            bits,
            selected,
            messages,
            incoming,
            bad,
            plan._osd_starts,
            self.edges,
            plan._priors,
            totals,
            steps,
            ok,
        )
        with cuda_device_context(bits.device):
            code = self.library.run_bp(
                cuda_current_stream_handle(bits.device),
                d,
                totals.numel(),
                self.width,
                *[v.data_ptr() for v in args],
            )
        if code:
            raise CapabilityError(f"single BP launch failed ({code})")
        pred = bp._parity(
            selected,
            plan._logical_sources,
            plan._logical_targets,
            plan.decoder.model.num_observables,
        )
        return pred, ok, steps, totals
