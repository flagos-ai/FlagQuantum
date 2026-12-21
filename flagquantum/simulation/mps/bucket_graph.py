"""Replay small independent pair contractions and checked Jacobi buckets."""

from __future__ import annotations

from collections.abc import Callable
from threading import local
from typing import NamedTuple

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .models import MPSConfig, MpsSplitInfo
from .svd_dispatch import _bucket_jacobi_launcher
from .wide_projection import _capture_graph

_Triple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_Key = tuple[torch.device, int, int, int, int, int, int]


class _Entry(NamedTuple):
    inputs: _Triple
    graph: torch.cuda.CUDAGraph
    outputs: _Triple


class _BucketCache(local):
    def __init__(self) -> None:
        self.entries: dict[_Key, _Entry] = {}


_cache = _BucketCache()


def replay_bucket(
    left: torch.Tensor,
    right: torch.Tensor,
    gate: torch.Tensor,
    config: MPSConfig,
    contract: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[tuple[torch.Tensor, torch.Tensor, MpsSplitInfo], ...] | None:
    """Return a complete checked bucket or leave it to the eager solver."""
    count, rows, _, bond = left.shape
    cols = right.shape[-1]
    if (
        not left.is_cuda
        or not 2 <= count <= 10
        or not 1 <= bond <= 64
        or not 1 <= min(rows, cols) <= max(rows, cols) <= 16
        or min(rows, bond, cols) >= 16
        or left.shape[2] != 2
        or right.shape != (count, bond, 2, cols)
        or gate.shape not in ((4, 4), (1, 4, 4), (count, 4, 4))
        or config.max_bond is None
        or not 1 <= config.max_bond <= 64
        or config.cutoff != 0
        or config.svd_driver != "gesvd"
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or any(
            t.device != left.device or t.dtype != torch.complex64 or t.requires_grad
            for t in (left, right, gate)
        )
        or not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
    ):
        return None
    full = 2 * min(rows, cols)
    rank = min(config.max_bond, full)
    inputs = left, right, gate.reshape(-1, 4, 4)
    key = (left.device, count, rows, bond, cols, rank, inputs[2].shape[0])
    with torch.cuda.device(left.device):
        if (
            torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream() != torch.cuda.default_stream()
        ):
            return None
        entry = _cache.entries.get(key)
        if entry is None:
            if len(_cache.entries) >= 24:
                return None
            frozen = (
                left.contiguous().clone(),
                right.contiguous().clone(),
                inputs[2].contiguous().clone(),
            )
            solve = _bucket_jacobi_launcher()

            def compute() -> _Triple:
                matrices = contract(*frozen).reshape(count, 1, 2 * rows, 2 * cols)
                result = solve(matrices, rank, device_report=True)
                if result is None:
                    raise RuntimeError("Unsupported captured Jacobi bucket")
                return result

            graph, outputs = _capture_graph(frozen, compute)
            entry = _Entry(frozen, graph, outputs)
            _cache.entries[key] = entry
        else:
            for dest, src in zip(entry.inputs, inputs, strict=True):
                dest.copy_(src)
        entry.graph.replay()
        a, b, report = entry.outputs
        diagnostics = report.tolist()
        if not all(ok == 1 for ok, _, _ in diagnostics):
            return None
        # Later replays overwrite graph buffers even if callers retain a site.
        x = a.clone().reshape(count, 1, rows, 2, rank)
        y = b.clone().reshape(count, 1, rank, 2, cols)
        results = []
        for i, (_, gap, weight) in enumerate(diagnostics):
            info = MpsSplitInfo(
                method="svd",
                rank=rank,
                original_rank=full,
                discarded_weight=weight if rank < full else 0.0,
                gradient_method="none",
            )
            if rank < full:
                info["singular_value_gap"] = gap
            results.append((x[i], y[i], info))
        return tuple(results)
