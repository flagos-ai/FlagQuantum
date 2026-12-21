"""Bounded replay of exact edge contractions and balanced Jacobi splits."""

from __future__ import annotations

from collections.abc import Callable
from threading import local
from typing import NamedTuple

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .models import MPSConfig, MpsSplitInfo
from .svd_dispatch import _jacobi_launcher
from .wide_projection import _capture_graph

_Triple = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _Entry(NamedTuple):
    inputs: _Triple
    graph: torch.cuda.CUDAGraph
    outputs: _Triple


class _EdgeCache(local):
    def __init__(self) -> None:
        self.layers: dict[tuple[torch.device, tuple[tuple[int, ...], ...]], _Layer] = {}
        self.entries: dict[tuple[torch.device, int, int, int], _Entry] = {}


_cache = _EdgeCache()


def eligible_edge(
    left: torch.Tensor,
    right: torch.Tensor,
    gate: torch.Tensor,
    config: MPSConfig,
) -> bool:
    """Replay only ordered, untruncated single-pair Jacobi work on a shard."""
    rows, middle, cols = 2 * left.shape[1], left.shape[3], 2 * right.shape[3]
    rank = min(rows, cols)
    if (
        not left.is_cuda
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or config.cutoff != 0
        or config.svd_driver != "gesvd"
        or config.max_bond is None
        or not 2 <= rank <= config.max_bond <= 64
        or left.shape != (1, rows // 2, 2, middle)
        or right.shape != (1, middle, 2, cols // 2)
        or gate.shape not in ((4, 4), (1, 4, 4))
        or not 1 <= middle <= 64
        or any(
            t.requires_grad or t.device != left.device or t.dtype != torch.complex64
            for t in (left, right, gate)
        )
        or not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
    ):
        return False
    if max(rows, cols) > 32 and not (
        max(rows, cols) == 64
        and rank in (16, 32)
        and config.max_bond == 64
        and config.allow_wide_projection
        and not config.limit_shard_projection
        and _opt_in_environment_flag("FQ_MPS_NARROW_JACOBI")
    ):
        return False
    return True


def try_edge_graph(
    left: torch.Tensor,
    right: torch.Tensor,
    gate: torch.Tensor,
    config: MPSConfig,
    contract: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, MpsSplitInfo] | None:
    """Replay only ordered, untruncated single-pair Jacobi work on a shard."""
    rows, middle, cols = 2 * left.shape[1], left.shape[3], 2 * right.shape[3]
    rank = min(rows, cols)
    if not eligible_edge(left, right, gate, config):
        return None
    with torch.cuda.device(left.device):
        if (
            torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream() != torch.cuda.default_stream()
        ):
            return None
        key = (left.device, rows, middle, cols)
        entry = _cache.entries.get(key)
        inputs = (left, right, gate.reshape(1, 4, 4))
        if entry is None:
            if len(_cache.entries) >= 24:
                return None
            frozen = (
                left.contiguous().clone(),
                right.contiguous().clone(),
                inputs[2].contiguous().clone(),
            )
            solve = _jacobi_launcher()

            def compute() -> _Triple:
                pair = contract(*frozen).reshape(1, rows, cols)
                result = solve(pair, rank, device_report=True)
                if result is None:
                    raise RuntimeError("Unexpected unsupported Jacobi edge shape")
                return result

            graph, outputs = _capture_graph(frozen, compute)
            entry = _Entry(frozen, graph, outputs)
            _cache.entries[key] = entry
        else:
            for dest, src in zip(entry.inputs, inputs, strict=True):
                dest.copy_(src)
        entry.graph.replay()
        a, b, report = entry.outputs
        if report.tolist()[0][0] != 1.0:
            return None
        return (
            a.clone().reshape(1, rows // 2, 2, rank),
            b.clone().reshape(1, rank, 2, cols // 2),
            MpsSplitInfo(
                method="svd",
                rank=rank,
                original_rank=rank,
                discarded_weight=0.0,
                gradient_method="none",
            ),
        )


class _Layer(NamedTuple):
    inputs: tuple[torch.Tensor, ...]
    graph: torch.cuda.CUDAGraph
    outputs: tuple[tuple[torch.Tensor, ...], torch.Tensor]


def replay_edge_layer(
    pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    gate: torch.Tensor,
    contract: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[tuple[torch.Tensor, torch.Tensor, MpsSplitInfo], ...] | None:
    """Group already eligible independent pairs sharing one native operator."""
    device = gate.device
    with torch.cuda.device(device):
        if (
            torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream() != torch.cuda.default_stream()
        ):
            return None
        shapes = tuple((2 * a.shape[1], a.shape[3], 2 * b.shape[3]) for a, b in pairs)
        key = (device, shapes)
        inputs = (gate.reshape(1, 4, 4), *(t for pair in pairs for t in pair))
        entry = _cache.layers.get(key)
        if entry is None:
            if len(_cache.layers) >= 12:
                return None
            frozen = tuple(t.contiguous().clone() for t in inputs)
            solve = _jacobi_launcher()

            def compute() -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
                factors = []
                flags = []
                for i, (rows, _, cols) in enumerate(shapes):
                    pair = contract(frozen[2 * i + 1], frozen[2 * i + 2], frozen[0])
                    result = solve(
                        pair.reshape(1, rows, cols), min(rows, cols), device_report=True
                    )
                    if result is None:
                        raise RuntimeError("Unexpected unsupported Jacobi layer shape")
                    x, y, report = result
                    factors.extend((x, y))
                    flags.append(report[:, 0])
                return tuple(factors), torch.cat(flags)

            graph, outputs = _capture_graph(frozen, compute)
            entry = _Layer(frozen, graph, outputs)
            _cache.layers[key] = entry
        else:
            for dest, src in zip(entry.inputs, inputs, strict=True):
                dest.copy_(src)
        entry.graph.replay()
        outputs, flags = entry.outputs
        if not all(ok == 1.0 for ok in flags.tolist()):
            return None
        results = []
        for i, (rows, _, cols) in enumerate(shapes):
            rank = min(rows, cols)
            results.append(
                (
                    outputs[2 * i].clone().reshape(1, rows // 2, 2, rank),
                    outputs[2 * i + 1].clone().reshape(1, rank, 2, cols // 2),
                    MpsSplitInfo(
                        method="svd",
                        rank=rank,
                        original_rank=rank,
                        discarded_weight=0.0,
                        gradient_method="none",
                    ),
                )
            )
        return tuple(results)
