"""Balanced forward splits at the first full-width controlled gate."""

from __future__ import annotations

from threading import local
from typing import NamedTuple

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .models import MPSConfig, MpsSplitInfo
from .wide_projection import _bounded_eigh, _capture_graph, _energy


class _Prepared(NamedTuple):
    pair: torch.Tensor
    energy: torch.Tensor
    reduced: torch.Tensor
    gram: torch.Tensor
    valid: torch.Tensor


def _prepare(left: torch.Tensor, right: torch.Tensor, gate: torch.Tensor) -> _Prepared:
    """For a control-diagonal gate, A = diag(X0, X1) Z up to row order.

    If Xj^H Xj = Rj^H Rj, the retained rows of B = diag(R0, R1) Z
    determine the entire nonzero right singular subspace of A.
    """
    count, width = left.shape[:2]
    g = gate.reshape(-1, 4, 4).cdouble()
    controlled = (g[:, :2, 2:] == 0).all((-1, -2)) & (g[:, 2:, :2] == 0).all((-1, -2))
    blocks = torch.stack((g[:, :2, :2], g[:, 2:, 2:]), 1)
    x = left.cdouble().transpose(1, 2)
    z = (blocks.unsqueeze(2) @ right.cdouble().unsqueeze(1)).flatten(3)
    pair = (x @ z).transpose(1, 2).reshape(count, 2 * width, 2 * width)
    energy = _energy(pair)
    safe = torch.nan_to_num(x, posinf=0.0, neginf=0.0)
    upper, info = torch.linalg.cholesky_ex(safe.mH @ safe, upper=True)
    reduced = (upper @ z).reshape(count, width, 2 * width)
    gram = reduced @ reduced.mH
    valid = (
        controlled
        & (info == 0).all(-1)
        & torch.isfinite(energy)
        & (energy > 0)
        & torch.isfinite(_energy(gram))
    )
    return _Prepared(
        pair, energy, reduced, torch.where(valid[:, None, None], gram, 0.0), valid
    )


def _finish(
    p: _Prepared, values: torch.Tensor, vectors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    coeff = vectors.mH @ p.reduced
    squared = torch.view_as_real(coeff).square().sum((-2, -1))
    s = squared.sqrt()
    # Recover both factors without inverting a Cholesky factor. A singular
    # direction too close to the null space forces a full solve instead.
    right = coeff / s.sqrt().unsqueeze(-1)
    left = (p.pair @ right.mH) / s.unsqueeze(-2)
    diagonal = torch.diag_embed(s)
    a = left.flip(-1).cfloat()
    b = right.flip(-2).cfloat()
    valid = (
        p.valid
        & (s[:, 0] > 1e-5 * p.energy.sqrt())
        & (s.diff(dim=-1).amin(-1) >= 0)
        & ((squared - values).abs().amax(-1) <= 1e-12 * p.energy)
        & ((squared.sum(-1) - p.energy).abs() <= 1e-12 * p.energy)
        & (
            _energy(p.gram @ vectors - vectors * values.unsqueeze(-2))
            <= 1e-24 * p.energy.square()
        )
        & (_energy(left.mH @ left - diagonal) <= 1e-20 * p.energy)
        & (_energy(right @ right.mH - diagonal) <= 1e-20 * p.energy)
        & (_energy(p.pair - left @ right) <= 1e-22 * p.energy)
        & (_energy(p.pair - a.cdouble() @ b.cdouble()) <= 1e-11 * p.energy)
    )
    return a, b, torch.stack((valid, s[:, 0]), -1)


class _Replay(NamedTuple):
    inputs: tuple[torch.Tensor, ...]
    prepare: torch.cuda.CUDAGraph
    prepared: _Prepared
    values: torch.Tensor
    vectors: torch.Tensor
    finish: torch.cuda.CUDAGraph
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _Cache(local):
    def __init__(self) -> None:
        self.entries: dict[tuple[torch.device, int, int, int], _Replay] = {}


_cache = _Cache()


def _capture(inputs: tuple[torch.Tensor, ...]) -> _Replay:
    frozen = tuple(x.contiguous().clone() for x in inputs)
    prepare, p = _capture_graph(frozen, lambda: _prepare(*frozen))
    prepare.replay()
    values, vectors = _bounded_eigh(p.gram, batch_single=True)
    finish, outputs = _capture_graph(
        (*p, values, vectors), lambda: _finish(p, values, vectors)
    )
    return _Replay(frozen, prepare, p, values, vectors, finish, outputs)


def _run(
    left: torch.Tensor, right: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    width = left.shape[1]
    key = (left.device, width, left.shape[0], gate.shape[0])
    inputs = (left, right, gate)
    entry = _cache.entries.get(key)
    if entry is None:
        if sum(k[1] == width for k in _cache.entries) >= 6:
            return None
        entry = _capture(inputs)
        _cache.entries[key] = entry
    else:
        for dest, src in zip(entry.inputs, inputs, strict=True):
            dest.copy_(src)
        entry.prepare.replay()
        values, vectors = _bounded_eigh(entry.prepared.gram, batch_single=True)
        entry.values.copy_(values)
        entry.vectors.copy_(vectors)
    entry.finish.replay()
    return entry.outputs


_Split = tuple[torch.Tensor, torch.Tensor, MpsSplitInfo]


def try_controlled_projection(
    left: torch.Tensor, right: torch.Tensor, gate: torch.Tensor, config: MPSConfig
) -> tuple[_Split, ...] | None:
    """Called only for ordered pairs of a single sharded forward."""
    if left.ndim != 4:
        return None
    width = left.shape[1]
    if (
        width not in (16, 32, 64)
        or (width != 64 and not _opt_in_environment_flag("FQ_MPS_COMPACT_GATES"))
        or left.shape[1:] != (width, 2, width // 2)
        or not 1 <= left.shape[0] <= 5
        or right.shape != (left.shape[0], width // 2, 2, width)
        or gate.shape not in ((4, 4), (1, 4, 4), (left.shape[0], 4, 4))
        or not left.is_cuda
        or any(
            x.dtype != torch.complex64 or x.device != left.device or x.requires_grad
            for x in (left, right, gate)
        )
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or config.max_bond != width
        or config.cutoff != 0
        or config.svd_driver != "gesvd"
        or not config.allow_wide_projection
        or config.limit_shard_projection
        or not _opt_in_environment_flag("FQ_MPS_CONTROLLED_PROJECTION")
        or not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
    ):
        return None
    with torch.cuda.device(left.device):
        if (
            torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream() != torch.cuda.default_stream()
        ):
            return None
        try:
            result = _run(left, right, gate.reshape(-1, 4, 4))
        except torch.linalg.LinAlgError:
            return None
        if result is None:
            return None
        a, b, report = result
        rows = report.tolist()
        if not all(ok for ok, _ in rows):
            return None
        # The reported gap is the last retained singular value. The
        # remaining directions vanish by the two-block rank bound.
        u = a.clone().reshape(-1, width, 2, width)
        v = b.clone().reshape(-1, width, 2, width)
        return tuple(
            (
                u[i : i + 1],
                v[i : i + 1],
                MpsSplitInfo(
                    method="svd",
                    rank=width,
                    original_rank=2 * width,
                    discarded_weight=0.0,
                    singular_value_gap=gap,
                    gradient_method="none",
                ),
            )
            for i, (_, gap) in enumerate(rows)
        )
