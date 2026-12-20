"""Checked leading subspace for balanced 128 by 128 forward splits."""

from __future__ import annotations

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .models import MPSConfig
from .training_policy import _auto_enabled

_WideSplit = tuple[torch.Tensor, torch.Tensor, list[tuple[float, float]]]


def _energy(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(x).square().sum((-3, -2, -1))


def _project(matrix: torch.Tensor) -> _WideSplit | None:
    """Reject the whole group if the retained space cannot be resolved."""
    # The Gram matrix squares the conditioning. Form and diagonalize it
    # in double precision. Never pass a nonfinite matrix to the eigensolver.
    a = matrix.to(torch.complex128)
    energy = _energy(a)
    safe = torch.where(torch.isfinite(energy)[..., None, None], a, 0.0)
    gram = safe @ safe.mH
    try:
        values, vectors = torch.linalg.eigh(gram)
    except torch.linalg.LinAlgError:
        return None

    # Measure singular values and discarded weight in the original space.
    # In particular, do not take square roots of noisy null eigenvalues.
    coefficients = vectors.mH @ safe
    squared = torch.view_as_real(coefficients).square().sum((-2, -1))
    last = squared[..., 64].sqrt()
    first = squared[..., 63].sqrt()
    gap = last - first
    tail = squared[..., :64].sum(-1)
    scale = squared[..., 64:].sqrt().sqrt()
    # Reverse the retained columns to preserve descending order.
    left = (vectors[..., 64:] * scale.unsqueeze(-2)).flip(-1).to(matrix.dtype)
    right = (coefficients[..., 64:, :] / scale.unsqueeze(-1)).flip(-2).to(matrix.dtype)

    residual = _energy(gram @ vectors - vectors * values.unsqueeze(-2))
    reconstructed = left.to(a.dtype) @ right.to(a.dtype)
    loss = _energy(a - reconstructed)
    valid = (
        torch.isfinite(energy)
        & (energy > 0)
        & (gap > 1e-5 * energy.sqrt())
        & (residual <= 1e-24 * energy.square())
        & ((squared - values).abs().amax(-1) <= 1e-12 * energy)
        & ((squared.sum(-1) - energy).abs() <= 1e-12 * energy)
        & ((loss - tail).abs() <= 1e-11 * energy)
    )
    report = torch.stack((valid, gap, tail), -1).reshape(-1, 3).tolist()
    if not all(ok for ok, _, _ in report):
        return None
    return left, right, [(g, t) for _, g, t in report]


def try_wide_projection(
    matrix: torch.Tensor,
    config: MPSConfig,
    driver: str | None,
    *,
    sharded: bool = False,
) -> _WideSplit | None:
    """Called only for balanced forward splits. Keep the strict SVD fallback."""
    if (
        matrix.shape[-2:] != (128, 128)
        or matrix.ndim not in (3, 4)
        or matrix.shape[-3] != 1
        or not 1 <= matrix.shape[0] <= 32
        or not matrix.is_cuda
        or matrix.dtype != torch.complex64
        or matrix.requires_grad
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or config.max_bond != 64
        or config.cutoff != 0
        or driver != "gesvd"
        or not _opt_in_environment_flag("FQ_MPS_WIDE_PROJECTION", "1")
    ):
        return None
    with torch.cuda.device(matrix.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        if sharded:
            if not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS"):
                return None
        elif not _auto_enabled(matrix.device):
            return None
        return _project(matrix)
