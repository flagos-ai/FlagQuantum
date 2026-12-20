"""Checked Cholesky QR for consecutive equal-width sites of an inward sweep."""

from __future__ import annotations

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .canonical_transfer_dispatch import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
)


def _factor_chain(
    sites: list[torch.Tensor], *, right: bool
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
    """Propagate small triangular factors first, then solve all isometries together."""
    n = sites[0].shape[1]
    matrices: list[torch.Tensor] = []
    factors: list[torch.Tensor] = []
    statuses: list[torch.Tensor] = []
    eye = torch.eye(n, dtype=torch.complex128, device=sites[0].device)
    for site in sites:
        if factors:
            transfer = factors[-1].to(site.dtype)
            site = (
                absorb_right_canonical_transfer(site, transfer.mT)
                if right
                else absorb_left_canonical_transfer(transfer, site)
            )
        matrix = site.reshape(1, n, 2 * n).mT if right else site.reshape(1, 2 * n, n)
        a = matrix.to(torch.complex128)
        matrices.append(a)
        # A failed step invalidates the whole speculative chain. Keep bad
        # pivots and non-finite values out of subsequent library solves.
        safe = torch.nan_to_num(a, posinf=0.0, neginf=0.0)
        gram = safe.mH @ safe
        r, info = torch.linalg.cholesky_ex(gram, upper=True)
        factors.append(torch.where((info == 0)[:, None, None], r, eye))
        statuses.append(info)

    inputs = torch.cat(matrices)
    upper = torch.cat(factors)
    q = torch.linalg.solve_triangular(
        upper, torch.nan_to_num(inputs, posinf=0.0, neginf=0.0), upper=True, left=False
    )
    defect = (q.mH @ q - eye).abs().amax()
    out = q.to(sites[0].dtype)
    transfers = upper.to(sites[0].dtype)
    # Recheck reconstruction after rounding both factors to storage precision.
    residual = out.to(inputs.dtype) @ transfers.to(inputs.dtype) - inputs
    error = torch.view_as_real(residual).square().sum((1, 2, 3))
    energy = torch.view_as_real(inputs).square().sum((1, 2, 3))
    valid = (
        (torch.cat(statuses) == 0).all()
        & (defect < 1e-9)
        & torch.isfinite(energy).all()
        & (error <= 1e-12 * energy).all()
    )
    if not bool(valid):
        return None
    canonical = out.mT if right else out
    last = transfers[-1:].clone()
    return canonical.reshape(-1, n, 2, n).split(1), last.mT if right else last


def chain_enabled(site: torch.Tensor) -> bool:
    if (
        not site.is_cuda
        or site.dtype != torch.complex64
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
        or not _opt_in_environment_flag("FQ_MPS_CHAIN_QR", "1")
    ):
        return False
    with torch.cuda.device(site.device):
        return not torch.cuda.is_current_stream_capturing()


def try_canonical_chain(
    sites: list[torch.Tensor], *, right: bool
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
    """Reject unsupported groups without modifying any input site."""
    if not 2 <= len(sites) <= 8 or not chain_enabled(sites[0]):
        return None
    if any(
        x.shape != (1, 64, 2, 64)
        or x.device != sites[0].device
        or x.dtype != torch.complex64
        or x.requires_grad
        for x in sites
    ):
        return None
    return _factor_chain(sites, right=right)
