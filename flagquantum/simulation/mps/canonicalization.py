"""Rank-local MPS canonicalization numerics."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from .canonical_transfer_dispatch import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
)


def deterministic_mps_qr(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """QR with a non-negative real diagonal convention for stable gauges."""

    q, r = torch.linalg.qr(matrix, mode="reduced")
    diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
    magnitude = diagonal.abs()
    phase = torch.where(magnitude > 0, diagonal / magnitude, torch.ones_like(diagonal))
    return q * phase.unsqueeze(-2), phase.conj().unsqueeze(-1) * r


def factor_left_canonical_site(
    tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a left-canonical site and its right-going transfer matrix."""

    bsz, left_dim, physical_dim, right_dim = tensor.shape
    q, transfer = deterministic_mps_qr(
        tensor.reshape(bsz, left_dim * physical_dim, right_dim)
    )
    return q.reshape(bsz, left_dim, physical_dim, q.shape[-1]), transfer


def factor_right_canonical_site(
    tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a left-going transfer matrix and a right-canonical site."""

    bsz, left_dim, physical_dim, right_dim = tensor.shape
    matrix_t = tensor.reshape(bsz, left_dim, physical_dim * right_dim).transpose(-2, -1)
    q, r = deterministic_mps_qr(matrix_t)
    right = q.transpose(-2, -1)
    transfer = r.transpose(-2, -1)
    return transfer, right.reshape(bsz, right.shape[1], physical_dim, right_dim)


def local_mixed_canonical_residual(
    tensors: Mapping[int, torch.Tensor],
    center: int,
) -> torch.Tensor:
    """Return the maximum owner-local mixed-canonical residual."""

    if not tensors:
        raise ValueError("MPS canonical residual requires at least one local tensor")
    reference = next(iter(tensors.values()))
    residual = torch.zeros((), dtype=torch.float64, device=reference.device)
    groups: dict[tuple[bool, tuple[int, ...]], list[torch.Tensor]] = {}
    for wire, tensor in tensors.items():
        if wire == center:
            continue
        for batch_tensor in tensor:
            if wire < center:
                matrix = batch_tensor.reshape(-1, batch_tensor.shape[-1])
                key = (True, tuple(matrix.shape))
            else:
                matrix = batch_tensor.reshape(batch_tensor.shape[0], -1)
                key = (False, tuple(matrix.shape))
            groups.setdefault(key, []).append(matrix)
    for (left_canonical, _shape), matrices in groups.items():
        if len(matrices) == 1:
            matrix = matrices[0]
            gram = matrix.mH @ matrix if left_canonical else matrix @ matrix.mH
        else:
            stacked = torch.stack(matrices)
            gram = (
                torch.bmm(stacked.mH, stacked)
                if left_canonical
                else torch.bmm(stacked, stacked.mH)
            )
        eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device).expand_as(
            gram
        )
        residual = torch.maximum(residual, torch.max(torch.abs(gram - eye)).double())
    return residual


def mps_center_norms(tensor: torch.Tensor) -> torch.Tensor:
    """Return squared state norms represented by one canonical center tensor."""

    return torch.sum(torch.abs(tensor.reshape(tensor.shape[0], -1)) ** 2, dim=1)


__all__ = (
    "absorb_left_canonical_transfer",
    "absorb_right_canonical_transfer",
    "deterministic_mps_qr",
    "factor_left_canonical_site",
    "factor_right_canonical_site",
    "local_mixed_canonical_residual",
    "mps_center_norms",
)
