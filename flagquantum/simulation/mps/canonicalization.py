"""Rank-local MPS canonicalization numerics."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .canonical_transfer_dispatch import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
)


def deterministic_mps_qr(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """QR with a non-negative real diagonal convention for stable gauges."""

    q, r = torch.linalg.qr(matrix, mode="reduced")
    diagonal = torch.diagonal(r, dim1=-2, dim2=-1)
    # Reduced QR returns a real diagonal even for complex input. A complex
    # reciprocal can overflow on a nonzero subnormal pivot before cancellation.
    phase = torch.where(torch.signbit(diagonal.real), -1.0, 1.0)
    return q * phase.unsqueeze(-2), phase.unsqueeze(-1) * r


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


def _grouped_residual(tensors: Mapping[int, torch.Tensor], center: int) -> torch.Tensor:
    """Check the same Gram matrices in bounded batches by side and shape."""
    groups: dict[tuple[bool, torch.Size], list[torch.Tensor]] = {}
    reference = next(iter(tensors.values()))
    for wire, t in tensors.items():
        if wire != center:
            groups.setdefault((wire < center, t.shape), []).append(t)
    maxima = []
    for (left, _), sites in groups.items():
        for start in range(0, len(sites), 32):
            part = sites[start : start + 32]
            block = torch.cat(part, dim=0) if len(part) > 1 else part[0]
            if left:
                matrix = block.flatten(1, 2)
                gram = torch.bmm(matrix.mH, matrix)
            else:
                matrix = block.flatten(2, 3)
                gram = torch.bmm(matrix, matrix.mH)
            eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
            maxima.append((gram - eye).abs().amax())
    if not maxima:
        return reference.new_zeros((), dtype=torch.float64)
    return torch.stack(maxima).amax().double()


def local_mixed_canonical_residual(
    tensors: Mapping[int, torch.Tensor],
    center: int,
) -> torch.Tensor:
    """Return the maximum owner-local mixed-canonical residual."""

    if not tensors:
        raise ValueError("MPS canonical residual requires at least one local tensor")
    reference = next(iter(tensors.values()))

    if (
        reference.is_cuda
        and reference.dtype == torch.complex64
        and len(tensors) >= 4
        and not torch.is_grad_enabled()
        and _opt_in_environment_flag("FQ_MPS_GROUPED_RESIDUAL")
        and all(
            t.ndim == 4
            and t.shape[0] == 1
            and t.shape[2] == 2
            and max(t.shape) <= 64
            and t.dtype == reference.dtype
            and t.device == reference.device
            for t in tensors.values()
        )
    ):
        return _grouped_residual(tensors, center)
    residual = torch.zeros((), dtype=torch.float64, device=reference.device)
    for wire, tensor in tensors.items():
        if wire == center:
            continue
        for batch_tensor in tensor:
            if wire < center:
                matrix = batch_tensor.reshape(-1, batch_tensor.shape[-1])
                gram = matrix.mH @ matrix
            else:
                matrix = batch_tensor.reshape(batch_tensor.shape[0], -1)
                gram = matrix @ matrix.mH
            eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
            residual = torch.maximum(
                residual, torch.max(torch.abs(gram - eye)).double()
            )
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
