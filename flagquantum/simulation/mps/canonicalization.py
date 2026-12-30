"""Rank-local MPS canonicalization numerics."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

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


def square_site_gauge(
    tensor: torch.Tensor, *, left: bool
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Transfer the complete square matrix and leave a site identity."""
    batch, ldim, physical, rdim = tensor.shape
    rows, cols = (ldim * physical, rdim) if left else (ldim, physical * rdim)
    if batch != 1 or rows != cols:
        return None
    eye = torch.eye(rows, dtype=tensor.dtype, device=tensor.device)
    return eye.reshape_as(tensor), tensor.reshape(1, rows, cols)


def deferred_isometries(
    sites: Sequence[torch.Tensor], *, right: bool, send: Callable[[torch.Tensor], None]
) -> list[torch.Tensor]:
    """Send the exact triangular transfer before materializing local Q factors."""
    reflectors: list[tuple[torch.Tensor, torch.Tensor]] = []
    transfer = None
    for site in sites:
        if transfer is not None:
            site = (
                absorb_right_canonical_transfer(site, transfer)
                if right
                else absorb_left_canonical_transfer(transfer, site)
            )
        matrix = site.flatten(2).mT if right else site.flatten(1, 2)
        qr, tau = torch.geqrf(matrix)
        reflectors.append((qr, tau))
        upper = qr[:, : matrix.shape[-1], :].triu()
        transfer = upper.mT if right else upper
    assert transfer is not None
    send(transfer)
    outputs = []
    for (qr, tau), site in zip(reflectors, sites, strict=True):
        q = torch.linalg.householder_product(qr, tau)
        outputs.append((q.mT if right else q).reshape_as(site))
    return outputs


def factor_left_canonical_site(
    tensor: torch.Tensor,
    *,
    normalize_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a left-canonical site and its right-going transfer matrix."""

    bsz, left_dim, physical_dim, right_dim = tensor.shape
    matrix = tensor.reshape(bsz, left_dim * physical_dim, right_dim)
    q, transfer = (
        deterministic_mps_qr(matrix)
        if normalize_phase
        else torch.linalg.qr(matrix, mode="reduced")
    )
    return q.reshape(bsz, left_dim, physical_dim, q.shape[-1]), transfer


def factor_right_canonical_site(
    tensor: torch.Tensor,
    *,
    normalize_phase: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a left-going transfer matrix and a right-canonical site."""

    bsz, left_dim, physical_dim, right_dim = tensor.shape
    matrix_t = tensor.reshape(bsz, left_dim, physical_dim * right_dim).transpose(-2, -1)
    q, r = (
        deterministic_mps_qr(matrix_t)
        if normalize_phase
        else torch.linalg.qr(matrix_t, mode="reduced")
    )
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
        batch, *shape = tensor.shape
        if batch:
            groups.setdefault((wire < center, tuple(shape)), []).append(tensor)
    for (left_canonical, _shape), batches in groups.items():
        # Keep the site batch intact and concatenate in the original site order.
        sites = batches[0] if len(batches) == 1 else torch.cat(batches)
        stacked = sites.flatten(1, 2) if left_canonical else sites.flatten(2, 3)
        if stacked.shape[0] == 1:
            matrix = stacked[0]
            gram = matrix.mH @ matrix if left_canonical else matrix @ matrix.mH
        else:
            stacked = stacked.contiguous()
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


def scale_independent_records(
    records: Sequence[Sequence[dict[str, Any]]], order: Sequence[tuple[int, int]]
) -> None:
    """Restore global Schmidt diagnostics in the original gate order.

    Each independent group starts with unit squared norm and loses its local
    discarded weight at every projection. Its singular values in the full
    state carry the product of the other groups' norms.
    """
    norms: dict[int, float] = {}
    cursors = [iter(group) for group in records]
    for start, reporter in order:
        record = next(cursors[reporter])
        if record["method"] != "svd":
            continue
        scale = math.prod(norm for i, norm in norms.items() if i != start)
        weight = float(record["discarded_weight"])
        norms[start] = max(norms.get(start, 1.0) - weight, 0.0)
        record["discarded_weight"] = scale * weight
        if "singular_value_gap" in record:
            record["singular_value_gap"] *= math.sqrt(scale)


__all__ = (
    "square_site_gauge",
    "scale_independent_records",
    "absorb_left_canonical_transfer",
    "absorb_right_canonical_transfer",
    "deterministic_mps_qr",
    "deferred_isometries",
    "factor_left_canonical_site",
    "factor_right_canonical_site",
    "local_mixed_canonical_residual",
    "mps_center_norms",
)
