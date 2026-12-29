"""Directional charge splits with a shared truncation budget."""

from __future__ import annotations

import math
from typing import Protocol

import torch

from .factorization import _gram_eigh_projected_svd, _is_linalg_error


class SpectrumGroup(Protocol):
    """Coordinate a single truncation across independently factored charges."""

    full_rank: int

    def norm(self, matrices: list[torch.Tensor]) -> torch.Tensor: ...

    def select(
        self, spectra: list[torch.Tensor], cap: int, cutoff: float
    ) -> tuple[float, float, list[int]]: ...


def _exact(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Place the orthogonality center on the right without finding a spectrum."""
    rows, columns = matrix.shape
    if rows <= columns:
        return torch.eye(rows, device=matrix.device, dtype=matrix.dtype), matrix
    q, r = torch.linalg.qr(matrix, mode="reduced")
    return q, r


def factor_blocks(
    matrices: list[torch.Tensor],
    cap: int,
    cutoff: float,
    driver: str,
    group: SpectrumGroup | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], float, str]:
    """Factor oriented blocks and normalize the retained state across charges."""
    full_rank = (
        group.full_rank if group else sum(min(matrix.shape) for matrix in matrices)
    )
    if cutoff == 0 and cap >= full_rank:
        length = (
            group.norm(matrices)
            if group
            else (
                torch.stack([matrix.norm().double().square() for matrix in matrices])
                .sum()
                .sqrt()
            )
        )
        if not 0 < float(length) < math.inf:
            raise ValueError("Invalid retained U(1) norm.")
        return [(q, r / length) for q, r in map(_exact, matrices)], 0.0, "u1_exact"

    factors = []
    spectra = []
    used_gram = False
    for matrix in matrices:
        rows, cols = matrix.shape
        # Keep tall blocks on SVD. Forming their left basis via Gram would
        # need another QR, and wide blocks already expose the correct basis.
        gram = (
            driver == "gram_eigh_fp64"
            and matrix.is_cuda
            and 128 <= rows <= cols <= 8192
        )
        if gram:
            try:
                u, _, v = _gram_eigh_projected_svd(matrix, use_fp64=True)
                # Gram eigenvalues can round to zero in the spectral tail.
                # Rank the actual projections and measure their discarded
                # weight in the common orthonormal basis across all charges.
                s, permutation = torch.sort(
                    torch.linalg.vector_norm(v, dim=1), descending=True, stable=True
                )
                retained = permutation[:cap]
                u = u.index_select(1, retained)
                v = v.index_select(0, retained)
            except RuntimeError as exc:
                if not _is_linalg_error(exc):
                    raise
                gram = False
        if not gram:
            u, s, v = torch.linalg.svd(
                matrix, full_matrices=False, driver="gesvd" if matrix.is_cuda else None
            )
        used_gram |= gram
        factors.append((u, s, v, gram))
        spectra.append(s)
    norm, loss, ranks = (group.select if group else select_ranks)(spectra, cap, cutoff)
    result = []
    for (u, s, v, gram), rank in zip(factors, ranks, strict=True):
        k = int(rank)
        right = v[:k] if gram else s[:k, None] * v[:k]
        result.append((u[:, :k], right / norm**0.5))
    return result, loss, "u1_gram_eigh_fp64" if used_gram else "u1_svd"


def select_ranks(
    spectra: list[torch.Tensor], cap: int, cutoff: float
) -> tuple[float, float, list[int]]:
    """Apply the cutoff and stable top-k in ascending charge order."""
    spectrum = torch.cat(spectra)
    order = torch.argsort(spectrum, descending=True, stable=True)[:cap]
    keep = (
        torch.ones_like(order, dtype=torch.bool)
        if cutoff == 0
        else spectrum[order] > cutoff
    )
    keep[0] = True
    mask = torch.zeros_like(spectrum, dtype=torch.bool)
    mask[order] = keep
    counts = [part.sum() for part in torch.split(mask, [s.numel() for s in spectra])]
    weights = spectrum.double().square()
    # Read all ranks and both weights in one synchronization.
    norm, loss, *ranks = torch.stack(
        [
            weights.masked_fill(~mask, 0).sum(),
            weights.masked_fill(mask, 0).sum(),
            *counts,
        ]
    ).tolist()
    if not 0 < norm < math.inf:
        raise ValueError("Invalid retained U(1) norm.")
    return norm, loss, [int(k) for k in ranks]
