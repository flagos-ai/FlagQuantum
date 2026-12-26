"""Reduced complex Householder QR for small CUDA MPS pair matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

from flagquantum.simulation.mps.qr_validation import (
    _native_qr_only,
    _record_qr_invalid,
)

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _reflect(
    ar: tl.tensor, ai: tl.tensor, vr: tl.tensor, vi: tl.tensor, beta: tl.tensor
) -> tuple[tl.tensor, tl.tensor]:
    # H A = A - beta v (v^H A).
    dr = beta * tl.sum(vr[:, None] * ar + vi[:, None] * ai, axis=0)
    di = beta * tl.sum(vr[:, None] * ai - vi[:, None] * ar, axis=0)
    return (
        ar - (vr[:, None] * dr[None, :] - vi[:, None] * di[None, :]),
        ai - (vr[:, None] * di[None, :] + vi[:, None] * dr[None, :]),
    )


@jit
def _factor_and_store(
    ar: tl.tensor,
    ai: tl.tensor,
    q: tl.tensor,
    r: tl.tensor,
    invalid: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    rank: tl.constexpr,
    size: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    i = tl.arange(0, size)
    row = i[:, None]
    col = i[None, :]
    # Accumulate Q^H alongside R. The complex phase keeps the reflector
    # Hermitian, including when the pivot is zero.
    hr = (row == col).to(tl.float32)
    hi = tl.zeros((size, size), tl.float32)
    for k in range(rank):
        xr = tl.sum(tl.where(col == k, ar, 0.0), axis=1)
        xi = tl.sum(tl.where(col == k, ai, 0.0), axis=1)
        scale = tl.max(
            tl.where(i >= k, tl.maximum(tl.abs(xr), tl.abs(xi)), 0.0), axis=0
        )
        safe = tl.where(scale > 0.0, scale, 1.0)
        xr = tl.where(i >= k, xr / safe, 0.0)
        xi = tl.where(i >= k, xi / safe, 0.0)
        norm = tl.sqrt(tl.sum(xr * xr + xi * xi, axis=0))
        pr = tl.sum(tl.where(i == k, xr, 0.0), axis=0)
        pi = tl.sum(tl.where(i == k, xi, 0.0), axis=0)
        mag = tl.sqrt(pr * pr + pi * pi)
        denominator = tl.where(mag > 0.0, mag, 1.0)
        vr = xr + tl.where(
            i == k, norm * tl.where(mag > 0.0, pr / denominator, 1.0), 0.0
        )
        vi = xi + tl.where(i == k, norm * pi / denominator, 0.0)
        squared = tl.sum(vr * vr + vi * vi, axis=0)
        beta = 2.0 / tl.where(squared > 0.0, squared, 1.0)
        ar, ai = _reflect(ar, ai, vr, vi, beta)
        hr, hi = _reflect(hr, hi, vr, vi, beta)
    # Check both factors in registers before writing them back. Comparisons
    # with infinity reject NaNs as well as either sign of infinity.
    finite = (tl.abs(hr) < float("inf")) & (tl.abs(hi) < float("inf"))
    finite &= (tl.abs(ar) < float("inf")) & (tl.abs(ai) < float("inf"))
    tl.store(invalid + batch, tl.min(finite.to(tl.int32), axis=None) == 0)
    qoff = 2 * ((batch * rows + col) * rank + row)
    qmask = (row < rank) & (col < rows)
    tl.store(q + qoff, hr, qmask)
    tl.store(q + qoff + 1, -hi, qmask)
    roff = 2 * ((batch * rank + row) * cols + col)
    rmask = (row < rank) & (col < cols)
    tl.store(r + roff, tl.where(row <= col, ar, 0.0), rmask)
    tl.store(r + roff + 1, tl.where(row <= col, ai, 0.0), rmask)


@jit
def _pair_qr_kernel(
    data: tl.tensor,
    q: tl.tensor,
    r: tl.tensor,
    invalid: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    rank: tl.constexpr,
    size: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    i = tl.arange(0, size)
    row = i[:, None]
    col = i[None, :]
    offset = 2 * ((batch * rows + row) * cols + col)
    valid = (row < rows) & (col < cols)
    ar = tl.load(data + offset, valid, 0.0)
    ai = tl.load(data + offset + 1, valid, 0.0)
    _factor_and_store(ar, ai, q, r, invalid, rows, cols, rank, size)


def reduced_pair_qr(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute a forward-only reduced QR of an eligible complex64 batch."""
    if (
        matrix.ndim not in (3, 4)
        or not matrix.is_cuda
        or matrix.dtype != torch.complex64
        or matrix.requires_grad
        or not matrix.numel()
        or max(matrix.shape[-2:]) > 64
        or matrix.numel() >= 2**30
    ):
        raise ValueError(
            "MPS QR requires a nonempty forward CUDA complex64 batch up to 64x64"
        )
    if _native_qr_only():
        return None
    rows, cols = matrix.shape[-2:]
    rank = min(rows, cols)
    size = 1 << (max(rows, cols) - 1).bit_length()
    q = matrix.new_empty((*matrix.shape[:-2], rows, rank))
    r = matrix.new_empty((*matrix.shape[:-2], rank, cols))
    count = matrix.numel() // (rows * cols)
    invalid = torch.empty(count, device=matrix.device, dtype=torch.int32)
    with torch.accelerator.device_index(matrix.device.index):
        _pair_qr_kernel[(count,)](
            torch.view_as_real(matrix.resolve_conj().resolve_neg().contiguous()),
            torch.view_as_real(q),
            torch.view_as_real(r),
            invalid,
            rows,
            cols,
            rank,
            size,
            num_warps=1 if size <= 16 else 4,
        )
    if _record_qr_invalid(invalid):
        return None
    return q, r


__all__ = ["reduced_pair_qr"]
