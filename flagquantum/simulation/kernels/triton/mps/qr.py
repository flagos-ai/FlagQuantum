"""Reduced complex Householder QR for small CUDA MPS pair matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

from .qr_validation import (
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
    row_size: tl.constexpr,
    col_size: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    row_index = tl.arange(0, row_size)
    col_index = tl.arange(0, col_size)
    row = row_index[:, None]
    col = col_index[None, :]
    q_col = row_index[None, :]
    # Accumulate Q^H alongside R. The complex phase keeps the reflector
    # Hermitian, including when the pivot is zero.
    hr = (row == q_col).to(tl.float32)
    hi = tl.zeros((row_size, row_size), tl.float32)
    for k in range(rank):
        xr = tl.sum(tl.where(col == k, ar, 0.0), axis=1)
        xi = tl.sum(tl.where(col == k, ai, 0.0), axis=1)
        scale = tl.max(
            tl.where(
                row_index >= k,
                tl.maximum(tl.abs(xr), tl.abs(xi)),
                0.0,
            ),
            axis=0,
        )
        safe = tl.where(scale > 0.0, scale, 1.0)
        xr = tl.where(row_index >= k, xr / safe, 0.0)
        xi = tl.where(row_index >= k, xi / safe, 0.0)
        norm = tl.sqrt(tl.sum(xr * xr + xi * xi, axis=0))
        pr = tl.sum(tl.where(row_index == k, xr, 0.0), axis=0)
        pi = tl.sum(tl.where(row_index == k, xi, 0.0), axis=0)
        mag = tl.sqrt(pr * pr + pi * pi)
        denominator = tl.where(mag > 0.0, mag, 1.0)
        vr = xr + tl.where(
            row_index == k,
            norm * tl.where(mag > 0.0, pr / denominator, 1.0),
            0.0,
        )
        vi = xi + tl.where(row_index == k, norm * pi / denominator, 0.0)
        squared = tl.sum(vr * vr + vi * vi, axis=0)
        beta = 2.0 / tl.where(squared > 0.0, squared, 1.0)
        ar, ai = _reflect(ar, ai, vr, vi, beta)
        hr, hi = _reflect(hr, hi, vr, vi, beta)
    # Check both factors in registers before writing them back. Comparisons
    # with infinity reject NaNs as well as either sign of infinity.
    finite_q = (tl.abs(hr) < float("inf")) & (tl.abs(hi) < float("inf"))
    finite_r = (tl.abs(ar) < float("inf")) & (tl.abs(ai) < float("inf"))
    valid_q = tl.min(finite_q.to(tl.int32), axis=None)
    valid_r = tl.min(finite_r.to(tl.int32), axis=None)
    tl.store(invalid + batch, (valid_q & valid_r) == 0)
    # Store Q rather than the accumulated Q^H by transposing the register tile
    # through its output address calculation.
    qoff = 2 * ((batch * rows + q_col) * rank + row)
    qmask = (row < rank) & (q_col < rows)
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
    row_size: tl.constexpr,
    col_size: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    row = tl.arange(0, row_size)[:, None]
    col = tl.arange(0, col_size)[None, :]
    offset = 2 * ((batch * rows + row) * cols + col)
    valid = (row < rows) & (col < cols)
    ar = tl.load(data + offset, valid, 0.0)
    ai = tl.load(data + offset + 1, valid, 0.0)
    _factor_and_store(
        ar,
        ai,
        q,
        r,
        invalid,
        rows,
        cols,
        rank,
        row_size,
        col_size,
    )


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
    row_size = 1 << (rows - 1).bit_length()
    col_size = 1 << (cols - 1).bit_length()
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
            row_size,
            col_size,
            num_warps=1 if max(row_size, col_size) <= 16 else 4,
        )
    if _record_qr_invalid(invalid):
        return None
    return q, r


__all__ = ["reduced_pair_qr"]
