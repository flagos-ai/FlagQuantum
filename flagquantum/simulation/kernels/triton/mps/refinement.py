"""Double precision correction for a 128-column approximate eigenbasis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

from .._precision import require_complex_operands

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _update(
    h: tl.tensor,
    overlap: tl.tensor,
    energy: tl.tensor,
    out: tl.tensor,
    first: tl.constexpr,
    block: tl.constexpr,
) -> None:
    # One program covers two full rows of interleaved complex numbers.
    k = tl.program_id(0) * block + tl.arange(0, block)
    j = k % 128
    i = (k // 128) % 128
    batch = k // 16384
    di = (batch * 16384 + 129 * i) * 2
    dj = (batch * 16384 + 129 * j) * 2
    li = tl.load(h + di) / tl.load(overlap + di)
    lj = tl.load(h + dj) / tl.load(overlap + dj)
    gap = lj - li
    sr = tl.load(overlap + 2 * k)
    si = tl.load(overlap + 2 * k + 1)
    real = tl.load(h + 2 * k) - sr * lj
    imag = tl.load(h + 2 * k + 1) - si * lj
    tolerance = 1e-7 if first else 1e-11
    # Resolve the retained space and its closest competitor. Near a
    # degeneracy only correct the defect of the overlap matrix.
    safe = (
        ((i >= 63) | (j >= 63))
        & (tl.abs(gap) > tolerance * tl.load(energy + batch))
        & (real * real + imag * imag < 0.04 * gap * gap)
    )
    denominator = tl.where(safe, gap, 1.0)
    tl.store(
        out + 2 * k,
        tl.where(safe, real / denominator, ((i == j).to(tl.float64) - sr) * 0.5),
    )
    tl.store(out + 2 * k + 1, tl.where(safe, imag / denominator, -si * 0.5))


def correction(
    h: torch.Tensor, overlap: torch.Tensor, energy: torch.Tensor, tolerance: float
) -> torch.Tensor:
    """Return a correction matrix for each independent projected system."""
    require_complex_operands(h, overlap)
    if (
        not h.is_cuda
        or h.dtype != torch.complex128
        or h.ndim != 3
        or not 1 <= h.shape[0] <= 5
        or h.shape[1:] != (128, 128)
        or overlap.shape != h.shape
        or energy.device != h.device
        or energy.dtype != torch.float64
        or energy.numel() != h.shape[0]
        or tolerance not in (1e-7, 1e-11)
        or any(
            x.requires_grad or x.is_conj() or x.is_neg() or not x.is_contiguous()
            for x in (h, overlap, energy)
        )
    ):
        raise ValueError(
            "Expected contiguous forward CUDA complex128 systems of order 128 and one float64 energy per system"
        )
    out = torch.empty_like(h)
    with torch.cuda.device(h.device):
        _update[(h.numel() // 256,)](
            torch.view_as_real(h),
            torch.view_as_real(overlap),
            energy,
            torch.view_as_real(out),
            tolerance == 1e-7,
            256,
        )
    return out


__all__ = ["correction"]
