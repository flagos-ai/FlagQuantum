"""Fuse a small square MPS contraction and its forward Householder split."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

from flagquantum.simulation.mps.qr_validation import (
    _native_qr_only,
    _record_qr_invalid,
)

from .qr import _factor_and_store
from .two_site import _physical_channels

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _gate_row(
    gate: tl.tensor, re: tl.tensor, im: tl.tensor, out: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    real = tl.zeros(re[0].shape, tl.float32)
    imag = tl.zeros(re[0].shape, tl.float32)
    for channel in tl.static_range(4):
        offset = 2 * (4 * out + channel)
        gr = tl.load(gate + offset)
        gi = tl.load(gate + offset + 1)
        real += re[channel] * gr - im[channel] * gi
        imag += re[channel] * gi + im[channel] * gr
    return real, imag


@jit
def _merge(
    a: tl.tensor, b: tl.tensor, c: tl.tensor, d: tl.tensor, size: tl.constexpr
) -> tl.tensor:
    values = tl.join(tl.join(a, c), tl.join(b, d))
    return values.permute((0, 2, 3, 1)).reshape((size, size))


@jit
def _gate_qr_kernel(
    left: tl.tensor,
    gate: tl.tensor,
    right: tl.tensor,
    q: tl.tensor,
    r: tl.tensor,
    invalid: tl.tensor,
    size: tl.constexpr,
    bond: tl.constexpr,
    batched: tl.constexpr,
) -> None:
    batch = tl.program_id(0)
    i = tl.arange(0, size)
    real = tl.zeros((size, size), tl.float32)
    imag = tl.zeros((size, size), tl.float32)
    for k in range(bond):
        a = 2 * ((batch * size + i) * bond + k)
        b = 2 * ((batch * bond + k) * size + i)
        lr = tl.load(left + a)[:, None]
        li = tl.load(left + a + 1)[:, None]
        rr = tl.load(right + b)[None, :]
        ri = tl.load(right + b + 1)[None, :]
        real += lr * rr - li * ri
        imag += lr * ri + li * rr
    re = _physical_channels(real, size // 2)
    im = _physical_channels(imag, size // 2)
    if batched:
        gate = gate + 32 * batch
    ar, ai = _gate_row(gate, re, im, 0)
    br, bi = _gate_row(gate, re, im, 1)
    cr, ci = _gate_row(gate, re, im, 2)
    dr, di = _gate_row(gate, re, im, 3)
    _factor_and_store(
        _merge(ar, br, cr, dr, size),
        _merge(ai, bi, ci, di, size),
        q,
        r,
        invalid,
        size,
        size,
        size,
        size,
    )


def fused_gate_qr(
    left: torch.Tensor, gate: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return two reshaped sites or request a native retry on a nonfinite result."""
    batch, outer, physical, bond = left.shape
    if (
        physical != 2
        or outer not in (1, 2, 4, 8, 16)
        or not 1 <= bond <= 32
        or not 0 < batch <= 65535
        or right.shape != (batch, bond, 2, outer)
        or gate.shape not in ((4, 4), (batch, 4, 4))
        or not left.is_cuda
        or any(
            x.device != left.device or x.dtype != torch.complex64 or x.requires_grad
            for x in (left, gate, right)
        )
    ):
        raise ValueError("Unsupported exact MPS gate QR inputs")
    if _native_qr_only():
        return None
    size = outer * 2
    q = left.new_empty((batch, outer, 2, size))
    r = left.new_empty((batch, size, 2, outer))
    invalid = torch.empty(batch, device=left.device, dtype=torch.int32)
    with torch.accelerator.device_index(left.device.index):
        parts = tuple(
            torch.view_as_real(t.resolve_conj().resolve_neg().contiguous())
            for t in (left, gate, right)
        )
        _gate_qr_kernel[(batch,)](
            *parts,
            torch.view_as_real(q),
            torch.view_as_real(r),
            invalid,
            size,
            bond,
            gate.ndim == 3,
            num_warps=1 if size <= 16 else 4,
        )
    if _record_qr_invalid(invalid):
        return None
    return q, r


__all__ = ["fused_gate_qr"]
