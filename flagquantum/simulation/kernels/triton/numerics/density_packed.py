"""Exact local density products on the packed Hermitian lower triangle."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

from .density_local import _insert_zero, _sandwich

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["first", "second", "spectators"])
def _packed_blocks(
    data: tl.tensor,
    ops: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    spectators: tl.tensor,
    width: tl.constexpr,
    terms: tl.constexpr,
    block: tl.constexpr,
    difference: tl.constexpr,
) -> None:
    # Each block owns one spectator row and part of a spectator column range.
    # The block at (s,t) is the adjoint of (t,s). Evaluate only t <= s.
    tiles = spectators // block
    sr = tl.program_id(0) // tiles
    start = (tl.program_id(0) % tiles) * block
    if start > sr:
        return
    sc = start + tl.arange(0, block)
    if width == 2:
        row = _insert_zero(sr, first)
        col = _insert_zero(sc, first)
        offsets = (0, first)  # type: tuple[tl.tensor, ...]
    else:
        lo = tl.minimum(first, second)
        hi = tl.maximum(first, second)
        row = _insert_zero(_insert_zero(sr, lo), hi)
        col = _insert_zero(_insert_zero(sc, lo), hi)
        offsets = (0, second, first, first + second)
    re = ()  # type: tuple[tl.tensor, ...]
    im = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(width):
        for j in tl.static_range(width):
            r = row + offsets[i]
            c = col + offsets[j]
            high = tl.maximum(r, c).to(tl.int64)
            addr = high * (high + 1) + 2 * tl.minimum(r, c)
            re += (tl.load(data + addr, sc <= sr, 0.0),)
            y = tl.load(data + addr + 1, sc <= sr, 0.0)
            im += (tl.where(r < c, -y, y),)
    real, imag = _sandwich(re, im, ops, 0, width)
    for term in tl.static_range(1, terms):
        a, b = _sandwich(re, im, ops, term * 2 * width * width, width)
        sums = ()  # type: tuple[tl.tensor, ...]
        diffs = ()  # type: tuple[tl.tensor, ...]
        for k in tl.static_range(width * width):
            if difference:
                sums += ((real[k] - a[k]) * 0.5,)
                diffs += ((imag[k] - b[k]) * 0.5,)
            else:
                sums += (real[k] + a[k],)
                diffs += (imag[k] + b[k],)
        real = sums
        imag = diffs
    for i in tl.static_range(width):
        for j in tl.static_range(width):
            r = row + offsets[i]
            c = col + offsets[j]
            high = tl.maximum(r, c).to(tl.int64)
            addr = high * (high + 1) + 2 * tl.minimum(r, c)
            # In a diagonal spectator block the two local orientations
            # alias the same element. Only the lower orientation writes.
            active = (sc < sr) | ((sc == sr) & (r >= c))
            x = real[i * width + j]
            y = imag[i * width + j]
            tl.store(data + addr, x, active)
            tl.store(
                data + addr + 1, tl.where(r == c, 0.0, tl.where(r < c, -y, y)), active
            )


@jit
def _packed_diagonal(
    data: tl.tensor, diag: tl.tensor, tiles: tl.constexpr, block: tl.constexpr
) -> None:
    row = tl.program_id(0) // tiles
    start = (tl.program_id(0) % tiles) * block
    if start > row:
        return
    col = start + tl.arange(0, block)
    active = col <= row
    # Interleaved real indices exceed 32 bits already at 16 qubits.
    addr = row.to(tl.int64) * (row + 1) + 2 * col
    a = tl.load(diag + 2 * row)
    b = tl.load(diag + 2 * row + 1)
    c = tl.load(diag + 2 * col)
    d = tl.load(diag + 2 * col + 1)
    re = a * c + b * d
    im = b * c - a * d
    x = tl.load(data + addr, active, 0.0)
    y = tl.load(data + addr + 1, active, 0.0)
    tl.store(data + addr, re * x - im * y, active)
    tl.store(data + addr + 1, tl.where(row == col, 0.0, im * x + re * y), active)


def packed_density_local_fp64(
    data: torch.Tensor,
    ops: torch.Tensor,
    targets: tuple[int, ...],
    n: int,
    *,
    diagonal: bool = False,
) -> None:
    """Run the FP64 packed forward map on private inference storage."""
    _launch_packed(data, ops, targets, n, torch.complex128, False, diagonal)


def packed_density_local(
    data: torch.Tensor,
    ops: torch.Tensor,
    targets: tuple[int, ...],
    n: int,
    *,
    difference: bool = False,
) -> None:
    """Run the FP32 packed map or the shifted derivative map."""
    _launch_packed(data, ops, targets, n, torch.complex64, difference)


def _launch_packed(
    data: torch.Tensor,
    ops: torch.Tensor,
    targets: tuple[int, ...],
    n: int,
    dtype: torch.dtype,
    difference: bool,
    diagonal: bool = False,
) -> None:
    """Mutate one private triangle, with at most four local Kraus terms."""
    dim = 1 << n
    width = 1 << len(targets)
    if (
        (difference and ops.shape != (2, 2, 2))
        or not 1 <= n <= 17
        or width not in (2, 4)
        or len(set(targets)) != len(targets)
        or min(targets) < 0
        or max(targets) >= n
        or data.shape != (dim * (dim + 1) // 2,)
        or (diagonal and ops.shape != (dim,))
        or (
            not diagonal
            and (
                ops.ndim != 3
                or ops.shape[1:] != (width, width)
                or not 1 <= ops.shape[0] <= (4 if width == 2 else 2)
            )
        )
        or not data.is_cuda
        or data.device != ops.device
        or any(
            m.dtype != dtype
            or not m.is_contiguous()
            or m.is_conj()
            or m.is_neg()
            or m.requires_grad
            for m in (data, ops)
        )
    ):
        raise ValueError("invalid packed density operands")
    if diagonal:
        block = min(dim, 256)
        tiles = dim // block
        with torch.get_device_module(data.device).device(data.device):
            _packed_diagonal[(dim * tiles,)](
                torch.view_as_real(data), torch.view_as_real(ops), tiles, block
            )
        torch.autograd.graph.increment_version(data)
        return
    spectators = dim // width
    block = min(spectators, 128)
    with torch.get_device_module(data.device).device(data.device):
        _packed_blocks[(spectators * spectators // block,)](
            torch.view_as_real(data),
            torch.view_as_real(ops),
            dim >> (targets[0] + 1),
            dim >> (targets[-1] + 1),
            spectators,
            width,
            ops.shape[0],
            block,
            difference,
        )
    torch.autograd.graph.increment_version(data)


__all__ = ["packed_density_local", "packed_density_local_fp64"]
