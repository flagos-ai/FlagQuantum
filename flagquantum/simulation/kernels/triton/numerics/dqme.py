"""Owned-row complex reduction for a single DQME interaction."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

if TYPE_CHECKING:
    from .._jit import jit
else:
    jit = triton.jit


@jit
def _project(
    data: tl.tensor,
    matrix: tl.tensor,
    out: tl.tensor,
    rows: tl.tensor,
    width: tl.constexpr,
    batch: tl.constexpr,
) -> None:
    row = tl.program_id(0) * batch + tl.arange(0, batch)
    col = tl.arange(0, width)
    valid = row < rows
    # Unroll the four density entries and broadcast each over all outputs.
    real = tl.full((batch, width), 0.0, data.dtype.element_ty)
    imag = tl.full((batch, width), 0.0, data.dtype.element_ty)
    for i in tl.static_range(4):
        pos = 2 * (row * 4 + i)
        x = tl.load(data + pos, valid, 0.0)[:, None]
        y = tl.load(data + pos + 1, valid, 0.0)[:, None]
        k = 2 * (i * width + col)
        a = tl.load(matrix + k)[None, :]
        b = tl.load(matrix + k + 1)[None, :]
        real += x * a - y * b
        imag += x * b + y * a
    dest = 2 * (row[:, None] * width + col[None, :])
    tl.store(out + dest, real, valid[:, None])
    tl.store(out + dest + 1, imag, valid[:, None])


def project(data: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply a small complex map to independent two-level density blocks."""
    rows, inner = data.shape
    width = matrix.size(1)
    if (
        inner != 4
        or matrix.size(0) != inner
        or matrix.device != data.device
        or matrix.dtype != data.dtype
        or data.dtype not in (torch.complex64, torch.complex128)
        or width not in (4, 8)
        or rows < 1024
        or rows * width >= 2**30
        or not data.is_cuda
        or not data.is_contiguous()
        or not matrix.is_contiguous()
        or data.is_conj()
        or matrix.is_conj()
        or data.is_neg()
        or matrix.is_neg()
        or (torch.is_grad_enabled() and (data.requires_grad or matrix.requires_grad))
    ):
        return data @ matrix
    result = data.new_empty(rows, width)
    batch = 64
    _project[(triton.cdiv(rows, batch),)](
        torch.view_as_real(data),
        torch.view_as_real(matrix),
        torch.view_as_real(result),
        rows,
        width,
        batch,
        num_warps=4,
    )
    return result


@jit
def _accumulate(
    out: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    offsets: tl.tensor,
    sources: tl.tensor,
    weights: tl.tensor,
    width: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = 2 * tl.arange(0, tile)
    mask = columns < 2 * width
    dest = 2 * row * width + columns
    re = tl.load(out + dest, mask, 0.0)
    im = tl.load(out + dest + 1, mask, 0.0)
    start = tl.load(offsets + row)
    stop = tl.load(offsets + row + 1)
    for i in range(start, stop):
        src = tl.load(sources + i)
        k = 2 * src * width + columns
        a = tl.load(weights + 4 * i)
        b = tl.load(weights + 4 * i + 1)
        c = tl.load(weights + 4 * i + 2)
        d = tl.load(weights + 4 * i + 3)
        x = tl.load(left + k, mask, 0.0)
        y = tl.load(left + k + 1, mask, 0.0)
        u = tl.load(right + k, mask, 0.0)
        v = tl.load(right + k + 1, mask, 0.0)
        re += a * x - b * y + c * u - d * v
        im += a * y + b * x + c * v + d * u
    tl.store(out + dest, re, mask)
    tl.store(out + dest + 1, im, mask)


@jit
def _accumulate_rows(
    out: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    offsets: tl.tensor,
    sources: tl.tensor,
    weights: tl.tensor,
    rows: tl.tensor,
    width: tl.constexpr,
    tile: tl.constexpr,
    batch: tl.constexpr,
) -> None:
    # Neighboring CSR rows share a warp, but keep their original edge order.
    row = tl.program_id(0) * batch + tl.arange(0, batch)
    valid = row < rows
    columns = 2 * tl.arange(0, tile)[None, :]
    mask = valid[:, None] & (columns < 2 * width)
    dest = 2 * row[:, None] * width + columns
    re = tl.load(out + dest, mask, 0.0)
    im = tl.load(out + dest + 1, mask, 0.0)
    start = tl.load(offsets + row, valid, 0)
    stop = tl.load(offsets + row + 1, valid, 0)
    for step in range(tl.max(stop - start, axis=0)):
        i = start + step
        active = i < stop
        src = tl.load(sources + i, active, 0)
        k = 2 * src[:, None] * width + columns
        a = tl.load(weights + 4 * i, active, 0.0)[:, None]
        b = tl.load(weights + 4 * i + 1, active, 0.0)[:, None]
        c = tl.load(weights + 4 * i + 2, active, 0.0)[:, None]
        d = tl.load(weights + 4 * i + 3, active, 0.0)[:, None]
        read = active[:, None] & mask
        x = tl.load(left + k, read, 0.0)
        y = tl.load(left + k + 1, read, 0.0)
        u = tl.load(right + k, read, 0.0)
        v = tl.load(right + k + 1, read, 0.0)
        re += a * x - b * y + c * u - d * v
        im += a * y + b * x + c * v + d * u
    tl.store(out + dest, re, mask)
    tl.store(out + dest + 1, im, mask)


@jit
def _adjoint(
    grad: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    rows: tl.tensor,
    sources: tl.tensor,
    weights: tl.tensor,
    dl: tl.tensor,
    dr: tl.tensor,
    dw: tl.tensor,
    edges: tl.constexpr,
    width: tl.constexpr,
    tile: tl.constexpr,
    batch: tl.constexpr,
) -> None:
    # Narrow density blocks share a warp. Keep each edge's contraction
    # separate while combining the independent source updates in one tile.
    i = tl.program_id(0) * batch + tl.arange(0, batch)
    valid = i < edges
    lane = tl.arange(0, tile)
    mask = valid[:, None] & (lane[None, :] < width)
    dst = 2 * (tl.load(rows + i, valid, 0)[:, None] * width + lane[None, :])
    src = 2 * (tl.load(sources + i, valid, 0)[:, None] * width + lane[None, :])
    gr = tl.load(grad + dst, mask, 0.0)
    gi = tl.load(grad + dst + 1, mask, 0.0)
    # For y = w*x, PyTorch uses conjugate(w)*g and conjugate(x)*g.
    for side in tl.static_range(2):
        data = left if side == 0 else right
        result = dl if side == 0 else dr
        j = 4 * i + 2 * side
        if result is not None:
            a = tl.load(weights + j, valid, 0.0)[:, None]
            b = tl.load(weights + j + 1, valid, 0.0)[:, None]
            # The buffers are private to this launch. No consumer reads a
            # partial sum, so the atomic updates need no inter-thread fence.
            tl.atomic_add(result + src, a * gr + b * gi, mask=mask, sem="relaxed")
            tl.atomic_add(result + src + 1, a * gi - b * gr, mask=mask, sem="relaxed")
        if dw is not None:
            x = tl.load(data + src, mask, 0.0)
            y = tl.load(data + src + 1, mask, 0.0)
            tl.store(dw + j, tl.sum(x * gr + y * gi, axis=1), valid)
            tl.store(dw + j + 1, tl.sum(x * gi - y * gr, axis=1), valid)


def _launch(
    out: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    offsets: torch.Tensor,
    sources: torch.Tensor,
    weights: torch.Tensor,
    *,
    eager_shard: bool = False,
) -> torch.Tensor:
    width = out.numel() // len(out)
    tile = triton.next_power_of_2(width)
    # Keep enough independent programs when a rank owns few rows.
    rows = len(out)
    if rows >= 16384:
        limit = 8
    elif eager_shard:
        # Small eager shards saw higher step times with grouped rows.
        # CUDA graph replay still benefits from the reduced kernel time.
        limit = 1
    elif rows >= 8192:
        limit = 4
    elif rows >= 2048:
        limit = 2
    else:
        limit = 1
    batch = min(limit, 32 // tile)
    args = (
        torch.view_as_real(out),
        torch.view_as_real(left),
        torch.view_as_real(right),
        offsets,
        sources,
        torch.view_as_real(weights),
    )
    if batch >= 2:
        _accumulate_rows[(triton.cdiv(rows, batch),)](
            *args, rows, width, tile, batch, num_warps=1
        )
    else:
        _accumulate[(rows,)](*args, width, tile, num_warps=1 if width <= 64 else 4)
    return out


class _Coupling(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        out: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
        offsets: torch.Tensor,
        sources: torch.Tensor,
        weights: torch.Tensor,
        rows: torch.Tensor,
    ) -> torch.Tensor:
        # Only the weight gradient needs the stage products themselves.
        ctx.product_shape = left.shape
        need_weights = ctx.needs_input_grad[5]
        ctx.save_for_backward(
            left if need_weights else None,
            right if need_weights else None,
            sources,
            weights,
            rows,
        )
        return _launch(out.clone(), left, right, offsets, sources, weights)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        left, right, sources, weights, rows = ctx.saved_tensors
        needs = ctx.needs_input_grad
        dl = grad.new_zeros(ctx.product_shape) if needs[1] else None
        dr = grad.new_zeros(ctx.product_shape) if needs[2] else None
        dw = torch.empty_like(weights) if needs[5] else None
        if dl is None and dr is None and dw is None:
            return grad, None, None, None, None, None, None
        width = grad.numel() // len(grad)
        tile = triton.next_power_of_2(width)
        batch = max(1, 32 // tile)
        _adjoint[(triton.cdiv(len(sources), batch),)](
            torch.view_as_real(grad.resolve_conj().resolve_neg().contiguous()),
            torch.view_as_real(left) if left is not None else None,
            torch.view_as_real(right) if right is not None else None,
            rows,
            sources,
            torch.view_as_real(weights),
            torch.view_as_real(dl) if dl is not None else None,
            torch.view_as_real(dr) if dr is not None else None,
            torch.view_as_real(dw) if dw is not None else None,
            len(sources),
            width,
            tile,
            batch,
            num_warps=1 if width <= 64 else 4,
        )
        return grad, dl, dr, None, None, dw, None


def accumulate(
    out: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    offsets: torch.Tensor,
    sources: torch.Tensor,
    weights: torch.Tensor,
    rows: torch.Tensor,
    *,
    eager_shard: bool = False,
) -> torch.Tensor:
    """Apply one interaction across the flattened batch and physical axes."""
    left, right = left.contiguous(), right.contiguous()
    if torch.is_grad_enabled() and any(
        t.requires_grad for t in (out, left, right, weights)
    ):
        apply: Callable[..., torch.Tensor] = _Coupling.apply
        return apply(out, left, right, offsets, sources, weights, rows)
    return _launch(out, left, right, offsets, sources, weights, eager_shard=eager_shard)


@jit
def _sector_products(
    x: tl.tensor,
    op: tl.tensor,
    bits: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    size: tl.tensor,
    k: tl.constexpr,
    odd: tl.constexpr,
    indices: tl.tensor,
    tile: tl.constexpr,
) -> None:
    idx = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = idx < size
    block = idx // (2 * k * k)
    if indices is not None:
        block = tl.load(indices + block, valid, 0).to(tl.int32)
    row_sector = (idx // (k * k)) % 2
    col_sector = row_sector ^ tl.load(bits + block, valid, 0).to(tl.int32)
    i, j = (idx // k) % k, idx % k
    lr = tl.full((tile,), 0.0, x.dtype.element_ty)
    li = tl.full((tile,), 0.0, x.dtype.element_ty)
    rr = tl.full((tile,), 0.0, x.dtype.element_ty)
    ri = tl.full((tile,), 0.0, x.dtype.element_ty)
    for t in tl.static_range(k):
        a = 2 * ((row_sector * k + i) * k + t)
        b = 2 * (((2 * block + (row_sector ^ odd)) * k + t) * k + j)
        c = 2 * (((2 * block + row_sector) * k + i) * k + t)
        d = 2 * ((col_sector * k + t) * k + j)
        ar = tl.load(op + a)
        ai = tl.load(op + a + 1)
        br = tl.load(x + b, valid, 0.0)
        bi = tl.load(x + b + 1, valid, 0.0)
        cr = tl.load(x + c, valid, 0.0)
        ci = tl.load(x + c + 1, valid, 0.0)
        dr = tl.load(op + d)
        di = tl.load(op + d + 1)
        lr += ar * br - ai * bi
        li += ar * bi + ai * br
        rr += cr * dr - ci * di
        ri += cr * di + ci * dr
    tl.store(left + 2 * idx, lr, valid)
    tl.store(left + 2 * idx + 1, li, valid)
    tl.store(right + 2 * idx, rr, valid)
    tl.store(right + 2 * idx + 1, ri, valid)


def sector_products(
    state: torch.Tensor, bits: torch.Tensor, op: torch.Tensor, k: int, odd: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply both operator products directly to packed parity sectors."""
    state = state.contiguous()
    left, right = torch.empty_like(state), torch.empty_like(state)
    write_sector_products(state, bits, op, k, odd, left, right)
    return left, right


def write_sector_products(
    state: torch.Tensor,
    bits: torch.Tensor,
    op: torch.Tensor,
    k: int,
    odd: bool,
    left: torch.Tensor,
    right: torch.Tensor,
    indices: torch.Tensor | None = None,
) -> None:
    """Write a contiguous product slice, optionally gathering only used rows."""
    if not left.numel():
        return
    data = state.contiguous()
    tile = 256
    _sector_products[(triton.cdiv(left.numel(), tile),)](
        torch.view_as_real(data),
        torch.view_as_real(op),
        bits,
        torch.view_as_real(left),
        torch.view_as_real(right),
        left.numel(),
        k,
        int(odd),
        indices,
        tile,
    )


@jit
def _rk_update(
    state: tl.tensor,
    slope: tl.tensor,
    dt: tl.tensor,
    partial: tl.tensor,
    result: tl.tensor,
    size: tl.tensor,
    stage: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = i < size
    x = tl.load(state + i, valid, 0.0)
    k = tl.load(slope + i, valid, 0.0)
    h = tl.load(dt)
    if stage == 4:
        total = tl.load(partial + i, valid, 0.0) + k
        value = x + h * total / 6.0
    else:
        if stage != 1:
            total = tl.load(partial + i, valid, 0.0) + 2.0 * k
            tl.store(partial + i, total, valid)
        if stage == 3:
            value = x + h * k
        else:
            value = x + h * k * 0.5
    tl.store(result + i, value, valid)


def rk_update(
    state: torch.Tensor,
    slope: torch.Tensor,
    dt: torch.Tensor,
    partial: torch.Tensor,
    stage: int,
) -> torch.Tensor:
    """Advance packed real and imaginary lanes and update the private RK sum."""
    result = torch.empty_like(state)
    size = 2 * state.numel()
    tile = 512
    _rk_update[(triton.cdiv(size, tile),)](
        torch.view_as_real(state),
        torch.view_as_real(slope),
        dt,
        torch.view_as_real(partial),
        torch.view_as_real(result),
        size,
        stage,
        tile,
    )
    return result
