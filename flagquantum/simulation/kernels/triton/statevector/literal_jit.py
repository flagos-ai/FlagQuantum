"""Rotate neighboring low bits in a tile, and strided high bits in registers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _shift(a: tl.tensor, b: tl.tensor, block: tl.constexpr) -> tl.tensor:
    return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (block, 32, 2))


@jit
def _product_at(
    factors: tl.tensor, src: tl.tensor, half: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    lo = (src & ((1 << half) - 1)) * 2
    hi = ((src >> half) + (1 << half)) * 2
    a = tl.load(factors + lo)
    b = tl.load(factors + lo + 1)
    c = tl.load(factors + hi)
    d = tl.load(factors + hi + 1)
    return a * c - b * d, a * d + b * c


@jit
def _rot(
    src_ptr: tl.tensor,
    dst_ptr: tl.tensor,
    angles: tl.tensor,
    rx_mask: tl.constexpr,
    stride: tl.constexpr,
    block: tl.constexpr,
    high: tl.tensor,
    low: tl.tensor,
    half: tl.constexpr,
    seed: tl.constexpr,
) -> None:
    gid = tl.program_id(0) * block + tl.arange(0, block)
    base = (gid // stride) * (stride * 64) + gid % stride
    inds = base[:, None] + tl.arange(0, 64)[None, :] * stride
    # Each tile is aligned and smaller than one low-index table.
    if high is not None:
        upper = tl.load(high + ((tl.program_id(0) * block * 64) >> half))
        src = upper ^ tl.load(low + (inds & ((1 << half) - 1)))
    else:
        src = inds
    if seed:
        real, imag = _product_at(src_ptr, src, half)
        r = tl.reshape(real, (block, 32, 2))
        i = tl.reshape(imag, (block, 32, 2))
    else:
        r = tl.reshape(tl.load(src_ptr + 2 * src), (block, 32, 2))
        i = tl.reshape(tl.load(src_ptr + 2 * src + 1), (block, 32, 2))
    for j in tl.static_range(6):
        c = tl.load(angles + 2 * j)
        s = tl.load(angles + 2 * j + 1)
        a, b = tl.split(r)
        u, v = tl.split(i)
        if (rx_mask >> j) & 1:
            r = _shift(c * a + s * v, c * b + s * u, block)
            i = _shift(c * u - s * b, c * v - s * a, block)
        else:
            r = _shift(c * a - s * b, c * b + s * a, block)
            i = _shift(c * u - s * v, c * v + s * u, block)
    tl.store(dst_ptr + 2 * inds, tl.reshape(r, (block, 64)))
    tl.store(dst_ptr + 2 * inds + 1, tl.reshape(i, (block, 64)))


@jit
def _perm(
    src_ptr: tl.tensor,
    dst_ptr: tl.tensor,
    high: tl.tensor,
    low: tl.tensor,
    fp64: tl.constexpr,
    half: tl.constexpr,
) -> None:
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    src = tl.load(high + (idx >> half)) ^ tl.load(low + (idx & ((1 << half) - 1)))
    if fp64:
        tl.store(dst_ptr + 2 * idx, tl.load(src_ptr + 2 * src))
        tl.store(dst_ptr + 2 * idx + 1, tl.load(src_ptr + 2 * src + 1))
    else:
        tl.store(dst_ptr + idx, tl.load(src_ptr + src))


@jit
def _stripe(
    src_ptr: tl.tensor,
    dst_ptr: tl.tensor,
    angles: tl.tensor,
    rx_mask: tl.constexpr,
    stride: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    t = tl.program_id(0) * block + tl.arange(0, block)
    base = (t // stride) * (stride << width) + t % stride
    rs = ()  # type: tuple[tl.tensor, ...]
    im = ()  # type: tuple[tl.tensor, ...]
    for h in tl.static_range(1 << width):
        offsets = 2 * (base[:, None] + h * stride) + tl.arange(0, 2)[None, :]
        x, y = tl.split(tl.load(src_ptr + offsets))
        rs += (x,)
        im += (y,)
    for j in tl.static_range(width):
        c = tl.load(angles + 2 * j)
        s = tl.load(angles + 2 * j + 1)
        nr = ()  # type: tuple[tl.tensor, ...]
        ni = ()  # type: tuple[tl.tensor, ...]
        for h in tl.static_range(1 << width):
            if (rx_mask >> j) & 1:
                nr += (c * rs[h] + s * im[h ^ (1 << j)],)
                ni += (c * im[h] - s * rs[h ^ (1 << j)],)
            else:
                if (h >> j) & 1:
                    nr += (c * rs[h] + s * rs[h ^ (1 << j)],)
                    ni += (c * im[h] + s * im[h ^ (1 << j)],)
                else:
                    nr += (c * rs[h] - s * rs[h ^ (1 << j)],)
                    ni += (c * im[h] - s * im[h ^ (1 << j)],)
        rs = nr
        im = ni
    for h in tl.static_range(1 << width):
        offsets = 2 * (base[:, None] + h * stride) + tl.arange(0, 2)[None, :]
        tl.store(dst_ptr + offsets, tl.join(rs[h], im[h]))


@jit
def _products(angles: tl.tensor, output: tl.tensor, half: tl.constexpr) -> None:
    x = tl.program_id(0) * 128 + tl.arange(0, 128)
    base = tl.program_id(1) * half
    ar = tl.full((128,), 1, angles.dtype.element_ty)
    ai = tl.full((128,), 0, angles.dtype.element_ty)
    for j in tl.static_range(half):
        off = (base + j) * 3
        c = tl.load(angles + off)
        s = tl.load(angles + off + 1)
        t = tl.load(angles + off + 2)
        b = (x & (1 << j)) != 0
        r = tl.where(b, s, c)
        i = tl.where(b, t, 0.0)
        ar, ai = ar * r - ai * i, ai * r + ar * i
    dest = tl.program_id(1) * (1 << half) + x
    tl.store(output + dest * 2, ar)
    tl.store(output + dest * 2 + 1, ai)


@jit
def _seed(
    factors: tl.tensor,
    dst_ptr: tl.tensor,
    high: tl.tensor,
    low: tl.tensor,
    half: tl.constexpr,
) -> None:
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    src = tl.load(high + (idx >> half)) ^ tl.load(low + (idx & ((1 << half) - 1)))
    real, imag = _product_at(factors, src, half)
    tl.store(dst_ptr + 2 * idx, real)
    tl.store(dst_ptr + 2 * idx + 1, imag)


@jit
def _pair_products(angles: tl.tensor, output: tl.tensor, half: tl.constexpr) -> None:
    x = tl.program_id(0) * 128 + tl.arange(0, 128)
    base = tl.program_id(1) * (half // 2)
    ar = tl.full((128,), 1, angles.dtype.element_ty)
    ai = tl.full((128,), 0, angles.dtype.element_ty)
    for j in tl.static_range(half // 2):
        off = ((base + j) * 4 + ((x >> (2 * j)) & 3)) * 2
        r = tl.load(angles + off)
        i = tl.load(angles + off + 1)
        ar, ai = ar * r - ai * i, ai * r + ar * i
    dest = tl.program_id(1) * (1 << half) + x
    tl.store(output + dest * 2, ar)
    tl.store(output + dest * 2 + 1, ai)


@jit
def _real_outer(
    left: tl.tensor,
    right: tl.tensor,
    output: tl.tensor,
    rows: tl.constexpr,
    columns: tl.constexpr,
    paths: tl.constexpr,
) -> None:
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    acc = tl.full((16, 128), 0, left.dtype.element_ty)
    for path in tl.static_range(paths):
        a = tl.load(left + path * rows + row)
        b = tl.load(right + path * columns + col)
        acc = acc + a[:, None] * b[None, :]
    indices = row[:, None] * columns + col[None, :]
    tl.store(output + 2 * indices, acc)
    tl.store(output + 2 * indices + 1, 0.0)
