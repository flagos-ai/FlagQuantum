"""Native-precision branch factors for rotations and parity-controlled X gates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit

    Runs = tuple[tuple[tuple[int, int, int, str, int], int], ...]
    Stages = tuple[tuple[int, int, int, int, int], ...]
else:
    from triton import jit


@jit
def _odd(i: tl.tensor, controls: tl.tensor) -> tl.tensor:
    x = i & controls
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    return ((x ^ (x >> 1)) & 1) != 0


@jit(do_not_specialize=["bit", "control", "ordinal"])
def _complex_step(
    x_ptr: tl.tensor,
    mat_ptr: tl.tensor,
    bit: tl.tensor,
    control: tl.tensor,
    ordinal: tl.tensor,
    span: tl.tensor,
    mode: tl.constexpr,
) -> None:
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    if mode == "split":
        odd = _odd(i, control)
        for j in tl.static_range(2):
            v = tl.load(x_ptr + i * 2 + j)
            tl.store(x_ptr + (span + i) * 2 + j, tl.where(odd, v, 0.0))
            tl.store(x_ptr + i * 2 + j, tl.where(odd, 0.0, v))
    elif mode == "flip":
        for j in tl.static_range(2):
            v = tl.load(x_ptr + (i ^ bit) * 2 + j)
            tl.store(x_ptr + (span + i) * 2 + j, v)
    else:
        lo = i + (i & -bit)
        hi = lo | bit
        a = tl.load(x_ptr + 2 * lo)
        b = tl.load(x_ptr + 2 * lo + 1)
        c = tl.load(x_ptr + 2 * hi)
        d = tl.load(x_ptr + 2 * hi + 1)
        if mode == "parity":
            odd = _odd(lo, control)
            tl.store(x_ptr + 2 * lo, tl.where(odd, c, a))
            tl.store(x_ptr + 2 * lo + 1, tl.where(odd, d, b))
            tl.store(x_ptr + 2 * hi, tl.where(odd, a, c))
            tl.store(x_ptr + 2 * hi + 1, tl.where(odd, b, d))
        else:
            for j in tl.static_range(2):
                row = mat_ptr + ordinal * 8 + j * 4
                p = tl.load(row)
                q = tl.load(row + 1)
                r = tl.load(row + 2)
                s = tl.load(row + 3)
                off = 2 * (lo + j * bit)
                tl.store(x_ptr + off, p * a - q * b + r * c - s * d)
                tl.store(x_ptr + off + 1, p * b + q * a + r * d + s * c)


@jit
def _rotation_run(
    x_ptr: tl.tensor, mat_ptr: tl.tensor, start: tl.constexpr, width: tl.constexpr
) -> None:
    # a block owns all rotation partners. For high target bits, map
    # contiguous low-bit groups to each value of the rotation subspace.
    lane = tl.arange(0, 256)
    pid = tl.program_id(0)
    if start + width <= 8:
        idx = pid * 256 + lane
    else:
        kept = pid * (256 >> width) + (lane & ((256 >> width) - 1))
        idx = (
            (kept & ((1 << start) - 1))
            | ((kept >> start) << (start + width))
            | ((lane >> (8 - width)) << start)
        )
    shift: tl.constexpr = start if start + width <= 8 else 8 - width
    real = tl.load(x_ptr + idx * 2)
    imag = tl.load(x_ptr + idx * 2 + 1)
    for step in tl.static_range(width):
        mask = 1 << (shift + width - 1 - step)
        mate = lane ^ mask
        upper = (lane & mask) != 0
        other_r = tl.gather(real, mate, axis=0)
        other_i = tl.gather(imag, mate, axis=0)
        a = tl.where(upper, other_r, real)
        b = tl.where(upper, other_i, imag)
        c = tl.where(upper, real, other_r)
        d = tl.where(upper, imag, other_i)
        row = mat_ptr + 8 * step + tl.where(upper, 4, 0)
        p = tl.load(row)
        q = tl.load(row + 1)
        r = tl.load(row + 2)
        s = tl.load(row + 3)
        real = p * a - q * b + r * c - s * d
        imag = p * b + q * a + r * d + s * c
    tl.store(x_ptr + idx * 2, real)
    tl.store(x_ptr + idx * 2 + 1, imag)


def factors(
    runs: Runs, matrices: torch.Tensor, paths: int, m: int, n: int
) -> torch.Tensor:
    storage = matrices.new_zeros((paths * (m + n), 2))
    parts = (storage[: paths * m], storage[paths * m :])
    for x in parts:
        x[:1, 0].fill_(1.0)
    live = 1
    for (side, bit, control, mode, ordinal), width in runs:
        span = live * (n if side else m)
        if width > 1:
            assert mode == "rotation" and width <= 5
            _rotation_run[(span // 256,)](
                parts[side], matrices[ordinal:], bit.bit_length() - width, width
            )
            continue
        block = 256 if mode in ("split", "flip") else 512
        _complex_step[(span // block,)](
            parts[side], matrices, bit, control, ordinal, span, mode
        )
        if mode == "flip":
            live *= 2
    assert paths == live
    return storage


@jit
def _outer(
    x_ptr: tl.tensor,
    y_ptr: tl.tensor,
    out_ptr: tl.tensor,
    rank: tl.tensor,
    m: tl.constexpr,
    n: tl.constexpr,
    world: tl.constexpr,
    paths: tl.constexpr,
    indirect: tl.constexpr,
    packed: tl.constexpr,
    fp64: tl.constexpr = False,
) -> None:
    if indirect:
        if packed:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.int64))
        elif fp64:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.float64))
        else:
            out_ptr = tl.load(out_ptr).to(tl.pointer_type(tl.float32))
    i = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.program_id(1) * 64 + tl.arange(0, 64)
    if fp64:
        real = tl.full((16, 64), 0.0, tl.float64)
        imag = tl.full((16, 64), 0.0, tl.float64)
    else:
        real = tl.full((16, 64), 0.0, tl.float32)
        imag = tl.full((16, 64), 0.0, tl.float32)
    for k in tl.static_range(paths):
        u = 2 * (k * m + i)
        v = 2 * (k * n + j * world + rank)
        a = tl.load(x_ptr + u)[:, None]
        b = tl.load(x_ptr + u + 1)[:, None]
        c = tl.load(y_ptr + v)[None, :]
        d = tl.load(y_ptr + v + 1)[None, :]
        real += a * c - b * d
        imag += a * d + b * c
    out = i[:, None] * (n // world) + j[None, :]
    if packed:
        # cuda complex64 stores real first, in the low word. Preserve both
        # ieee bit patterns including sign bits without numerical conversion.
        lo = real.to(tl.uint32, bitcast=True).to(tl.uint64)
        hi = imag.to(tl.uint32, bitcast=True).to(tl.uint64)
        tl.store(out_ptr + out, (lo | (hi << 32)).to(tl.int64, bitcast=True))
    else:
        tl.store(out_ptr + out * 2, real)
        tl.store(out_ptr + out * 2 + 1, imag)


def write(
    storage: torch.Tensor,
    state: torch.Tensor | None,
    rank: int,
    m: int,
    n: int,
    world: int,
    paths: int,
    slot: torch.Tensor | None,
    packed: bool = False,
    compact: bool = False,
) -> None:
    fp64 = storage.dtype == torch.float64
    if storage.dtype not in (torch.float32, torch.float64):
        raise TypeError("complex product factors must use float32 or float64")
    if fp64 and packed:
        raise NotImplementedError("complex128 factors cannot use packed stores")
    out = slot
    if slot is None:
        assert state is not None
        out = state.view(torch.int64) if packed else torch.view_as_real(state)
    y = storage[m * paths :]
    if compact:
        y = y.view(paths, n, 2)[:, rank::world, :].contiguous()
        n, world, rank = n // world, 1, 0
    _outer[(m // 16, n // (64 * world))](
        storage,
        y,
        out,
        rank,
        m,
        n,
        world,
        paths,
        slot is not None,
        packed,
        fp64=fp64,
    )
