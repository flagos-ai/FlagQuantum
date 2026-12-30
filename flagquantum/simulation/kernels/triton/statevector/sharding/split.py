"""Pair incoming sectors with the retained sector and apply CRY, CZ and RX."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit(
    do_not_specialize=[
        "inverse",
        "high",
        "middle",
        "low",
        "target",
        "ctrl",
        "c_bits",
        "s_bits",
        "rc_bits",
        "rs_bits",
        "log",
    ]
)
def _split_receive(
    x: tl.tensor,
    y: tl.tensor,
    inverse: tl.tensor,
    high: tl.tensor,
    middle: tl.tensor,
    low: tl.tensor,
    target: tl.tensor,
    ctrl: tl.tensor,
    c_bits: tl.tensor,
    s_bits: tl.tensor,
    rc_bits: tl.tensor,
    rs_bits: tl.tensor,
    log: tl.tensor,
    width: tl.constexpr,
) -> None:
    c = c_bits.to(tl.float32, bitcast=True)
    s = s_bits.to(tl.float32, bitcast=True)
    rc = rc_bits.to(tl.float32, bitcast=True)
    rs = rs_bits.to(tl.float32, bitcast=True)
    block = tl.program_id(0)
    pair = (block * 256) >> log
    sub = (block * 256 + tl.arange(0, 256)) & ((1 << log) - 1)
    mask = (1 << target) - 1
    pattern = (pair & mask) | ((pair & ~mask) << 1)
    i0 = (inverse >> (pattern * 3)) & 7
    i1 = (inverse >> ((pattern | (1 << target)) * 3)) & 7
    addr = sub
    dst_bit = high
    for i in tl.static_range(width):
        pos = (high, middle, low)[width - 1 - i]
        dst_bit = tl.where(target == width - 1 - i, pos, dst_bit)
        m = (1 << pos) - 1
        addr = (
            (addr & m)
            | ((addr & ~m) << 1)
            | (((pattern >> (width - 1 - i)) & 1) << pos)
        )
    dst = addr | (1 << dst_bit)
    p = 2 * ((i0 << log) + sub)
    q = 2 * ((i1 << log) + sub)
    if i0 == (1 << width) - 1:
        a = tl.load(y + 2 * addr)
        b = tl.load(y + 2 * addr + 1)
    else:
        a = tl.load(x + p)
        b = tl.load(x + p + 1)
    if i1 == (1 << width) - 1:
        d = tl.load(y + 2 * dst)
        e = tl.load(y + 2 * dst + 1)
    else:
        d = tl.load(x + q)
        e = tl.load(x + q + 1)
    on = ((addr >> ctrl) & 1) != 0
    u = tl.where(on, c * a - s * d, a)
    v = tl.where(on, c * b - s * e, b)
    w = tl.where(on, -s * a - c * d, d)
    z = tl.where(on, -s * b - c * e, e)
    tl.store(y + 2 * addr, rc * u + rs * z)
    tl.store(y + 2 * addr + 1, rc * v - rs * w)
    tl.store(y + 2 * dst, rc * w + rs * v)
    tl.store(y + 2 * dst + 1, rc * z - rs * u)
