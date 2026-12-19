"""Disjoint pair exchanges over packed complex64 amplitudes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _exchange(state: tl.tensor, a: tl.tensor, b: tl.tensor, active: tl.tensor) -> None:
    x = tl.load(state + a, mask=active, other=0)
    y = tl.load(state + b, mask=active, other=0)
    tl.store(state + a, y, mask=active)
    tl.store(state + b, x, mask=active)


@jit(do_not_specialize=["parity", "flip"])
def _parity(state: tl.tensor, parity: tl.tensor, flip: tl.tensor) -> None:
    # Insert zero at the highest changed bit. Exactly one lane owns
    # each pair, even when the parity depends on some changed bits.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    top = flip
    top |= top >> 1
    top |= top >> 2
    top |= top >> 4
    top |= top >> 8
    top |= top >> 16
    low = top >> 1
    a = (i & low) | ((i & ~low) << 1)
    z = a & parity
    z ^= z >> 16
    z ^= z >> 8
    z ^= z >> 4
    active = ((0x6996 >> (z & 15)) & 1) != 0
    _exchange(state, a, a ^ flip, active)


@jit(do_not_specialize=["length"])
def _involution(
    state: tl.tensor, controls: tl.tensor, targets: tl.tensor, length: tl.tensor
) -> None:
    a = tl.program_id(0) * 256 + tl.arange(0, 256)
    b = a
    for i in range(length):
        c = tl.load(controls + i)
        t = tl.load(targets + i)
        b = b ^ (((b >> c) & 1) << t)
    _exchange(state, a, b, a < b)
