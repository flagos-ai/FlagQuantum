"""Disjoint pair exchanges over packed complex64 amplitudes."""

import triton
import triton.language as tl


@triton.jit
def _exchange(state, a, b, active):
    x = tl.load(state + a, mask=active, other=0)
    y = tl.load(state + b, mask=active, other=0)
    tl.store(state + a, y, mask=active)
    tl.store(state + b, x, mask=active)


@triton.jit(do_not_specialize=["parity", "flip"])
def _parity(state, parity, flip):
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


@triton.jit(do_not_specialize=["length"])
def _involution(state, controls, targets, length):
    a = tl.program_id(0) * 256 + tl.arange(0, 256)
    b = a
    for i in range(length):
        c = tl.load(controls + i)
        t = tl.load(targets + i)
        b = b ^ (((b >> c) & 1) << t)
    _exchange(state, a, b, a < b)
