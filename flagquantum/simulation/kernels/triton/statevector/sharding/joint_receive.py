"""Apply incoming-qubit rotations and optional CX fan during sector assembly."""

import triton
import triton.language as tl

from ..program import _mix_pair
from ..tiles.inplace import _pack_complex, _unpack_complex


@triton.jit
def _joint(state, first, second, matrices, size, flip, width: tl.constexpr):
    state = state.to(tl.pointer_type(tl.uint64))
    first = first.to(tl.pointer_type(tl.uint64))
    second = second.to(tl.pointer_type(tl.uint64))
    lane = tl.program_id(0) * 128 + tl.arange(0, 128)
    values = ()
    for i in tl.static_range(1 << (width - 1)):
        values += (_unpack_complex(tl.load(first + i * size + lane)),)
    for i in tl.static_range(1 << (width - 1)):
        values += (_unpack_complex(tl.load(second + i * size + lane)),)

    # Pair adjacent sectors and move the processed low bit to the top.
    # width cyclic shifts restore the original physical sector numbering.
    for stage in tl.static_range(width):
        lows = ()
        highs = ()
        for j in tl.static_range(1 << (width - 1)):
            ar, ai = values[2 * j]
            br, bi = values[2 * j + 1]
            r0, i0, r1, i1 = _mix_pair(ar, ai, br, bi, matrices[width - 1 - stage])
            lows += ((r0, i0),)
            highs += ((r1, i1),)
        values = lows + highs
    for i in tl.static_range(1 << width):
        r, im = values[i]
        pos = lane ^ (flip * ((i ^ (i >> 1) ^ (i >> 2)) & 1))
        tl.store(state + i * size + pos, _pack_complex(r, im))


@triton.jit(do_not_specialize=["size", "flip"])
def _joint2(state, first, second, m0, m1, size, flip):
    _joint(state, first, second, (m0, m1), size, flip, 2)


@triton.jit(do_not_specialize=["size", "flip"])
def _joint3(state, first, second, m0, m1, m2, size, flip):
    _joint(state, first, second, (m0, m1, m2), size, flip, 3)
