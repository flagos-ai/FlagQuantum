"""Apply incoming-qubit rotations and optional CX fan during sector assembly."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from ..program import _mix_pair
from ..tiles.inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _joint(
    state: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    matrices: tl.tensor,
    size: tl.tensor,
    flip: tl.tensor,
    width: tl.constexpr,
) -> None:
    state = state.to(tl.pointer_type(tl.uint64))
    first = first.to(tl.pointer_type(tl.uint64))
    second = second.to(tl.pointer_type(tl.uint64))
    lane = tl.program_id(0) * 128 + tl.arange(0, 128)
    values = ()  # type: tuple[tuple[tl.tensor, tl.tensor], ...]
    for i in tl.static_range(1 << (width - 1)):
        values += (_unpack_complex(tl.load(first + i * size + lane)),)
    for i in tl.static_range(1 << (width - 1)):
        values += (_unpack_complex(tl.load(second + i * size + lane)),)

    # Pair adjacent sectors and move the processed low bit to the top.
    # width cyclic shifts restore the original physical sector numbering.
    for stage in tl.static_range(width):
        lows = ()  # type: tuple[tuple[tl.tensor, tl.tensor], ...]
        highs = ()  # type: tuple[tuple[tl.tensor, tl.tensor], ...]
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


@jit(do_not_specialize=["size", "flip"])
def _joint2(
    state: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    size: tl.tensor,
    flip: tl.tensor,
) -> None:
    _joint(state, first, second, (m0, m1), size, flip, 2)


@jit(do_not_specialize=["size", "flip"])
def _joint3(
    state: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    size: tl.tensor,
    flip: tl.tensor,
) -> None:
    _joint(state, first, second, (m0, m1, m2), size, flip, 3)
