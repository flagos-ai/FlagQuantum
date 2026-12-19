"""Two-rank receive fused with a one-qubit gate and a controlled bit flip."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from ..program import _mix_pair
from ..tiles.inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["half", "rank", "target"])
def _receive_cx(
    state: tl.tensor,
    incoming: tl.tensor,
    matrix: tl.tensor,
    half: tl.tensor,
    rank: tl.tensor,
    target: tl.tensor,
) -> None:
    # The exchanged bit is the high local bit. One lane owns both values
    # of the CX target, including both retained amplitudes before any store.
    state = state.to(tl.pointer_type(tl.uint64))
    incoming = incoming.to(tl.pointer_type(tl.uint64))
    lane = tl.program_id(0) * 256 + tl.arange(0, 256)
    mask = (1 << target) - 1
    low = (lane & mask) | ((lane & ~mask) << 1)
    high = low | (1 << target)
    out = ()  # type: tuple[tl.tensor, ...]
    for i in tl.static_range(2):
        pos = low | (i << target)
        keep = tl.load(state + rank * half + pos)
        recv = tl.load(incoming + pos)
        ar, ai = _unpack_complex(tl.where(rank == 0, keep, recv))
        br, bi = _unpack_complex(tl.where(rank == 0, recv, keep))
        r0, i0, r1, i1 = _mix_pair(ar, ai, br, bi, matrix)
        out += (_pack_complex(r0, i0), _pack_complex(r1, i1))
    tl.store(state + low, out[0])
    tl.store(state + high, out[2])
    tl.store(state + half + high, out[1])
    tl.store(state + half + low, out[3])
