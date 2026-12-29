"""Share signed phase sums across eight X-basis amplitudes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from .x_basis import _odd

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["terms", "split", "rank"])
def _x_shared(
    state: tl.tensor,
    left: tl.tensor,
    middle: tl.tensor,
    right: tl.tensor,
    masks: tl.tensor,
    angles: tl.tensor,
    terms: tl.tensor,
    split: tl.tensor,
    rank: tl.tensor,
) -> None:
    # Preserve the top bit, which often occurs in every phase group.
    # Each half of the grid covers eight stripes of N/16 amplitudes.
    stride = tl.num_programs(0) * 64
    base = (
        tl.program_id(0) * 128
        + tl.arange(0, 128)
        + (tl.program_id(0) // (tl.num_programs(0) // 2)) * (7 * stride)
    )
    index = tl.reshape(base[None, :] + tl.arange(0, 8)[:, None] * stride, (1024,))
    if rank != 0:
        # No rank qubit has been touched. Only rank zero has support.
        tl.store(state + 2 * index, 0.0)
        tl.store(state + 2 * index + 1, 0.0)
        return
    source = tl.full((1024,), 0, tl.int32)
    for bit in tl.static_range(30):
        source |= _odd(index, tl.load(masks + bit)) << bit
    mask = (1 << split) - 1
    mag = tl.load(left + (source >> (2 * split)))
    mag *= tl.load(middle + ((source >> split) & mask))
    mag *= tl.load(right + (source & mask))
    phase = tl.full((1024,), 0.0, tl.float32)
    for start in tl.range(0, terms, 8):
        union = 0
        for j in tl.static_range(8):
            union |= tl.load(masks + 30 + start + j)
        # Keep the same eight-term FP32 reduction order in both branches.
        if (union & (7 * stride)) == 0:
            common = tl.full((128,), 0.0, tl.float32)
            for j in tl.static_range(8):
                common_odd = _odd(base, tl.load(masks + 30 + start + j))
                angle = tl.load(angles + start + j)
                common += tl.where(common_odd == 0, -angle, angle)
            partial = tl.reshape(tl.broadcast_to(common[None, :], 8, 128), (1024,))
        else:
            partial = tl.full((1024,), 0.0, tl.float32)
            for j in tl.static_range(8):
                odd = _odd(index, tl.load(masks + 30 + start + j))
                angle = tl.load(angles + start + j)
                partial += tl.where(odd == 0, -angle, angle)
        phase += partial
    tl.store(state + 2 * index, mag * tl.cos(phase))
    tl.store(state + 2 * index + 1, mag * tl.sin(phase))
