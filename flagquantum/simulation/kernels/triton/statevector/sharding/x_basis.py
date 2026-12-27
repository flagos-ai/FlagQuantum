"""Write a local product state after a CX/RX interval in the X basis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _odd(index: tl.tensor, mask: tl.tensor) -> tl.tensor:
    count = tl.inline_asm_elementwise(
        "popc.b32 $0, $1;",
        constraints="=r,r",
        args=[index & mask],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return count & 1


@jit(do_not_specialize=["terms", "split", "rank"])
def _x_basis(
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
    index = tl.program_id(0) * 256 + tl.arange(0, 256)
    if rank != 0:
        # No rank qubit has been touched. Only rank zero has support.
        tl.store(state + 2 * index, 0.0)
        tl.store(state + 2 * index + 1, 0.0)
        return
    source = tl.full((256,), 0, tl.int32)
    for bit in tl.static_range(30):
        source |= _odd(index, tl.load(masks + bit)) << bit
    mask = (1 << split) - 1
    mag = tl.load(left + (source >> (2 * split)))
    mag *= tl.load(middle + ((source >> split) & mask))
    mag *= tl.load(right + (source & mask))
    phase = tl.full((256,), 0.0, tl.float32)
    for start in tl.range(0, terms, 8):
        partial = tl.full((256,), 0.0, tl.float32)
        for j in tl.static_range(8):
            odd = _odd(index, tl.load(masks + 30 + start + j))
            angle = tl.load(angles + start + j)
            partial += tl.where(odd == 0, -angle, angle)
        phase += partial
    tl.store(state + 2 * index, mag * tl.cos(phase))
    tl.store(state + 2 * index + 1, mag * tl.sin(phase))
