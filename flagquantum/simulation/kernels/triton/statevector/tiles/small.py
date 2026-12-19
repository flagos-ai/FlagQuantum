"""CUDA matrix kernel with runtime state size and bit positions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["size", "first_bit", "second_bit"])
def _apply_small_matrix(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    size: tl.tensor,
    first_bit: tl.tensor,
    second_bit: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = (index >> first_bit) & 1
    base = index & ~(1 << first_bit)
    if width == 2:
        row = (row << 1) | ((index >> second_bit) & 1)
        base = base & ~(1 << second_bit)
    real = tl.full((block,), 0, tl.float32)
    imag = tl.full((block,), 0, tl.float32)
    for column in tl.static_range(1 << width):
        source = base | ((column >> (width - 1)) << first_bit)
        if width == 2:
            source = source | ((column & 1) << second_bit)
        offset = 2 * ((row << width) + column)
        ar = tl.load(state + 2 * source, valid, 0.0)
        ai = tl.load(state + 2 * source + 1, valid, 0.0)
        mr = tl.load(matrix + offset, valid, 0.0)
        mi = tl.load(matrix + offset + 1, valid, 0.0)
        real += mr * ar - mi * ai
        imag += mr * ai + mi * ar
    tl.store(output + 2 * index, real, valid)
    tl.store(output + 2 * index + 1, imag, valid)
