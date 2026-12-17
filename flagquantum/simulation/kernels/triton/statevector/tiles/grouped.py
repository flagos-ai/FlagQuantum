"""Apply a CUDA two-qubit matrix with one load per input amplitude."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from .inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["groups", "first", "second"])
def apply_grouped_matrix(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    groups: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    block: tl.constexpr,
    wide: tl.constexpr,
) -> None:
    group = tl.program_id(0) * block + tl.arange(0, block)
    if wide:
        group = group.to(tl.int64)
    valid = group < groups
    lo, hi = tl.minimum(first, second), tl.maximum(first, second)
    bits = (lo, hi)
    base = group
    for position in tl.static_range(2):
        bit = bits[position]
        mask = (1 << bit) - 1
        base = (base & mask) | ((base & ~mask) << 1)

    real = ()  # type: tuple[tl.tensor, ...]
    imag = ()  # type: tuple[tl.tensor, ...]
    positions = ()  # type: tuple[tl.tensor, ...]
    for lane in tl.static_range(4):
        index = base | (((lane >> 1) & 1) << first) | ((lane & 1) << second)
        ar, ai = _unpack_complex(tl.load(state + index, valid, 0))
        real += (ar,)
        imag += (ai,)
        positions += (index,)

    for row in tl.static_range(4):
        out_real = tl.full((block,), 0, tl.float32)
        out_imag = tl.full((block,), 0, tl.float32)
        for column in tl.static_range(4):
            offset = 2 * (row * 4 + column)
            mr = tl.load(matrix + offset)
            mi = tl.load(matrix + offset + 1)
            out_real += mr * real[column] - mi * imag[column]
            out_imag += mr * imag[column] + mi * real[column]
        tl.store(output + positions[row], _pack_complex(out_real, out_imag), valid)
