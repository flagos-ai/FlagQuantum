"""Block-diagonal pair factors for eight-qubit tiles and bridge connectors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


from ..factors.quad import (
    _factor_columns,
    _mix_quad_factor,
    _restore_factor,
    _swap_nibbles,
)
from ..sharding.jit import (
    _columns,
    _cycle,
)
from ..tiles.inplace import (
    _pack_complex,
    _unpack_complex,
)


@jit
def _controlled_row(
    matrix: tl.tensor,
    row: tl.constexpr,
    real: tl.tensor,
    imag: tl.tensor,
    flipped: tl.constexpr = False,
) -> tuple[tl.tensor, tl.tensor]:
    out_real = tl.full(real[0].shape, 0, tl.float32)
    out_imag = tl.full(imag[0].shape, 0, tl.float32)
    # The control is the low bit when the planner reverses a parent.
    start: tl.constexpr = row % 2 if flipped else 2 * (row // 2)
    stride: tl.constexpr = 2 if flipped else 1
    for col in tl.static_range(start, start + 2 * stride, stride):
        offset = 2 * (row * 4 + col)
        mr = tl.load(matrix + offset)
        mi = tl.load(matrix + offset + 1)
        out_real = out_real + mr * real[col] - mi * imag[col]
        out_imag = out_imag + mr * imag[col] + mi * real[col]
    return out_real, out_imag


@jit
def _controlled_factor(
    real: tl.tensor,
    imag: tl.tensor,
    matrix: tl.tensor,
    shift: tl.constexpr,
    block: tl.constexpr,
    flipped: tl.constexpr = False,
) -> tuple[tl.tensor, tl.tensor]:
    real = _factor_columns(real, shift, block)
    imag = _factor_columns(imag, shift, block)
    real_0, imag_0 = _controlled_row(matrix, 0, real, imag, flipped)
    real_1, imag_1 = _controlled_row(matrix, 1, real, imag, flipped)
    real_2, imag_2 = _controlled_row(matrix, 2, real, imag, flipped)
    real_3, imag_3 = _controlled_row(matrix, 3, real, imag, flipped)
    return (
        _restore_factor(real_0, real_1, real_2, real_3, shift, block),
        _restore_factor(imag_0, imag_1, imag_2, imag_3, shift, block),
    )


@jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def controlled_bridge(
    state: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    third: tl.tensor,
    fourth: tl.tensor,
    fifth: tl.tensor,
    sixth: tl.tensor,
    output: tl.tensor,
    bits_low: tl.tensor,
    bits_high: tl.tensor,
    order_low: tl.tensor,
    order_high: tl.tensor,
    block: tl.constexpr,
    orientation: tl.constexpr,
) -> None:
    # Outer pairs AB and CD precede BC in each four-qubit group.
    base = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.arange(0, 256)
    lane_offset = tl.full((256,), 0, tl.int32)
    for position in tl.static_range(8):
        if position < 4:
            ordered = (order_low >> (5 * position)) & 31
            bit = (bits_low >> (5 * position)) & 31
        else:
            ordered = (order_high >> (5 * (position - 4))) & 31
            bit = (bits_high >> (5 * (position - 4))) & 31
        mask = (1 << ordered) - 1
        base = (base & mask) | ((base & ~mask) << 1)
        lane_offset |= ((lane >> (7 - position)) & 1) << bit
    address = lane_offset[:, None] | base[None, :]
    real, imag = _unpack_complex(tl.load(state + address))
    if orientation < 0:
        real, imag = _mix_quad_factor(real, imag, fourth, 0, block, True)
    else:
        real, imag = _controlled_factor(real, imag, fourth, 0, block, orientation & 8)
    if orientation < 0:
        real, imag = _mix_quad_factor(real, imag, third, 2, block, True)
    else:
        real, imag = _controlled_factor(real, imag, third, 2, block, orientation & 4)
    real, imag = _controlled_factor(real, imag, sixth, 1, block)
    real = _swap_nibbles(real, block)
    imag = _swap_nibbles(imag, block)
    if orientation < 0:
        real, imag = _mix_quad_factor(real, imag, second, 0, block, True)
    else:
        real, imag = _controlled_factor(real, imag, second, 0, block, orientation & 2)
    if orientation < 0:
        real, imag = _mix_quad_factor(real, imag, first, 2, block, True)
    else:
        real, imag = _controlled_factor(real, imag, first, 2, block, orientation & 1)
    real, imag = _controlled_factor(real, imag, fifth, 1, block)
    real = _swap_nibbles(real, block)
    imag = _swap_nibbles(imag, block)
    tl.store(output + address, _pack_complex(real, imag))


@jit(do_not_specialize=["lo", "hi", "slo", "shi"])
def controlled_tile(
    state: tl.tensor,
    m0: tl.tensor,
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    lo: tl.tensor,
    hi: tl.tensor,
    slo: tl.tensor,
    shi: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    matrices = (m0, m1, m2, m3)
    base = tl.program_id(0) * block + tl.arange(0, block)
    lanes = tl.arange(0, 1 << width)
    offsets = tl.full((1 << width,), 0, tl.int32)
    for i in tl.static_range(width):
        if i < 4:
            pos = (slo >> (5 * i)) & 31
            bit = (lo >> (5 * i)) & 31
        else:
            pos = (shi >> (5 * (i - 4))) & 31
            bit = (hi >> (5 * (i - 4))) & 31
        mask = (1 << pos) - 1
        base = (base & mask) | ((base & ~mask) << 1)
        offsets |= ((lanes >> (width - 1 - i)) & 1) << bit
    address = offsets[:, None] | base[None, :]
    real, imag = _unpack_complex(tl.load(state + address))
    # Rotate the processed axes to the front after each butterfly. All
    # factors are disjoint, so traversing them in reverse restores lane order.
    for j in tl.static_range(width // 2):
        rs = _columns(real, 1 << (width - 2), block)
        ims = _columns(imag, 1 << (width - 2), block)
        m = matrices[width // 2 - 1 - j]
        r0, i0 = _controlled_row(m, 0, rs, ims)
        r1, i1 = _controlled_row(m, 1, rs, ims)
        r2, i2 = _controlled_row(m, 2, rs, ims)
        r3, i3 = _controlled_row(m, 3, rs, ims)
        real = _cycle(r0, r1, r2, r3, 1 << (width - 2), block)
        imag = _cycle(i0, i1, i2, i3, 1 << (width - 2), block)
    tl.debug_barrier()
    tl.store(state + address, _pack_complex(real, imag))
