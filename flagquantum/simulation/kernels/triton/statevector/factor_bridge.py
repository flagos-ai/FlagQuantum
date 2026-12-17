"""Apply two independent four-qubit paths in one state pass."""

import triton
import triton.language as tl

from .factor_quad import _mix_quad_factor, _swap_nibbles
from .inplace_matrix import _pack_complex, _unpack_complex


@triton.jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def _apply_factor_bridge(
    state,
    first,
    second,
    third,
    fourth,
    fifth,
    sixth,
    output,
    bits_low,
    bits_high,
    order_low,
    order_high,
    block: tl.constexpr,
    omitted: tl.constexpr = 0,
):
    # Outer pairs AB and CD precede BC in each four-qubit group.
    # Swapping nibbles brings the second group into the same lane layout.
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
    if (omitted & 8) == 0:
        real, imag = _mix_quad_factor(real, imag, fourth, 0, block, True)
    if (omitted & 4) == 0:
        real, imag = _mix_quad_factor(real, imag, third, 2, block, True)
    if (omitted & 32) == 0:
        real, imag = _mix_quad_factor(real, imag, sixth, 1, block, True)
    real = _swap_nibbles(real, block)
    imag = _swap_nibbles(imag, block)
    if (omitted & 2) == 0:
        real, imag = _mix_quad_factor(real, imag, second, 0, block, True)
    if (omitted & 1) == 0:
        real, imag = _mix_quad_factor(real, imag, first, 2, block, True)
    if (omitted & 16) == 0:
        real, imag = _mix_quad_factor(real, imag, fifth, 1, block, True)
    real = _swap_nibbles(real, block)
    imag = _swap_nibbles(imag, block)
    tl.store(output + address, _pack_complex(real, imag))
