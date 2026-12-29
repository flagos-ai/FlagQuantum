"""Apply two independent four-qubit paths in one state pass."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from ..tiles.inplace import _pack_complex, _unpack_complex
from .quad import _mix_quad_factor, _swap_nibbles

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def _apply_factor_bridge(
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
    omitted: tl.constexpr = 0,
) -> None:
    # Outer pairs AB and CD precede BC in each four-qubit group.
    # With factors 3, 4 and 6 absent, put the only active path in the
    # low four lane bits at load and store. Keep the packed axes unchanged.
    base = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.arange(0, 256)
    single_path: tl.constexpr = (omitted & 0b101100) == 0b101100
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
        if single_path:
            lane_offset |= ((lane >> ((7 - position) ^ 4)) & 1) << bit
        else:
            lane_offset |= ((lane >> (7 - position)) & 1) << bit
    address = lane_offset[:, None] | base[None, :]
    real, imag = _unpack_complex(tl.load(state + address))
    if (omitted & 8) == 0:
        real, imag = _mix_quad_factor(real, imag, fourth, 0, block, True)
    if (omitted & 4) == 0:
        real, imag = _mix_quad_factor(real, imag, third, 2, block, True)
    if (omitted & 32) == 0:
        real, imag = _mix_quad_factor(real, imag, sixth, 1, block, True)
    if not single_path:
        real = _swap_nibbles(real, block)
        imag = _swap_nibbles(imag, block)
    if (omitted & 2) == 0:
        real, imag = _mix_quad_factor(real, imag, second, 0, block, True)
    if (omitted & 1) == 0:
        real, imag = _mix_quad_factor(real, imag, first, 2, block, True)
    if (omitted & 16) == 0:
        real, imag = _mix_quad_factor(real, imag, fifth, 1, block, True)
    if not single_path:
        real = _swap_nibbles(real, block)
        imag = _swap_nibbles(imag, block)
    tl.store(output + address, _pack_complex(real, imag))
