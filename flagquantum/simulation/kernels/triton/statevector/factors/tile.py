"""Experimental eight-qubit tiles specialized by local gate order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from ..tiles.inplace import _pack_complex, _unpack_complex
from .quad import _mix_quad_factor

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _permute_tile(
    value: tl.tensor, axes: tl.constexpr, block: tl.constexpr
) -> tl.tensor:
    return tl.permute(
        value.reshape((2, 2, 2, 2, 2, 2, 2, 2, block)),
        (
            (axes >> 0) & 7,
            (axes >> 3) & 7,
            (axes >> 6) & 7,
            (axes >> 9) & 7,
            (axes >> 12) & 7,
            (axes >> 15) & 7,
            (axes >> 18) & 7,
            (axes >> 21) & 7,
            8,
        ),
    ).reshape((256, block))


@jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def _apply_tile(
    state: tl.tensor,
    matrices: tl.tensor,
    output: tl.tensor,
    bits_low: tl.tensor,
    bits_high: tl.tensor,
    order_low: tl.tensor,
    order_high: tl.tensor,
    program: tl.constexpr,
    block: tl.constexpr,
) -> None:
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

    for i in tl.static_range(len(program) // 2):
        real = _permute_tile(real, program[2 * i], block)
        imag = _permute_tile(imag, program[2 * i], block)
        real, imag = _mix_quad_factor(real, imag, matrices[i], 0, block, True)
        real = _permute_tile(real, program[2 * i + 1], block)
        imag = _permute_tile(imag, program[2 * i + 1], block)
    tl.store(output + address, _pack_complex(real, imag))


def _program(pairs: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
    result: list[tuple[int, ...]] = []
    for pair in pairs:
        axes = tuple(i for i in range(8) if i not in pair) + pair + (8,)
        result.extend((axes, tuple(axes.index(i) for i in range(9))))
    return tuple(sum(v << (3 * i) for i, v in enumerate(a[:8])) for a in result)


_CHAIN: tl.constexpr = tl.constexpr(
    _program(((4, 5), (5, 6), (6, 7), (0, 1), (1, 2), (2, 3)))
)


@jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def _apply_factor_chain(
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
) -> None:
    _apply_tile(
        state,
        (first, second, third, fourth, fifth, sixth),
        output,
        bits_low,
        bits_high,
        order_low,
        order_high,
        _CHAIN,
        block,
    )
