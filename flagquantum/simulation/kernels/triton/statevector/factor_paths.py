"""Precompiled pairs of four-qubit stars, chains and rings."""

import triton
import triton.language as tl

from .factor_tile import _apply_tile, _program

_STAR_EDGES = ((0, 1), (0, 2), (0, 3))
_CHAIN_EDGES = ((0, 1), (1, 2), (2, 3))
_RING_EDGES = _CHAIN_EDGES + ((3, 0),)


def _paired_program(
    first: tuple[tuple[int, int], ...], second: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    return _program(tuple((a + 4, b + 4) for a, b in first) + second)


_STAR: tl.constexpr = tl.constexpr(_paired_program(_STAR_EDGES, _STAR_EDGES))


@triton.jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def _apply_factor_star(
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
):
    _apply_tile(
        state,
        (first, second, third, fourth, fifth, sixth),
        output,
        bits_low,
        bits_high,
        order_low,
        order_high,
        _STAR,
        block,
    )


_MIXED: tl.constexpr = tl.constexpr(_paired_program(_STAR_EDGES, _CHAIN_EDGES))


@triton.jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def _apply_factor_mixed(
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
):
    _apply_tile(
        state,
        (first, second, third, fourth, fifth, sixth),
        output,
        bits_low,
        bits_high,
        order_low,
        order_high,
        _MIXED,
        block,
    )


_RING: tl.constexpr = tl.constexpr(_paired_program(_RING_EDGES, _RING_EDGES))


@triton.jit(do_not_specialize=["bits_low", "bits_high", "order_low", "order_high"])
def _apply_factor_ring(
    state,
    first,
    second,
    third,
    fourth,
    fifth,
    sixth,
    seventh,
    eighth,
    output,
    bits_low,
    bits_high,
    order_low,
    order_high,
    block: tl.constexpr,
):
    _apply_tile(
        state,
        (first, second, third, fourth, fifth, sixth, seventh, eighth),
        output,
        bits_low,
        bits_high,
        order_low,
        order_high,
        _RING,
        block,
    )
