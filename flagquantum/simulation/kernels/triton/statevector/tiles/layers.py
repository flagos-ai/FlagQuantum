"""Packed complex64 state passes for commuting phases and adjacent factors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from ..factors.quad import _mix_quad_factor
from .inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _multiply(
    ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor
) -> tuple[tl.tensor, tl.tensor]:
    return ar * br - ai * bi, ar * bi + ai * br


@jit(do_not_specialize=["bit", "split"])
def _phase_rotation(
    state: tl.tensor,
    tables: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    bit: tl.tensor,
    split: tl.tensor,
    block: tl.constexpr,
) -> None:
    """Apply controlled phases on one qubit immediately before its unary gate."""
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = (1 << bit) - 1
    zero = (i & mask) | ((i & ~mask) << 1)
    one = zero | (1 << bit)
    ar, ai = _unpack_complex(tl.load(state + zero))
    br, bi = _unpack_complex(tl.load(state + one))
    half = 1 << split
    lr, li = _unpack_complex(tl.load(tables + (i & (half - 1))))
    hr, hi = _unpack_complex(tl.load(tables + half + (i >> split)))
    pr, pi = _multiply(lr, li, hr, hi)
    br, bi = _multiply(br, bi, pr, pi)
    for row in tl.static_range(2):
        xr, xi = _multiply(
            ar, ai, tl.load(matrix + 4 * row), tl.load(matrix + 4 * row + 1)
        )
        yr, yi = _multiply(
            br, bi, tl.load(matrix + 4 * row + 2), tl.load(matrix + 4 * row + 3)
        )
        tl.store(output + zero + (row << bit), _pack_complex(xr + yr, xi + yi))


@jit
def _parity_phases(
    state: tl.tensor, terms: tl.tensor, output: tl.tensor, block: tl.constexpr
) -> None:
    """Each RZZ contributes its odd or even parity phase. Padding is identity."""
    i = tl.program_id(0) * block + tl.arange(0, block)
    r, j = _unpack_complex(tl.load(state + i))
    split = tl.load(terms + 96).to(tl.int32)
    half = 1 << split
    lo = 98 + 2 * (i & (half - 1))
    hi = 98 + 2 * (half + (i >> split))
    r, j = _multiply(r, j, tl.load(terms + lo), tl.load(terms + lo + 1))
    r, j = _multiply(r, j, tl.load(terms + hi), tl.load(terms + hi + 1))
    for k in tl.static_range(16):
        a = tl.load(terms + 6 * k).to(tl.int32)
        b = tl.load(terms + 6 * k + 1).to(tl.int32)
        odd = (((i >> a) ^ (i >> b)) & 1) != 0
        pr = tl.where(odd, tl.load(terms + 6 * k + 4), tl.load(terms + 6 * k + 2))
        pi = tl.where(odd, tl.load(terms + 6 * k + 5), tl.load(terms + 6 * k + 3))
        r, j = _multiply(r, j, pr, pi)
    tl.store(output + i, _pack_complex(r, j))


@jit(do_not_specialize=["bit"])
def _staggered_factors(
    state: tl.tensor,
    matrices: tl.tensor,
    output: tl.tensor,
    bit: tl.tensor,
    block: tl.constexpr,
) -> None:
    """Four adjacent pairs followed by the three pairs between them."""
    i = tl.program_id(0) * block + tl.arange(0, block)
    mask = (1 << bit) - 1
    base = (i & mask) | ((i & ~mask) << 8)
    address = (tl.arange(0, 256)[:, None] << bit) | base[None, :]
    r, j = _unpack_complex(tl.load(state + address))
    for k in tl.static_range(4):
        r, j = _mix_quad_factor(r, j, matrices + k * 32, 6 - 2 * k, block)
    for k in tl.static_range(3):
        r, j = _mix_quad_factor(r, j, matrices + (k + 4) * 32, 5 - 2 * k, block)
    tl.store(output + address, _pack_complex(r, j))
