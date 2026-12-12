"""Shared bit insertion for disjoint statevector amplitude groups."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _insert_zero_bit(index: tl.tensor, bit: tl.constexpr) -> tl.tensor:
    # Insert a zero at the target bit. To open two gaps, insert the lower one first.
    lower = index & ((1 << bit) - 1)  # low = bits [0, bit)
    return ((index - lower) << 1) + lower  # clear low, shift high up, restore low


@jit
def _group_base(
    group: tl.tensor, first: tl.constexpr, second: tl.constexpr, width: tl.constexpr
) -> tl.tensor:
    if width == 2:
        return _insert_zero_bit(group, first)
    low = min(first, second)
    high = max(first, second)
    return _insert_zero_bit(_insert_zero_bit(group, low), high)


@jit
def _basis_address(
    base: tl.tensor,
    basis: tl.constexpr,
    first: tl.constexpr,
    second: tl.constexpr,
    width: tl.constexpr,
) -> tl.tensor:
    if width == 2:
        return base + (basis << first)
    return base + ((basis >> 1) << first) + ((basis & 1) << second)
