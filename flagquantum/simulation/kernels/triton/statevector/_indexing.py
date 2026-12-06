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
