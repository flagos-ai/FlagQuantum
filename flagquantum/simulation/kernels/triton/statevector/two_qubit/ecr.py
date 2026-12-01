"""Apply the echoed cross-resonance gate in the ordered two-wire basis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .._indexing import _insert_zero_bit
from .._validation import validate_inplace_state

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _ecr_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    first: tl.constexpr,
    second: tl.constexpr,
    block: tl.constexpr,
) -> None:
    group = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = group < size // 4
    base = _insert_zero_bit(group, min(first, second))
    base = (
        _insert_zero_bit(base, max(first, second))
        + tl.program_id(1).to(tl.int64) * size
    )
    p00 = state + 2 * base
    p01 = p00 + 2 * (1 << second)
    p10 = p00 + 2 * (1 << first)
    p11 = p10 + 2 * (1 << second)
    ar, ai = tl.load(p00, valid, 0), tl.load(p00 + 1, valid, 0)
    br, bi = tl.load(p01, valid, 0), tl.load(p01 + 1, valid, 0)
    cr, ci = tl.load(p10, valid, 0), tl.load(p10 + 1, valid, 0)
    dr, di = tl.load(p11, valid, 0), tl.load(p11 + 1, valid, 0)
    # (a, b, c, d) -> (c+i*d, d+i*c, a-i*b, b-i*a) / sqrt(2).
    scale = 0.7071067811865476
    tl.store(p00, (cr - di) * scale, valid)
    tl.store(p00 + 1, (ci + dr) * scale, valid)
    tl.store(p01, (dr - ci) * scale, valid)
    tl.store(p01 + 1, (di + cr) * scale, valid)
    tl.store(p10, (ar + bi) * scale, valid)
    tl.store(p10 + 1, (ai - br) * scale, valid)
    tl.store(p11, (br + ai) * scale, valid)
    tl.store(p11 + 1, (bi - ar) * scale, valid)


def apply_ecr_inplace(
    state: torch.Tensor, first_bit: int, second_bit: int
) -> torch.Tensor:
    size, batch = validate_inplace_state(state, (first_bit, second_bit))
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        _ecr_kernel[(triton.cdiv(size // 4, 256), batch)](
            torch.view_as_real(state),
            size=size,
            first=first_bit,
            second=second_bit,
            block=256,
            num_warps=4,
        )
    return state


__all__ = ["apply_ecr_inplace"]
