"""Cycle the 01, 11 and 10 amplitudes for the ordered double-CNOT gate."""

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
def _dcx_kernel(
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
    packed = tl.cast(state, tl.pointer_type(tl.int64))
    p01 = packed + base + (1 << second)
    p10 = packed + base + (1 << first)
    p11 = p10 + (1 << second)
    a01 = tl.load(p01, valid, 0)
    a10 = tl.load(p10, valid, 0)
    a11 = tl.load(p11, valid, 0)
    tl.store(p01, a10, valid)
    tl.store(p10, a11, valid)
    tl.store(p11, a01, valid)


def apply_dcx_inplace(
    state: torch.Tensor, first_bit: int, second_bit: int
) -> torch.Tensor:
    size, batch = validate_inplace_state(state, (first_bit, second_bit))
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        _dcx_kernel[(triton.cdiv(size // 4, 256), batch)](
            torch.view_as_real(state),
            size=size,
            first=first_bit,
            second=second_bit,
            block=256,
            num_warps=4,
        )
    return state


__all__ = ["apply_dcx_inplace"]
