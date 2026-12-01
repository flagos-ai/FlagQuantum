"""Exchange the 01 and 10 amplitudes with a phase of +i or -i."""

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
def _iswap_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    first: tl.constexpr,
    second: tl.constexpr,
    adjoint: tl.constexpr,
    block: tl.constexpr,
) -> None:
    group = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = group < size // 4
    base = _insert_zero_bit(group, min(first, second))
    base = (
        _insert_zero_bit(base, max(first, second))
        + tl.program_id(1).to(tl.int64) * size
    )
    a = state + 2 * (base + (1 << second))
    b = state + 2 * (base + (1 << first))
    ar, ai = tl.load(a, valid, 0), tl.load(a + 1, valid, 0)
    br, bi = tl.load(b, valid, 0), tl.load(b + 1, valid, 0)
    sign = -1.0 if adjoint else 1.0
    tl.store(a, -sign * bi, valid)
    tl.store(a + 1, sign * br, valid)
    tl.store(b, -sign * ai, valid)
    tl.store(b + 1, sign * ar, valid)


def _apply_iswap(
    state: torch.Tensor, first_bit: int, second_bit: int, *, adjoint: bool
) -> torch.Tensor:
    size, batch = validate_inplace_state(state, (first_bit, second_bit))
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        _iswap_kernel[(triton.cdiv(size // 4, 256), batch)](
            torch.view_as_real(state),
            size=size,
            first=first_bit,
            second=second_bit,
            adjoint=adjoint,
            block=256,
            num_warps=4,
        )
    return state


def apply_iswap_inplace(
    state: torch.Tensor, first_bit: int, second_bit: int
) -> torch.Tensor:
    return _apply_iswap(state, first_bit, second_bit, adjoint=False)


def apply_iswapdg_inplace(
    state: torch.Tensor, first_bit: int, second_bit: int
) -> torch.Tensor:
    return _apply_iswap(state, first_bit, second_bit, adjoint=True)


__all__ = ["apply_iswap_inplace", "apply_iswapdg_inplace"]
