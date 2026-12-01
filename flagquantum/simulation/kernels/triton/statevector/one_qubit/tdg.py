"""TDG on a contiguous complex64 state, with one owner per amplitude."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .._validation import validate_inplace_state

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def apply_tdg_inplace_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    target_bit: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = index < size
    target_one = ((index >> target_bit) & 1) != 0
    offset = 2 * (index + batch * size)
    ar = tl.load(state + offset, valid, 0)
    ai = tl.load(state + offset + 1, valid, 0)
    yr = (ar + ai) * 0.7071067811865476
    yi = (ai - ar) * 0.7071067811865476
    # Keep continuous reads/writes and preserve amplitudes outside the subspace.
    tl.store(state + offset, tl.where(target_one, yr, ar), valid)
    tl.store(state + offset + 1, tl.where(target_one, yi, ai), valid)


def apply_tdg_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply T-dagger = diag(1, exp(-i pi/4)) to a complex64 state, in place.

    State has shape (N,) or (B, N). Bits use LSB numbering.
    Returns the same buffer; forward execution only.
    """
    size, batch = validate_inplace_state(state, (target_bit,))
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        apply_tdg_inplace_kernel[(triton.cdiv(size, 256), batch)](
            torch.view_as_real(state),
            size=size,
            target_bit=target_bit,
            block=256,
            num_warps=4,
        )
    return state


__all__ = ["apply_tdg_inplace"]
