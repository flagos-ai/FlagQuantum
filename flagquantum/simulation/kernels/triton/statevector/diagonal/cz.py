"""CZ on a contiguous complex64 state, with one owner per amplitude."""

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
def apply_cz_inplace_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    control_bit: tl.constexpr,
    target_bit: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = index < size
    control_one = ((index >> control_bit) & 1) != 0
    target_one = ((index >> target_bit) & 1) != 0
    active = control_one & target_one
    offset = 2 * (index + batch * size)
    ar = tl.load(state + offset, valid, 0)
    ai = tl.load(state + offset + 1, valid, 0)
    yr, yi = -ar, -ai
    # Keep continuous reads/writes and preserve amplitudes outside the subspace.
    tl.store(state + offset, tl.where(active, yr, ar), valid)
    tl.store(state + offset + 1, tl.where(active, yi, ai), valid)


def apply_cz_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int
) -> torch.Tensor:
    """Apply CZ = diag(1, 1, 1, -1) with distinct LSB-numbered bits.

    State has shape (N,) or (B, N). Bits use LSB numbering.
    Returns the same buffer; forward execution only.
    """
    size, batch = validate_inplace_state(state, (control_bit, target_bit))
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        apply_cz_inplace_kernel[(triton.cdiv(size, 256), batch)](
            torch.view_as_real(state),
            size=size,
            control_bit=control_bit,
            target_bit=target_bit,
            block=256,
            num_warps=4,
        )
    return state


__all__ = ["apply_cz_inplace"]
