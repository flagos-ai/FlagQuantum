"""RZZ on a contiguous complex64 state, with one owner per amplitude."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .._validation import validate_angle_for_state, validate_inplace_state

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def apply_rzz_inplace_kernel(
    state: tl.tensor,
    theta: tl.tensor,
    size: tl.constexpr,
    first_bit: tl.constexpr,
    second_bit: tl.constexpr,
    angle_tensor: tl.constexpr,
    angle_batched: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = index < size
    odd_parity = (((index >> first_bit) ^ (index >> second_bit)) & 1) != 0
    offset = 2 * (index + batch * size)
    ar = tl.load(state + offset, valid, 0)
    ai = tl.load(state + offset + 1, valid, 0)
    if angle_tensor:
        angle = tl.load(theta + (batch if angle_batched else 0))
    else:
        angle = theta.to(tl.float32)
    c = libdevice.cos(angle * 0.5)
    s = libdevice.sin(angle * 0.5) * tl.where(odd_parity, 1.0, -1.0)
    yr, yi = c * ar - s * ai, s * ar + c * ai
    tl.store(state + offset, yr, valid)
    tl.store(state + offset + 1, yi, valid)


def apply_rzz_inplace(
    state: torch.Tensor, first_bit: int, second_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply RZZ = exp(-i theta Z⊗Z/2) with distinct LSB-numbered bits.

    State is contiguous complex64, shape (N,) or (B, N). The finite FP32 angle
    is a real scalar or a same-device tensor of shape (), (1,), or (B,).
    Returns the same state buffer; forward execution only.
    """
    size, batch = validate_inplace_state(state, (first_bit, second_bit))
    theta = validate_angle_for_state(theta, state)
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        apply_rzz_inplace_kernel[(triton.cdiv(size, 256), batch)](
            torch.view_as_real(state),
            theta,
            size=size,
            first_bit=first_bit,
            second_bit=second_bit,
            angle_tensor=isinstance(theta, torch.Tensor),
            angle_batched=isinstance(theta, torch.Tensor) and theta.numel() > 1,
            block=256,
            num_warps=4,
        )
    return state


__all__ = ["apply_rzz_inplace"]
