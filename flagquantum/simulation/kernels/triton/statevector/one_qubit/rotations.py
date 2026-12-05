"""Single-qubit rotations about the X, Y and Z axes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .._validation import validate_angle_for_state, validate_inplace_state
from .single_target import _apply_gate

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _rx(
    ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor, theta: tl.tensor
) -> tl.tuple:
    c, s = libdevice.cos(theta * 0.5), libdevice.sin(theta * 0.5)
    return c * ar + s * bi, c * ai - s * br, c * br + s * ai, c * bi - s * ar


def apply_rx_inplace(
    state: torch.Tensor, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta X/2); theta is a finite scalar or device FP32 tensor.

    Tensor angles have shape (), (1,), or (B,), for shared or per-sample angles.
    The state has shape (N,) or (B, N). Return the same tensor; no autograd.
    """
    return _apply_gate(state, (target_bit,), _rx, theta)


@jit
def _ry(
    ar: tl.tensor, ai: tl.tensor, br: tl.tensor, bi: tl.tensor, theta: tl.tensor
) -> tl.tuple:
    c, s = libdevice.cos(theta * 0.5), libdevice.sin(theta * 0.5)
    return c * ar - s * br, c * ai - s * bi, s * ar + c * br, s * ai + c * bi


def apply_ry_inplace(
    state: torch.Tensor, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta Y/2), with the same contract as apply_rx_inplace."""
    return _apply_gate(state, (target_bit,), _ry, theta)


@jit
def apply_rz_inplace_kernel(
    state: tl.tensor,
    theta: tl.tensor,
    size: tl.constexpr,
    target_bit: tl.constexpr,
    angle_tensor: tl.constexpr,
    angle_batched: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = index < size
    target_one = ((index >> target_bit) & 1) != 0
    offset = 2 * (index + batch * size)
    ar = tl.load(state + offset, valid, 0)
    ai = tl.load(state + offset + 1, valid, 0)
    if angle_tensor:
        angle = tl.load(theta + (batch if angle_batched else 0))
    else:
        angle = theta.to(tl.float32)
    c = libdevice.cos(angle * 0.5)
    s = libdevice.sin(angle * 0.5) * tl.where(target_one, 1.0, -1.0)
    yr, yi = c * ar - s * ai, s * ar + c * ai
    tl.store(state + offset, yr, valid)
    tl.store(state + offset + 1, yi, valid)


def apply_rz_inplace(
    state: torch.Tensor, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply RZ = diag(exp(-i theta/2), exp(i theta/2)), retaining global phase.

    State is contiguous complex64, shape (N,) or (B, N). The finite FP32 angle
    is a real scalar or a same-device tensor of shape (), (1,), or (B,).
    Returns the same state buffer; forward execution only.
    """
    size, batch = validate_inplace_state(state, (target_bit,))
    theta = validate_angle_for_state(theta, state)
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        apply_rz_inplace_kernel[(triton.cdiv(size, 256), batch)](
            torch.view_as_real(state),
            theta,
            size=size,
            target_bit=target_bit,
            angle_tensor=isinstance(theta, torch.Tensor),
            angle_batched=isinstance(theta, torch.Tensor) and theta.numel() > 1,
            block=256,
            num_warps=4,
        )
    return state


__all__ = ["apply_rx_inplace", "apply_ry_inplace", "apply_rz_inplace"]
