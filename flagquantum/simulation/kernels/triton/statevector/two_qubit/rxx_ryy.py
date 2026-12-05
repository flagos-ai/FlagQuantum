"""Matrix-free RXX/RYY, pairing indices that differ in both target bits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .._indexing import _insert_zero_bit
from .._validation import validate_angle_for_state, validate_inplace_state

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def apply_pauli_rotation_inplace_kernel(
    state: tl.tensor,
    theta: tl.tensor,
    size: tl.constexpr,
    first: tl.constexpr,
    second: tl.constexpr,
    gate: tl.constexpr,
    angle_tensor: tl.constexpr,
    angle_batched: tl.constexpr,
    block: tl.constexpr,
) -> None:
    tl.static_assert(gate == "rxx" or gate == "ryy", "Unsupported Pauli rotation")
    pair = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = pair < size // 2
    # An index with bit first cleared owns the pair; its partner sets that bit.
    # This partitions the entire state without inter-program read/write races.
    index = _insert_zero_bit(pair, first)
    partner = index ^ ((1 << first) | (1 << second))
    i, j = index + batch * size, partner + batch * size
    ar, ai = tl.load(state + 2 * i, valid, 0), tl.load(state + 2 * i + 1, valid, 0)
    br, bi = tl.load(state + 2 * j, valid, 0), tl.load(state + 2 * j + 1, valid, 0)
    if angle_tensor:
        angle = tl.load(theta + (batch if angle_batched else 0))
    else:
        angle = theta.to(tl.float32)
    c, s = libdevice.cos(angle * 0.5), libdevice.sin(angle * 0.5)
    if gate == "ryy":
        # YY maps 00 <-> -11 and 01 <-> 10; XX always has coefficient +1.
        s = s * tl.where(((index >> second) & 1) != 0, 1.0, -1.0)
    yr, yi = c * ar + s * bi, c * ai - s * br
    zr, zi = c * br + s * ai, c * bi - s * ar
    tl.store(state + 2 * i, yr, valid)
    tl.store(state + 2 * i + 1, yi, valid)
    tl.store(state + 2 * j, zr, valid)
    tl.store(state + 2 * j + 1, zi, valid)


def _apply(
    state: torch.Tensor,
    first_bit: int,
    second_bit: int,
    theta: float | torch.Tensor,
    gate: str,
) -> torch.Tensor:
    size, batch = validate_inplace_state(state, (first_bit, second_bit))
    theta = validate_angle_for_state(theta, state)
    if batch == 0:
        return state
    with torch.get_device_module(state.device).device(state.device):
        apply_pauli_rotation_inplace_kernel[(triton.cdiv(size // 2, 256), batch)](
            torch.view_as_real(state),
            theta,
            size=size,
            first=first_bit,
            second=second_bit,
            gate=gate,
            angle_tensor=isinstance(theta, torch.Tensor),
            angle_batched=isinstance(theta, torch.Tensor) and theta.numel() > 1,
            block=256,
            num_warps=4,
        )
    return state


def apply_rxx_inplace(
    state: torch.Tensor, first_bit: int, second_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta X⊗X/2) with distinct LSB-numbered bits.

    State is contiguous complex64, shape (N,) or (B, N). The finite FP32 angle
    is a real scalar or a same-device tensor of shape (), (1,), or (B,).
    Returns the same state buffer; forward execution only.
    """
    return _apply(state, first_bit, second_bit, theta, "rxx")


def apply_ryy_inplace(
    state: torch.Tensor, first_bit: int, second_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta Y⊗Y/2), with the same contract as apply_rxx_inplace."""
    return _apply(state, first_bit, second_bit, theta, "ryy")


__all__ = ["apply_rxx_inplace", "apply_ryy_inplace"]
