"""Apply controlled-X by swapping only the control-one amplitudes."""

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
def apply_cx_inplace_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    control_bit: tl.constexpr,
    target_bit: tl.constexpr,
    block: tl.constexpr,
) -> None:
    pair = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = pair < size // 4

    # Insert two zero bits, then set control=1. Every pair has exactly one
    # owner, so the swaps are safe in place across all programs. Use this same
    # addressing strategy for every control/target position.
    low_bit = min(control_bit, target_bit)
    high_bit = max(control_bit, target_bit)
    with_low_zero = _insert_zero_bit(pair, low_bit)
    index0 = _insert_zero_bit(with_low_zero, high_bit) + (1 << control_bit)
    index0 += batch * size
    index1 = index0 + (1 << target_bit)

    # CX only permutes data: move both FP32 components together as 64 raw bits.
    # This also avoids separate, strided stores to real and imaginary parts.
    packed = tl.cast(state, tl.pointer_type(tl.int64))
    value0 = tl.load(packed + index0, valid, 0)
    value1 = tl.load(packed + index1, valid, 0)
    tl.store(packed + index0, value1, valid)
    tl.store(packed + index1, value0, valid)


def apply_cx_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int
) -> torch.Tensor:
    """Apply CX to a contiguous complex64 accelerator state, returning ``state``.

    The shape is ``(N,)`` or ``(B, N)``, with ``N`` a power of two >= 4.
    Bit 0 is the least significant state-index bit. Control and target order
    matters. No allocation or gate matrix is needed. Autograd is unsupported;
    gradient-tracked tensors require a ``torch.no_grad()`` context.
    """
    size, batch = validate_inplace_state(state, (control_bit, target_bit))
    if batch == 0:
        return state
    block = 256
    with torch.get_device_module(state.device).device(state.device):
        apply_cx_inplace_kernel[(triton.cdiv(size // 4, block), batch)](
            torch.view_as_real(state),
            size=size,
            control_bit=control_bit,
            target_bit=target_bit,
            block=block,
            num_warps=4,
        )
    return state


__all__ = ["apply_cx_inplace"]
