"""I, X, CCX and CSWAP using one owner per exchanged amplitude pair."""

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
def apply_permutation_inplace_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    first: tl.constexpr,
    second: tl.constexpr,
    swap: tl.constexpr,
    control_mask: tl.constexpr,
    block: tl.constexpr,
) -> None:
    pair = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    if swap:
        valid = pair < size // 4
        low_bit, high_bit = min(first, second), max(first, second)
        base = _insert_zero_bit(pair, low_bit)
        base = _insert_zero_bit(base, high_bit) + batch * size
        i, j = base + (1 << first), base + (1 << second)
    else:
        valid = pair < size // 2
        i = _insert_zero_bit(pair, first) + batch * size
        j = i + (1 << first)
    # Transport the two FP32 components together; this is not FP64 arithmetic.
    packed = tl.cast(state, tl.pointer_type(tl.int64))
    a, b = tl.load(packed + i, valid, 0), tl.load(packed + j, valid, 0)
    if control_mask:
        # Same traversal for every control position; select packed original
        # values outside the control-one subspace, without any complex math.
        active = (i & control_mask) == control_mask
        out_i, out_j = tl.where(active, b, a), tl.where(active, a, b)
    else:
        out_i, out_j = b, a
    tl.store(packed + i, out_i, valid)
    tl.store(packed + j, out_j, valid)


def _apply(
    state: torch.Tensor, bits: tuple[int, ...], controls: tuple[int, ...] = ()
) -> torch.Tensor:
    size, batch = validate_inplace_state(state, controls + bits)
    if batch == 0:
        return state
    swap = len(bits) == 2
    with torch.get_device_module(state.device).device(state.device):
        apply_permutation_inplace_kernel[(triton.cdiv(size >> len(bits), 256), batch)](
            torch.view_as_real(state),
            size=size,
            first=bits[0],
            second=bits[-1],
            swap=swap,
            control_mask=sum(1 << bit for bit in controls),
            block=256,
            num_warps=4,
        )
    return state


def apply_i_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Validate an identity operation and return the state without a launch."""
    validate_inplace_state(state, (target_bit,))
    return state


def apply_x_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply X by swapping target-zero/one amplitudes; bit 0 is the LSB."""
    return _apply(state, (target_bit,))


def apply_ccx_inplace(
    state: torch.Tensor,
    first_control_bit: int,
    second_control_bit: int,
    target_bit: int,
) -> torch.Tensor:
    """Apply X only where both distinct control bits are one (Toffoli)."""
    return _apply(state, (target_bit,), (first_control_bit, second_control_bit))


def apply_cswap_inplace(
    state: torch.Tensor, control_bit: int, first_bit: int, second_bit: int
) -> torch.Tensor:
    """Swap two target bits only where the distinct control bit is one (Fredkin)."""
    return _apply(state, (first_bit, second_bit), (control_bit,))


__all__ = [
    "apply_i_inplace",
    "apply_x_inplace",
    "apply_ccx_inplace",
    "apply_cswap_inplace",
]
