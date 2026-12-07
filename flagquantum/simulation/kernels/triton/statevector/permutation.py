"""In-place statevector permutations on packed complex amplitudes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from ._forward_inputs import validate_inplace_state
from ._indexing import _insert_zero_bit

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _apply_packed_cx_inplace_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    control_bit: tl.constexpr,
    target_bit: tl.constexpr,
    block: tl.constexpr,
    words: tl.constexpr,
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

    packed = tl.cast(state, tl.pointer_type(tl.int64))
    for word in tl.static_range(words):
        offset0 = words * index0 + word
        offset1 = words * index1 + word
        value0 = tl.load(packed + offset0, valid, 0)
        value1 = tl.load(packed + offset1, valid, 0)
        tl.store(packed + offset0, value1, valid)
        tl.store(packed + offset1, value0, valid)


def _validated_words(
    state: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    bits: tuple[int, int],
) -> tuple[tuple[torch.Tensor, ...], int, int]:
    if isinstance(state, torch.Tensor):
        if state.dtype not in (torch.complex64, torch.complex128):
            raise ValueError("permutations require complex64 or complex128 storage")
        size, batch = validate_inplace_state(state, bits, state.dtype)
        return (state,), size, batch
    if len(state) != 2:
        raise ValueError("Double-Single state requires high and low words")
    high, low = state
    size, batch = validate_inplace_state(high, bits)
    validate_inplace_state(low, bits)
    if high.shape != low.shape or high.device != low.device:
        raise ValueError("Double-Single words must share shape and device")
    if (
        high.numel()
        and high.untyped_storage().data_ptr() == low.untyped_storage().data_ptr()
    ):
        raise ValueError("in-place Double-Single words must use disjoint storage")
    return state, size, batch


def apply_cx_inplace(
    state: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    control_bit: int,
    target_bit: int,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply controlled-X in place, preserving the amplitude bits.

    State has shape (B, N), with power-of-two N >= 4. Bit zero is the least
    significant state-index bit. Accepts contiguous CUDA complex64 or
    complex128, or a disjoint pair of complex64 Double-Single words.
    Autograd is unsupported. The original state or pair is returned.
    """
    components, size, batch = _validated_words(state, (control_bit, target_bit))
    if batch == 0:
        return state
    block = 256
    for component in components:
        with torch.get_device_module(component.device).device(component.device):
            _apply_packed_cx_inplace_kernel[(triton.cdiv(size // 4, block), batch)](
                torch.view_as_real(component),
                size=size,
                control_bit=control_bit,
                target_bit=target_bit,
                block=block,
                words=component.element_size() // 8,
                num_warps=4,
            )
    return state


@jit
def _apply_tiled_swap_inplace_kernel(
    state: tl.tensor,
    size: tl.constexpr,
    low: tl.constexpr,
    high: tl.constexpr,
    tile: tl.constexpr,
    block: tl.constexpr,
    words: tl.constexpr,
) -> None:
    lane = tl.arange(0, block)
    index = tl.program_id(0).to(tl.int64) * block + lane
    batch = tl.program_id(1).to(tl.int64) * size
    packed = tl.cast(state, tl.pointer_type(tl.int64))

    for word in tl.static_range(words):
        # Each program owns a complete set of tiles closed under SWAP. Gather from
        # loaded tiles so cross-thread exchanges finish before those tiles are stored.
        if (1 << high) < tile:
            # Both bits lie within each contiguous tile.
            different = ((lane >> low) ^ (lane >> high)) & 1
            source = lane ^ (different << low) ^ (different << high)
            values = tl.load(packed + words * (batch + index) + word, index < size, 0)
            output = tl.gather(values, source, axis=0)
            tl.store(packed + words * (batch + index) + word, output, index < size)
        elif (1 << low) < tile:
            # The low bit is inside a tile; the high bit selects its partner tile.
            first = _insert_zero_bit(index, high)
            second = first + (1 << high)
            valid = index < size // 2
            a = tl.load(packed + words * (batch + first) + word, valid, 0)
            b = tl.load(packed + words * (batch + second) + word, valid, 0)
            partner = lane ^ (1 << low)
            a_partner = tl.gather(a, partner, axis=0)
            b_partner = tl.gather(b, partner, axis=0)
            low_one = (lane & (1 << low)) != 0
            out_a = tl.where(low_one, b_partner, a)
            out_b = tl.where(low_one, b, a_partner)
            tl.store(packed + words * (batch + first) + word, out_a, valid)
            tl.store(packed + words * (batch + second) + word, out_b, valid)
        else:
            # Both bits select whole tiles. Only the 01/10 tiles need moving.
            base = _insert_zero_bit(_insert_zero_bit(index, low), high)
            first, second = base + (1 << low), base + (1 << high)
            valid = index < size // 4
            a = tl.load(packed + words * (batch + first) + word, valid, 0)
            b = tl.load(packed + words * (batch + second) + word, valid, 0)
            tl.store(packed + words * (batch + first) + word, b, valid)
            tl.store(packed + words * (batch + second) + word, a, valid)


def apply_swap_inplace(
    state: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    first_bit: int,
    second_bit: int,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exchange two state-index bits in place under the CX storage contract."""
    components, size, batch = _validated_words(state, (first_bit, second_bit))
    if batch == 0:
        return state
    low, high = sorted((first_bit, second_bit))
    block = 256
    for component in components:
        # Fixed 64-byte tiles grouped into one program.
        tile = 64 // component.element_size()
        external_bits = int((1 << low) >= tile) + int((1 << high) >= tile)
        grid = (triton.cdiv(size >> external_bits, block), batch)
        with torch.get_device_module(component.device).device(component.device):
            _apply_tiled_swap_inplace_kernel[grid](
                torch.view_as_real(component),
                size=size,
                low=low,
                high=high,
                tile=tile,
                block=block,
                words=component.element_size() // 8,
                num_warps=4,
            )
    return state


__all__ = ("apply_cx_inplace", "apply_swap_inplace")
