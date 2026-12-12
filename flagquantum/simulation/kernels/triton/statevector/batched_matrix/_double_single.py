"""Forward batched matrices using two binary32 words per real component."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .._forward_inputs import validate_matrix_inputs
from .._indexing import _basis_address, _group_base

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _two_sum(a: tl.tensor, b: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    high = a + b
    b_virtual = high - a
    low = (a - (high - b_virtual)) + (b - b_virtual)
    return high, low


@jit
def _add_product(
    high: tl.tensor,
    low: tl.tensor,
    a_high: tl.tensor,
    a_low: tl.tensor,
    b_high: tl.tensor,
    b_low: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    product = a_high * b_high
    residual = tl.fma(a_high, b_high, -product)
    residual = tl.fma(a_high, b_low, residual)
    residual = tl.fma(a_low, b_high, residual)
    residual = tl.fma(a_low, b_low, residual)
    total, correction = _two_sum(high, product)
    result_hi, result_lo = _two_sum(total, correction + (low + residual))
    return result_hi, result_lo


@jit
def _apply(
    state_hi: tl.tensor,
    state_lo: tl.tensor,
    matrix_hi: tl.tensor,
    matrix_lo: tl.tensor,
    output_hi: tl.tensor,
    output_lo: tl.tensor,
    size: tl.constexpr,
    first: tl.constexpr,
    second: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
    split: tl.constexpr,
) -> None:
    groups = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = groups < size // width
    base = batch * size + _group_base(groups, first, second, width)
    zero = tl.full((block,), 0, tl.float32)
    for row in tl.static_range(width):
        rh, rl, ih, il = zero, zero, zero, zero
        for col in tl.static_range(width):
            i = 2 * _basis_address(base, col, first, second, width)
            k = 2 * ((batch * width + row) * width + col)
            xr = tl.load(state_hi + i, valid, 0)
            xi = tl.load(state_hi + i + 1, valid, 0)
            mr = tl.load(matrix_hi + k)
            mi = tl.load(matrix_hi + k + 1)
            xrl, xil, mrl, mil = zero, zero, 0.0, 0.0
            if split:
                xrl = tl.load(state_lo + i, valid, 0)
                xil = tl.load(state_lo + i + 1, valid, 0)
                mrl = tl.load(matrix_lo + k)
                mil = tl.load(matrix_lo + k + 1)
            rh, rl = _add_product(rh, rl, mr, mrl, xr, xrl)
            rh, rl = _add_product(rh, rl, -mi, -mil, xi, xil)
            ih, il = _add_product(ih, il, mr, mrl, xi, xil)
            ih, il = _add_product(ih, il, mi, mil, xr, xrl)
        i = 2 * _basis_address(base, row, first, second, width)
        if split:
            tl.store(output_hi + i, rh, valid)
            tl.store(output_hi + i + 1, ih, valid)
            tl.store(output_lo + i, rl, valid)
            tl.store(output_lo + i + 1, il, valid)
        else:
            tl.store(output_hi + i, rh + rl, valid)
            tl.store(output_hi + i + 1, ih + il, valid)


def _launch(
    state: torch.Tensor,
    matrix: torch.Tensor,
    bits: tuple[int, ...],
    lower: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if len(bits) not in (1, 2):
        raise ValueError("expected one or two bit positions")
    size, batch = validate_matrix_inputs(state, matrix, bits)
    if lower is not None:
        state_lo, matrix_lo = lower
        validate_matrix_inputs(state_lo, matrix_lo, bits)
        if state_lo.shape != state.shape or state_lo.device != state.device:
            raise ValueError("Double-Single words must share shape and device")
    else:
        state_lo, matrix_lo = state, matrix
    out = torch.empty_like(state)
    out_lo = torch.empty_like(state) if lower is not None else None
    if batch:
        width, block = 1 << len(bits), 128
        with torch.get_device_module(state.device).device(state.device):
            _apply[(triton.cdiv(size // width, block), batch)](
                torch.view_as_real(state),
                torch.view_as_real(state_lo),
                torch.view_as_real(matrix),
                torch.view_as_real(matrix_lo),
                torch.view_as_real(out),
                torch.view_as_real(out_lo if out_lo is not None else out),
                size,
                bits[0],
                bits[1] if len(bits) == 2 else 0,
                width,
                block,
                lower is not None,
                enable_fp_fusion=False,
                num_warps=4,
            )
    return out, out_lo


def _split(
    state: tuple[torch.Tensor, torch.Tensor],
    matrix: tuple[torch.Tensor, torch.Tensor],
    bits: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    high, low = _launch(state[0], matrix[0], bits, (state[1], matrix[1]))
    assert low is not None
    return high, low


def apply_double_single_1q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    first: int,
) -> torch.Tensor:
    return _launch(state, matrix, (first,))[0]


def apply_double_single_2q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    first: int,
    second: int,
) -> torch.Tensor:
    return _launch(state, matrix, (first, second))[0]


def apply_double_single_split_1q(
    state: tuple[torch.Tensor, torch.Tensor],
    matrix: tuple[torch.Tensor, torch.Tensor],
    first: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _split(state, matrix, (first,))


def apply_double_single_split_2q(
    state: tuple[torch.Tensor, torch.Tensor],
    matrix: tuple[torch.Tensor, torch.Tensor],
    first: int,
    second: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _split(state, matrix, (first, second))
