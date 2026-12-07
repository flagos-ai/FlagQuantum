"""Forward dense operators with a separate matrix for each state row."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .._precision import require_fp32_kernel
from ._forward_inputs import validate_matrix_inputs
from ._indexing import _insert_zero_bit

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _apply_batched_matrix_1q_kernel(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    size: tl.constexpr,
    target_bit: tl.constexpr,
    block: tl.constexpr,
) -> None:
    pair = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = pair < size // 2

    # Insert a zero at the target bit; flipping it selects the paired amplitude.
    target_mask = 1 << target_bit
    index0 = batch * size + _insert_zero_bit(pair, target_bit)
    index1 = index0 + target_mask

    x0_real = tl.load(state + 2 * index0, valid, 0.0)
    x0_imag = tl.load(state + 2 * index0 + 1, valid, 0.0)
    x1_real = tl.load(state + 2 * index1, valid, 0.0)
    x1_imag = tl.load(state + 2 * index1 + 1, valid, 0.0)

    # Four row-major complex coefficients occupy eight float32 components.
    base = batch * 8
    u00_real = tl.load(matrix + base)
    u00_imag = tl.load(matrix + base + 1)
    u01_real = tl.load(matrix + base + 2)
    u01_imag = tl.load(matrix + base + 3)
    u10_real = tl.load(matrix + base + 4)
    u10_imag = tl.load(matrix + base + 5)
    u11_real = tl.load(matrix + base + 6)
    u11_imag = tl.load(matrix + base + 7)

    y0_real = (
        u00_real * x0_real
        - u00_imag * x0_imag
        + u01_real * x1_real
        - u01_imag * x1_imag
    )
    y0_imag = (
        u00_real * x0_imag
        + u00_imag * x0_real
        + u01_real * x1_imag
        + u01_imag * x1_real
    )
    y1_real = (
        u10_real * x0_real
        - u10_imag * x0_imag
        + u11_real * x1_real
        - u11_imag * x1_imag
    )
    y1_imag = (
        u10_real * x0_imag
        + u10_imag * x0_real
        + u11_real * x1_imag
        + u11_imag * x1_real
    )

    tl.store(output + 2 * index0, y0_real, valid)
    tl.store(output + 2 * index0 + 1, y0_imag, valid)
    tl.store(output + 2 * index1, y1_real, valid)
    tl.store(output + 2 * index1 + 1, y1_imag, valid)


def apply_1q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    target_bit: int,
) -> torch.Tensor:
    """Apply one 2x2 matrix per contiguous complex64 GPU state row.

    State has shape (B, N) and matrix has shape (B, 2, 2).
    Returns a newly allocated state. Bit 0 is the least significant bit.
    """
    size, batch = validate_matrix_inputs(state, matrix, (target_bit,))
    out = torch.empty_like(state)
    if batch == 0:
        return out

    block = 256
    grid = (triton.cdiv(size // 2, block), batch)
    with torch.get_device_module(state.device).device(state.device):
        _apply_batched_matrix_1q_kernel[grid](
            torch.view_as_real(state),
            torch.view_as_real(matrix),
            torch.view_as_real(out),
            size=size,
            target_bit=target_bit,
            block=block,
            num_warps=4,
        )
    return out


@jit
def _apply_batched_matrix_2q_kernel(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    size: tl.constexpr,
    first_target_bit: tl.constexpr,
    second_target_bit: tl.constexpr,
    block: tl.constexpr,
) -> None:
    group = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = group < size // 4

    # Insert zero bits from low to high to enumerate each disjoint group once.
    low_bit = min(first_target_bit, second_target_bit)
    high_bit = max(first_target_bit, second_target_bit)
    with_low_zero = _insert_zero_bit(group, low_bit)
    index00 = batch * size + _insert_zero_bit(with_low_zero, high_bit)

    # Matrix basis order is |first, second>: 00, 01, 10, 11.
    index01 = index00 + (1 << second_target_bit)
    index10 = index00 + (1 << first_target_bit)
    index11 = index10 + (1 << second_target_bit)
    x00_real = tl.load(state + 2 * index00, valid, 0.0)
    x00_imag = tl.load(state + 2 * index00 + 1, valid, 0.0)
    x01_real = tl.load(state + 2 * index01, valid, 0.0)
    x01_imag = tl.load(state + 2 * index01 + 1, valid, 0.0)
    x10_real = tl.load(state + 2 * index10, valid, 0.0)
    x10_imag = tl.load(state + 2 * index10 + 1, valid, 0.0)
    x11_real = tl.load(state + 2 * index11, valid, 0.0)
    x11_imag = tl.load(state + 2 * index11 + 1, valid, 0.0)

    values_real = (x00_real, x01_real, x10_real, x11_real)
    values_imag = (x00_imag, x01_imag, x10_imag, x11_imag)
    indices = (index00, index01, index10, index11)
    base = batch * 32

    # The full input group is loaded before stores, allowing exact state/output aliasing.
    for row in tl.static_range(4):
        result_real = tl.zeros((block,), dtype=tl.float32)
        result_imag = tl.zeros((block,), dtype=tl.float32)
        for column in tl.static_range(4):
            offset = base + 2 * (4 * row + column)
            coefficient_real = tl.load(matrix + offset)
            coefficient_imag = tl.load(matrix + offset + 1)
            result_real += (
                coefficient_real * values_real[column]
                - coefficient_imag * values_imag[column]
            )
            result_imag += (
                coefficient_real * values_imag[column]
                + coefficient_imag * values_real[column]
            )
        tl.store(output + 2 * indices[row], result_real, valid)
        tl.store(output + 2 * indices[row] + 1, result_imag, valid)


def apply_2q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    first_target_bit: int,
    second_target_bit: int,
) -> torch.Tensor:
    """Apply one 4x4 matrix per contiguous complex64 GPU state row.

    State has shape (B, N) and matrix has shape (B, 4, 4).
    Returns a newly allocated state. Bit 0 is the least significant bit. Matrix basis order is
    |first, second>, even when the first target bit has a lower index.
    """
    size, batch = validate_matrix_inputs(
        state, matrix, (first_target_bit, second_target_bit)
    )
    out = torch.empty_like(state)
    if batch == 0:
        return out

    block = 256
    grid = (triton.cdiv(size // 4, block), batch)
    with torch.get_device_module(state.device).device(state.device):
        _apply_batched_matrix_2q_kernel[grid](
            torch.view_as_real(state),
            torch.view_as_real(matrix),
            torch.view_as_real(out),
            size=size,
            first_target_bit=first_target_bit,
            second_target_bit=second_target_bit,
            block=block,
            num_warps=4,
        )
    return out


def apply(
    state: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_positions: tuple[int, ...],
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply one dense matrix per state row on one or two local bits.

    Bit zero is the least significant bit of the state. The tuple gives matrix
    basis order, most significant first. This forward kernel accepts contiguous
    CUDA complex64 operands and computes with FP32.
    """
    require_fp32_kernel(state, compute_dtype=compute_dtype)
    if len(bit_positions) == 1:
        return apply_1q(state, matrix, *bit_positions)
    if len(bit_positions) == 2:
        return apply_2q(state, matrix, *bit_positions)
    raise ValueError("expected one or two bit positions")


__all__ = ("apply", "apply_1q", "apply_2q")
