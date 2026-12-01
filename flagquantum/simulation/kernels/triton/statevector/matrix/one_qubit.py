"""Apply a row-major 2x2 matrix to pairs of complex64 amplitudes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .._indexing import _insert_zero_bit
from .._validation import validate_matrix_inputs

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def apply_matrix_1q_kernel(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    size: tl.constexpr,
    target_bit: tl.constexpr,
    matrix_batched: tl.constexpr,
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
    base = batch * 8 if matrix_batched else 0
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


def apply_matrix_1q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    target_bit: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a 2x2 matrix to a contiguous complex64 state on an accelerator.

    ``state`` has shape (N,) or (B, N), with N a power of two. ``matrix``
    has shape (2, 2) for a shared matrix or (B, 2, 2) for per-sample matrices
    (B=1 for an unbatched state). Bit 0 is the least significant index bit.
    ``out`` must match state; pass ``out=state`` for an in-place update.
    Autograd is not supported.
    """
    size, batch = validate_matrix_inputs(state, matrix, (target_bit,), out)
    if out is None:
        out = torch.empty_like(state)
    if batch == 0:
        return out

    block = 256
    grid = (triton.cdiv(size // 2, block), batch)
    with torch.get_device_module(state.device).device(state.device):
        apply_matrix_1q_kernel[grid](
            torch.view_as_real(state),
            torch.view_as_real(matrix),
            torch.view_as_real(out),
            size=size,
            target_bit=target_bit,
            matrix_batched=matrix.ndim == 3,
            block=block,
            num_warps=4,
        )
    return out


__all__ = ["apply_matrix_1q"]
