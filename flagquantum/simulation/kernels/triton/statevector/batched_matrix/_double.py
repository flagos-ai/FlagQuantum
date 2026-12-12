"""Native FP64 products and mixed FP64 accumulations for batched matrices."""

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
def _apply(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    size: tl.constexpr,
    first: tl.constexpr,
    second: tl.constexpr,
    width: tl.constexpr,
    block: tl.constexpr,
) -> None:
    groups = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    batch = tl.program_id(1).to(tl.int64)
    valid = groups < size // width
    base = batch * size + _group_base(groups, first, second, width)
    for row in tl.static_range(width):
        real = tl.full((block,), 0, tl.float64)
        imag = tl.full((block,), 0, tl.float64)
        for col in tl.static_range(width):
            i = _basis_address(base, col, first, second, width)
            k = 2 * ((batch * width + row) * width + col)
            xr = tl.load(state + 2 * i, valid, 0)
            xi = tl.load(state + 2 * i + 1, valid, 0)
            mr = tl.load(matrix + k)
            mi = tl.load(matrix + k + 1)
            # Products use their component dtype. Widen each before summing.
            real = real + (mr * xr).to(tl.float64) - (mi * xi).to(tl.float64)
            imag = imag + (mr * xi).to(tl.float64) + (mi * xr).to(tl.float64)
        i = _basis_address(base, row, first, second, width)
        tl.store(output + 2 * i, real, valid)
        tl.store(output + 2 * i + 1, imag, valid)


def _launch(
    state: torch.Tensor,
    matrix: torch.Tensor,
    bits: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    if len(bits) not in (1, 2):
        raise ValueError("expected one or two bit positions")
    size, batch = validate_matrix_inputs(state, matrix, bits, dtype)
    if torch.version.cuda is None:
        raise ValueError("native FP64 accumulation requires an NVIDIA CUDA build")
    out = torch.empty_like(state)
    if batch:
        width, block = 1 << len(bits), 128
        with torch.get_device_module(state.device).device(state.device):
            _apply[(triton.cdiv(size // width, block), batch)](
                torch.view_as_real(state),
                torch.view_as_real(matrix),
                torch.view_as_real(out),
                size,
                bits[0],
                bits[1] if len(bits) == 2 else 0,
                width,
                block,
                enable_fp_fusion=False,
                num_warps=4,
            )
    return out


def apply_fp64_1q(
    state: torch.Tensor, matrix: torch.Tensor, first: int
) -> torch.Tensor:
    return _launch(state, matrix, (first,), torch.complex128)


def apply_fp64_2q(
    state: torch.Tensor, matrix: torch.Tensor, first: int, second: int
) -> torch.Tensor:
    return _launch(state, matrix, (first, second), torch.complex128)


def apply_fp64_accum_1q(
    state: torch.Tensor, matrix: torch.Tensor, first: int
) -> torch.Tensor:
    return _launch(state, matrix, (first,), torch.complex64)


def apply_fp64_accum_2q(
    state: torch.Tensor, matrix: torch.Tensor, first: int, second: int
) -> torch.Tensor:
    return _launch(state, matrix, (first, second), torch.complex64)
