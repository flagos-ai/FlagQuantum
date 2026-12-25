"""Autograd-enabled fused complex batched matrix multiplication for CUDA."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Protocol

import torch
import triton
import triton.language as tl

from .._precision import require_complex_operands, require_fp32_kernel
from . import LayoutBMMRankError
from .complex_bmm_guarded import (
    _guarded_fp16x3_eligible,
    _launch_guarded_fp16x3_complex64,
)
from .complex_bmm_guarded import (
    _guarded_fp16x3_scratch_bytes as _guarded_fp16x3_scratch_bytes,
)
from .complex_bmm_outer_layout import (
    _interleaved_layout_product,
    _interleaved_layout_product_pair_fma,
    _interleaved_layout_product_pair_load_k8,
    _interleaved_layout_product_two_dot_k8,
    _interleaved_product,
    _layout_offset,
    _narrow_layout_product,
    _tall_narrow_layout_product,
)
from .complex_bmm_outer_layout import (
    _outer_layout_tile_plan as _outer_layout_tile_plan,
)
from .complex_bmm_outer_layout import (
    tn_matmul_outer_layout as tn_matmul_outer_layout,
)
from .complex_bmm_strassen import (
    _strassen_complex64_enabled,
    _strassen_complex128_enabled,
)
from .complex_bmm_strassen import (
    _strassen_complex128_two_level_enabled as _strassen_complex128_two_level_enabled,
)
from .complex_bmm_strassen import (
    _strassen_complex_product as _strassen_product,
)
from .complex_bmm_three_m import (
    _launch_three_m_complex64_splitk_tile,
    _launch_three_m_tf32x3_tile,
    _three_m_complex64_splitk_plan,
    _three_m_complex64_tile,
)
from .complex_bmm_three_m import (
    _three_m_launch_config as _three_m_launch_config,
)
from .complex_bmm_tiles import (
    _complex64_layout_tile,
    _complex128_layout_tile,
    _four_dot_complex128_tile,
    _four_dot_complex_product,
    _packed_complex_product,
    _packed_complex_tile,
    _split_dot_blocks,
    _split_dot_product,
    _three_m_complex128_tile,
    _wide_complex128_tile,
)


def _load_fp64_gluon_layout_product() -> Callable[..., object] | None:
    """Load the measured Gluon epilogue only on its verified Triton release."""
    if triton.__version__ != "3.7.1":
        return None
    try:
        from .complex_bmm_gluon import _fp64_8x64_k8_layout_product
    except ModuleNotFoundError as exc:
        if exc.name not in {
            "triton.experimental",
            "triton.experimental.gluon",
            "triton.experimental.gluon.language",
            "triton.experimental.gluon.language.nvidia",
            "triton.experimental.gluon.language.nvidia.ampere",
        }:
            raise
        return None
    return _fp64_8x64_k8_layout_product


_FP64_GLUON_LAYOUT_PRODUCT = _load_fp64_gluon_layout_product()


if TYPE_CHECKING:
    from .._jit import Kernel, jit
else:
    from triton import jit


class _BMMContext(Protocol):
    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]: ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None: ...


class _LayoutBMMContext(_BMMContext, Protocol):
    left_permutation: tuple[int, ...]
    right_permutation: tuple[int, ...]
    shapes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]


@jit
def _flattened_offset(
    index: tl.tensor,
    packed_layout: tl.constexpr,
) -> int | tl.tensor:
    offset = 0
    remaining = index
    if len(packed_layout) > 0:
        packed_axis: tl.constexpr = packed_layout[0]
        offset += (remaining % (packed_axis & 0xFFFFFFFF)) * (packed_axis >> 32)
        remaining = remaining // (packed_axis & 0xFFFFFFFF)
    if len(packed_layout) > 1:
        packed_axis_1: tl.constexpr = packed_layout[1]
        offset += (remaining % (packed_axis_1 & 0xFFFFFFFF)) * (packed_axis_1 >> 32)
        remaining = remaining // (packed_axis_1 & 0xFFFFFFFF)
    if len(packed_layout) > 2:
        packed_axis_2: tl.constexpr = packed_layout[2]
        offset += (remaining % (packed_axis_2 & 0xFFFFFFFF)) * (packed_axis_2 >> 32)
        remaining = remaining // (packed_axis_2 & 0xFFFFFFFF)
    if len(packed_layout) > 3:
        packed_axis_3: tl.constexpr = packed_layout[3]
        offset += (remaining % (packed_axis_3 & 0xFFFFFFFF)) * (packed_axis_3 >> 32)
        remaining = remaining // (packed_axis_3 & 0xFFFFFFFF)
    if len(packed_layout) > 4:
        packed_axis_4: tl.constexpr = packed_layout[4]
        offset += (remaining % (packed_axis_4 & 0xFFFFFFFF)) * (packed_axis_4 >> 32)
        remaining = remaining // (packed_axis_4 & 0xFFFFFFFF)
    if len(packed_layout) > 5:
        packed_axis_5: tl.constexpr = packed_layout[5]
        offset += (remaining % (packed_axis_5 & 0xFFFFFFFF)) * (packed_axis_5 >> 32)
        remaining = remaining // (packed_axis_5 & 0xFFFFFFFF)
    if len(packed_layout) > 6:
        packed_axis_6: tl.constexpr = packed_layout[6]
        offset += (remaining % (packed_axis_6 & 0xFFFFFFFF)) * (packed_axis_6 >> 32)
        remaining = remaining // (packed_axis_6 & 0xFFFFFFFF)
    if len(packed_layout) > 7:
        packed_axis_7: tl.constexpr = packed_layout[7]
        offset += (remaining % (packed_axis_7 & 0xFFFFFFFF)) * (packed_axis_7 >> 32)
    return offset


@jit
def _complex_layout_bmm_kernel(
    left_parts: tl.tensor,
    right_parts: tl.tensor,
    output_parts: tl.tensor,
    m_size: tl.constexpr,
    n_size: tl.constexpr,
    k_size: tl.constexpr,
    left_batch_strides: tl.constexpr,
    left_row_strides: tl.constexpr,
    left_reduction_strides: tl.constexpr,
    right_batch_strides: tl.constexpr,
    right_reduction_strides: tl.constexpr,
    right_column_strides: tl.constexpr,
    conjugate_left: tl.constexpr,
    conjugate_right: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
) -> None:
    batch = tl.program_id(2)
    rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
    columns = tl.program_id(1) * block_n + tl.arange(0, block_n)
    reduction = tl.arange(0, block_k)
    left_batch = _layout_offset(batch, left_batch_strides)
    right_batch = _layout_offset(batch, right_batch_strides)
    left_rows = _layout_offset(rows, left_row_strides)
    right_columns = _layout_offset(columns, right_column_strides)
    acc_dtype: tl.constexpr = left_parts.dtype.element_ty
    real = tl.zeros((block_m, block_n), dtype=acc_dtype)
    imag = tl.zeros((block_m, block_n), dtype=acc_dtype)
    for block_offset in range(tl.cdiv(k_size, block_k)):
        indices = block_offset * block_k + reduction
        left_reduction = _layout_offset(indices, left_reduction_strides)
        right_reduction = _layout_offset(indices, right_reduction_strides)
        left_offsets = left_batch + left_rows[:, None] + left_reduction[None, :]
        right_offsets = right_batch + right_reduction[:, None] + right_columns[None, :]
        left_mask = (rows[:, None] < m_size) & (indices[None, :] < k_size)
        right_mask = (indices[:, None] < k_size) & (columns[None, :] < n_size)
        ar = tl.load(left_parts + 2 * left_offsets, mask=left_mask, other=0.0)
        ai = tl.load(left_parts + 2 * left_offsets + 1, mask=left_mask, other=0.0)
        br = tl.load(right_parts + 2 * right_offsets, mask=right_mask, other=0.0)
        bi = tl.load(right_parts + 2 * right_offsets + 1, mask=right_mask, other=0.0)
        if conjugate_left:
            ai = -ai
        if conjugate_right:
            bi = -bi
        real += tl.dot(ar, br, allow_tf32=False, out_dtype=acc_dtype) - tl.dot(
            ai, bi, allow_tf32=False, out_dtype=acc_dtype
        )
        imag += tl.dot(ar, bi, allow_tf32=False, out_dtype=acc_dtype) + tl.dot(
            ai, br, allow_tf32=False, out_dtype=acc_dtype
        )
    output_offsets = batch * m_size * n_size + rows[:, None] * n_size + columns[None, :]
    output_mask = (rows[:, None] < m_size) & (columns[None, :] < n_size)
    tl.store(output_parts + 2 * output_offsets, real, mask=output_mask)
    tl.store(output_parts + 2 * output_offsets + 1, imag, mask=output_mask)


@jit
def _complex_bmm_kernel(
    left_parts: tl.tensor,
    right_parts: tl.tensor,
    output_parts: tl.tensor,
    m_size: tl.constexpr,
    n_size: tl.constexpr,
    k_size: tl.constexpr,
    left_batch_stride: tl.constexpr,
    left_row_stride: tl.constexpr,
    left_reduction_stride: tl.constexpr,
    right_batch_stride: tl.constexpr,
    right_reduction_stride: tl.constexpr,
    right_column_stride: tl.constexpr,
    conjugate_left: tl.constexpr,
    conjugate_right: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
) -> None:
    batch = tl.program_id(2)
    # Wide outer products can exceed the CUDA grid Y limit.
    if n_size > 65535 * block_n:
        row_tile = tl.program_id(0) // tl.cdiv(n_size, block_n)
        column_tile = tl.program_id(0) % tl.cdiv(n_size, block_n)
    else:
        row_tile = tl.program_id(0)
        column_tile = tl.program_id(1)
    rows = row_tile * block_m + tl.arange(0, block_m)
    columns = column_tile * block_n + tl.arange(0, block_n)
    reduction = tl.arange(0, block_k)
    left_base = batch * left_batch_stride
    right_base = batch * right_batch_stride
    acc_dtype: tl.constexpr = left_parts.dtype.element_ty
    real = tl.zeros((block_m, block_n), dtype=acc_dtype)
    imag = tl.zeros((block_m, block_n), dtype=acc_dtype)
    for offset in range(tl.cdiv(k_size, block_k)):
        indices = offset * block_k + reduction
        left_offsets = (
            left_base
            + rows[:, None] * left_row_stride
            + indices[None, :] * left_reduction_stride
        )
        right_offsets = (
            right_base
            + indices[:, None] * right_reduction_stride
            + columns[None, :] * right_column_stride
        )
        left_mask = (rows[:, None] < m_size) & (indices[None, :] < k_size)
        right_mask = (indices[:, None] < k_size) & (columns[None, :] < n_size)
        ar = tl.load(left_parts + 2 * left_offsets, mask=left_mask, other=0.0)
        ai = tl.load(left_parts + 2 * left_offsets + 1, mask=left_mask, other=0.0)
        br = tl.load(right_parts + 2 * right_offsets, mask=right_mask, other=0.0)
        bi = tl.load(right_parts + 2 * right_offsets + 1, mask=right_mask, other=0.0)
        if conjugate_left:
            ai = -ai
        if conjugate_right:
            bi = -bi
        real += tl.dot(ar, br, allow_tf32=False, out_dtype=acc_dtype) - tl.dot(
            ai, bi, allow_tf32=False, out_dtype=acc_dtype
        )
        imag += tl.dot(ar, bi, allow_tf32=False, out_dtype=acc_dtype) + tl.dot(
            ai, br, allow_tf32=False, out_dtype=acc_dtype
        )
    output_offsets = batch * m_size * n_size + rows[:, None] * n_size + columns[None, :]
    output_mask = (rows[:, None] < m_size) & (columns[None, :] < n_size)
    tl.store(output_parts + 2 * output_offsets, real, mask=output_mask)
    tl.store(output_parts + 2 * output_offsets + 1, imag, mask=output_mask)


def _launch(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    conjugate_left: bool = False,
    conjugate_right: bool = False,
) -> torch.Tensor:
    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("fused complex BMM requires rank-3 tensors")
    batch, rows, reduction = left.shape
    right_batch, right_reduction, columns = right.shape
    if batch != right_batch or reduction != right_reduction:
        raise ValueError("fused complex BMM dimensions do not align")
    if left.is_conj() or right.is_conj() or left.is_neg() or right.is_neg():
        raise ValueError("fused complex BMM expects physical, non-conjugate inputs")
    left_parts = torch.view_as_real(left)
    right_parts = torch.view_as_real(right)
    output_parts = torch.empty(
        batch, rows, columns, 2, dtype=left_parts.dtype, device=left.device
    )
    block_m = 16 if rows <= 16 else 32
    block_n = 16 if columns <= 16 else 32
    block_k = 16 if reduction <= 16 else 32
    grid = (triton.cdiv(rows, block_m), triton.cdiv(columns, block_n), batch)
    if grid[1] > 65535:
        grid = (grid[0] * grid[1], 1, batch)
    _complex_bmm_kernel[grid](
        left_parts,
        right_parts,
        output_parts,
        m_size=rows,
        n_size=columns,
        k_size=reduction,
        left_batch_stride=left.stride(0),
        left_row_stride=left.stride(1),
        left_reduction_stride=left.stride(2),
        right_batch_stride=right.stride(0),
        right_reduction_stride=right.stride(1),
        right_column_stride=right.stride(2),
        conjugate_left=conjugate_left,
        conjugate_right=conjugate_right,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=4,
        num_stages=3,
    )
    return torch.view_as_complex(output_parts)


def _launch_layout(
    left: torch.Tensor,
    right: torch.Tensor,
    left_permutation: tuple[int, ...],
    right_permutation: tuple[int, ...],
    batch_shape: tuple[int, ...],
    left_shape: tuple[int, ...],
    contracted_shape: tuple[int, ...],
    right_shape: tuple[int, ...],
    *,
    conjugate_left: bool = False,
    conjugate_right: bool = False,
) -> torch.Tensor:
    if max(map(len, (batch_shape, left_shape, contracted_shape, right_shape))) > 8:
        raise LayoutBMMRankError(
            "layout-aware fused BMM supports at most 8 axes per group"
        )
    batch_rank = len(batch_shape)
    left_rank = len(left_shape)
    contracted_rank = len(contracted_shape)
    ordered_left_strides = tuple(left.stride(axis) for axis in left_permutation)
    ordered_right_strides = tuple(right.stride(axis) for axis in right_permutation)
    left_batch_strides = ordered_left_strides[:batch_rank] or (0,)
    left_row_strides = ordered_left_strides[batch_rank : batch_rank + left_rank] or (0,)
    left_reduction_strides = ordered_left_strides[batch_rank + left_rank :] or (0,)
    right_batch_strides = ordered_right_strides[:batch_rank] or (0,)
    right_reduction_strides = ordered_right_strides[
        batch_rank : batch_rank + contracted_rank
    ] or (0,)
    right_column_strides = ordered_right_strides[batch_rank + contracted_rank :] or (0,)

    def packed_layout(
        shape: tuple[int, ...], strides: tuple[int, ...]
    ) -> tuple[int, ...]:
        return tuple(
            (int(stride) << 32) | int(dimension)
            for dimension, stride in reversed(
                tuple(zip(shape or (1,), strides, strict=True))
            )
        )

    batch = prod(batch_shape) or 1
    rows = prod(left_shape) or 1
    reduction = prod(contracted_shape) or 1
    columns = prod(right_shape) or 1
    output_parts = torch.empty(
        batch, rows, columns, 2, dtype=torch.float32, device=left.device
    )
    block_m = 16 if rows <= 16 else 32
    block_n = 16 if columns <= 16 else 32
    block_k = 16 if reduction <= 16 else 32
    grid = (triton.cdiv(rows, block_m), triton.cdiv(columns, block_n), batch)
    _complex_layout_bmm_kernel[grid](
        torch.view_as_real(left),
        torch.view_as_real(right),
        output_parts,
        m_size=rows,
        n_size=columns,
        k_size=reduction,
        left_batch_strides=packed_layout(batch_shape, left_batch_strides),
        left_row_strides=packed_layout(left_shape, left_row_strides),
        left_reduction_strides=packed_layout(contracted_shape, left_reduction_strides),
        right_batch_strides=packed_layout(batch_shape, right_batch_strides),
        right_reduction_strides=packed_layout(
            contracted_shape, right_reduction_strides
        ),
        right_column_strides=packed_layout(right_shape, right_column_strides),
        conjugate_left=conjugate_left,
        conjugate_right=conjugate_right,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=4,
        num_stages=3,
    )
    return torch.view_as_complex(output_parts)


class _FusedComplexLayoutBMM(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _LayoutBMMContext,
        left: torch.Tensor,
        right: torch.Tensor,
        left_permutation: tuple[int, ...],
        right_permutation: tuple[int, ...],
        shapes: tuple[
            tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
        ],
    ) -> torch.Tensor:
        ctx.save_for_backward(left, right)
        ctx.left_permutation = left_permutation
        ctx.right_permutation = right_permutation
        ctx.shapes = shapes
        return _launch_layout(left, right, left_permutation, right_permutation, *shapes)

    @staticmethod
    def backward(
        ctx: _LayoutBMMContext, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        left, right = ctx.saved_tensors
        batch_shape, left_shape, contracted_shape, right_shape = ctx.shapes
        batch_rank = len(batch_shape)
        gradient = gradient.reshape((*batch_shape, *left_shape, *right_shape))
        gradient_permutation = tuple(range(gradient.ndim))
        right_transpose_permutation = (
            *ctx.right_permutation[:batch_rank],
            *ctx.right_permutation[batch_rank + len(contracted_shape) :],
            *ctx.right_permutation[batch_rank : batch_rank + len(contracted_shape)],
        )
        left_transpose_permutation = (
            *ctx.left_permutation[:batch_rank],
            *ctx.left_permutation[batch_rank + len(left_shape) :],
            *ctx.left_permutation[batch_rank : batch_rank + len(left_shape)],
        )
        left_gradient = _launch_layout(
            gradient,
            right,
            gradient_permutation,
            right_transpose_permutation,
            batch_shape,
            left_shape,
            right_shape,
            contracted_shape,
            conjugate_right=True,
        )
        right_gradient = _launch_layout(
            left,
            gradient,
            left_transpose_permutation,
            gradient_permutation,
            batch_shape,
            contracted_shape,
            left_shape,
            right_shape,
            conjugate_left=True,
        )
        inverse_left = tuple(
            ctx.left_permutation.index(axis) for axis in range(left.ndim)
        )
        inverse_right = tuple(
            ctx.right_permutation.index(axis) for axis in range(right.ndim)
        )
        left_gradient = left_gradient.reshape(
            (*batch_shape, *left_shape, *contracted_shape)
        ).permute(inverse_left)
        right_gradient = right_gradient.reshape(
            (*batch_shape, *contracted_shape, *right_shape)
        ).permute(inverse_right)
        return left_gradient, right_gradient, None, None, None


def fused_complex_layout_bmm(
    left: torch.Tensor,
    right: torch.Tensor,
    left_permutation: tuple[int, ...],
    right_permutation: tuple[int, ...],
    shapes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> torch.Tensor:
    """BMM-lower high-rank tensors without materializing permuted inputs."""

    if (
        not left.is_cuda
        or left.dtype != torch.complex64
        or right.dtype != torch.complex64
    ):
        batch_shape, left_shape, contracted_shape, right_shape = shapes
        batch = prod(batch_shape) or 1
        rows = prod(left_shape) or 1
        reduction = prod(contracted_shape) or 1
        columns = prod(right_shape) or 1
        return torch.bmm(
            left.permute(left_permutation).reshape(batch, rows, reduction),
            right.permute(right_permutation).reshape(batch, reduction, columns),
        )
    apply: Callable[..., object] = _FusedComplexLayoutBMM.apply
    result = apply(left, right, left_permutation, right_permutation, shapes)
    if not isinstance(result, torch.Tensor):
        raise TypeError("Complex layout BMM autograd must return a tensor")
    return result


class _FusedComplexBMM(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: _BMMContext, left: torch.Tensor, right: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(left, right)
        return _launch(left, right)

    @staticmethod
    def backward(
        ctx: _BMMContext, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        left, right = ctx.saved_tensors
        left_gradient = _launch(
            gradient,
            right.transpose(-2, -1),
            conjugate_right=True,
        )
        right_gradient = _launch(
            left.transpose(-2, -1),
            gradient,
            conjugate_left=True,
        )
        return left_gradient, right_gradient


def fused_complex_bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return ``left @ right`` using one fused real/imag Triton kernel."""

    if (
        not left.is_cuda
        or left.dtype != torch.complex64
        or right.dtype != torch.complex64
    ):
        return torch.bmm(left, right)
    return _apply_fused_bmm(left, right)


def _apply_fused_bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    apply: Callable[[torch.Tensor, torch.Tensor], object] = _FusedComplexBMM.apply
    result = apply(left, right)
    if not isinstance(result, torch.Tensor):
        raise TypeError("Complex BMM autograd must return a tensor")
    return result


def matmul(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    compute_dtype: torch.dtype | None = None,
    accumulation_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Multiply two equally batched rank-three complex tensors.

    The CUDA complex64 route uses FP32 compute and accumulation. Other complex
    inputs use torch.bmm when the caller leaves both precision options unset.
    """
    require_complex_operands(left, right)
    require_fp32_kernel(left, compute_dtype=compute_dtype)
    require_fp32_kernel(left, compute_dtype=accumulation_dtype)
    if (
        left.ndim != 3
        or right.ndim != 3
        or left.shape[0] != right.shape[0]
        or left.shape[2] != right.shape[1]
    ):
        raise ValueError("expected [batch, m, k] and [batch, k, n] operands")
    if not left.numel() or not right.numel():
        if compute_dtype is not None or accumulation_dtype is not None:
            raise ValueError(
                "explicit compute precision requires nonempty BMM operands"
            )
        return torch.bmm(left, right)
    return fused_complex_bmm(left, right)


@jit(do_not_specialize=["rows", "cols", "reduction", "sa", "sk", "tk", "tb"])
def _narrow_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    sa: tl.tensor,
    sk: tl.tensor,
    tk: tl.tensor,
    tb: tl.tensor,
    block: tl.constexpr,
    fixed: tl.constexpr,
) -> None:
    # Flatten the output so a four-row gate does not waste a 16-row dot tile.
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < rows * cols
    row = index // cols
    col = index % cols
    real = tl.zeros((block,), lhs.dtype.element_ty)
    imag = tl.zeros((block,), lhs.dtype.element_ty)
    for k in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        ia = 2 * (row * sa + k * sk)
        ib = 2 * (k * tk + col * tb)
        ar = tl.load(lhs + ia, valid, 0.0)
        ai = tl.load(lhs + ia + 1, valid, 0.0)
        br = tl.load(rhs + ib, valid, 0.0)
        bi = tl.load(rhs + ib + 1, valid, 0.0)
        real += ar * br - ai * bi
        imag += ar * bi + ai * br
    tl.store(out + 2 * index, real, valid)
    tl.store(out + 2 * index + 1, imag, valid)


def _launch_three_m_complex_contiguous(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    cols: int,
    reduction: int,
) -> None:
    tile = _three_m_complex128_tile(rows, cols, reduction, left.dtype)
    if tile is None:
        tile = _three_m_complex64_tile(rows, cols, reduction, left.dtype)
    if tile is None:
        raise RuntimeError("three-product dispatch selected an unsupported tile")
    tm, tn, tk, num_warps, num_stages = tile
    _launch_three_m_tile(
        left,
        right,
        out,
        rows,
        cols,
        reduction,
        tm,
        tn,
        tk,
        num_warps,
        num_stages,
    )


def _launch_three_m_tile(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    cols: int,
    reduction: int,
    tm: int,
    tn: int,
    tk: int,
    num_warps: int,
    num_stages: int,
) -> None:
    tile = (tm, tn, tk, num_warps, num_stages)
    split_plan = _three_m_complex64_splitk_plan(rows, cols, reduction, left.dtype)
    if split_plan is not None:
        split_tile, split_k = split_plan
        split_tm, split_tn, split_tk, split_warps, split_stages = split_tile
        _launch_three_m_complex64_splitk_tile(
            left,
            right,
            out,
            rows,
            cols,
            reduction,
            split_tm,
            split_tn,
            split_tk,
            split_warps,
            split_stages,
            split_k,
        )
        return
    if _guarded_fp16x3_eligible(left, right, out, rows, cols, reduction, tile):
        _launch_guarded_fp16x3_complex64(left, right, out, rows, cols, reduction)
        return
    _launch_three_m_tf32x3_tile(
        left,
        right,
        out,
        rows,
        cols,
        reduction,
        tm,
        tn,
        tk,
        num_warps,
        num_stages,
    )


def _strassen_complex_product(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Evaluate one level of Strassen around the fused 3M kernel."""
    return _strassen_product(left, right, _launch_three_m_complex_contiguous)


def tn_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Specialize inference pairs while retaining BMM autograd."""
    batch, rows, k = left.shape
    cols = right.shape[2]
    if (
        batch == 1
        and right.shape[:2] == (1, k)
        and not (left.requires_grad or right.requires_grad)
        and not (left.is_conj() or left.is_neg() or right.is_conj() or right.is_neg())
        and left.is_cuda
        and left.device == right.device
        and left.is_contiguous()
        and right.is_contiguous()
        and left.dtype == right.dtype
        and (
            _strassen_complex128_enabled(
                batch,
                rows,
                cols,
                k,
                left.dtype,
                torch.get_device_module(left.device)
                .get_device_properties(left.device)
                .total_memory,
            )
            or _strassen_complex64_enabled(
                batch,
                rows,
                cols,
                k,
                left.dtype,
                torch.get_device_module(left.device)
                .get_device_properties(left.device)
                .total_memory,
            )
        )
        and max(left.untyped_storage().nbytes(), right.untyped_storage().nbytes())
        <= 2**33
    ):
        return _strassen_complex_product(left, right)
    # Keep 256 outputs per block on four-wide products, and use square
    # tiles for the wider reductions to limit register pressure.
    tile = min(rows, cols, 32)
    tm, tn = (min(rows, 64), min(cols, 64)) if tile == 4 else (tile, tile)
    tiled = (
        tile in (4, 8, 16, 32)
        and rows % tm == 0
        and cols % tn == 0
        and k in (4, 8, 16, 32)
    )
    three_m_tile = None
    if left.is_contiguous() and right.is_contiguous() and left.dtype == right.dtype:
        if left.dtype == torch.complex128:
            three_m_tile = _three_m_complex128_tile(rows, cols, k, left.dtype)
        elif left.dtype == torch.complex64:
            three_m_tile = _three_m_complex64_tile(rows, cols, k, left.dtype)
    splitk_plan = (
        _three_m_complex64_splitk_plan(rows, cols, k, left.dtype)
        if batch == 1
        and right.shape[:2] == (1, k)
        and left.is_contiguous()
        and right.is_contiguous()
        and left.dtype == right.dtype == torch.complex64
        and not (left.requires_grad or right.requires_grad)
        and not (left.is_conj() or left.is_neg() or right.is_conj() or right.is_neg())
        else None
    )
    four_dot_tile = (
        _four_dot_complex128_tile(rows, cols, k, left.dtype)
        if left.is_contiguous()
        and right.is_contiguous()
        and left.dtype == right.dtype
        and three_m_tile is None
        else None
    )
    packed_tile = (
        _packed_complex_tile(rows, cols, k, left.dtype)
        if left.is_contiguous()
        and right.is_contiguous()
        and left.dtype == right.dtype
        and three_m_tile is None
        and four_dot_tile is None
        else None
    )
    outputs = rows * cols
    packed = (
        three_m_tile is not None
        or four_dot_tile is not None
        or splitk_plan is not None
        or (
            packed_tile is not None
            and outputs >= (4096 if left.dtype == torch.complex128 else 2**18)
        )
    )
    # Tiny contractions otherwise execute four padded dot products.
    small = k in (1, 2, 4, 8, 16) and 0 < outputs < 2**18
    narrow = min(rows, cols) <= 8 and k in (2, 4, 8)
    outer = (
        k == 1
        and 0 < outputs <= 2**30
        and not (left.is_conj() or left.is_neg() or right.is_conj() or right.is_neg())
    )
    split_blocks = (
        _split_dot_blocks(rows, cols, k, left.dtype)
        if not (left.is_conj() or left.is_neg() or right.is_conj() or right.is_neg())
        else None
    )
    split = split_blocks is not None and not packed
    if (
        batch == 1
        and right.shape[:2] == (1, k)
        and (
            small
            or outer
            or split
            or (packed and outputs <= 2**30)
            or ((tiled or narrow) and 2**18 <= outputs <= 2**30)
        )
        and not (left.requires_grad or right.requires_grad)
        and left.is_cuda
        and left.device == right.device
        and left.dtype == right.dtype
        and left.dtype in (torch.complex64, torch.complex128)
        and max(left.untyped_storage().nbytes(), right.untyped_storage().nbytes())
        <= 2**33
    ):
        out = torch.empty((1, rows, cols), dtype=left.dtype, device=left.device)
        if splitk_plan is not None and three_m_tile is None:
            split_tile, split_k = splitk_plan
            tm, tn, tk, num_warps, num_stages = split_tile
            _launch_three_m_complex64_splitk_tile(
                left,
                right,
                out,
                rows,
                cols,
                k,
                tm,
                tn,
                tk,
                num_warps,
                num_stages,
                split_k,
            )
            return out
        if packed:
            if three_m_tile is not None:
                tm, tn, tk, num_warps, num_stages = three_m_tile
                _launch_three_m_tile(
                    left,
                    right,
                    out,
                    rows,
                    cols,
                    k,
                    tm,
                    tn,
                    tk,
                    num_warps,
                    num_stages,
                )
                return out
            if four_dot_tile is not None:
                tm, tn, tk, num_warps, num_stages, group_m = four_dot_tile
                _four_dot_complex_product[(outputs // (tm * tn),)](
                    torch.view_as_real(left),
                    torch.view_as_real(right),
                    torch.view_as_real(out),
                    rows,
                    cols,
                    k,
                    tm,
                    tn,
                    tk,
                    group_m,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                return out
            assert packed_tile is not None
            tm, tn, tk, num_warps, num_stages = packed_tile
            _packed_complex_product[(outputs // (tm * tn),)](
                torch.view_as_real(left),
                torch.view_as_real(right),
                torch.view_as_real(out),
                cols,
                k,
                tm,
                tn,
                tk,
                num_warps=num_warps,
                num_stages=num_stages,
            )
            return out
        if split:
            assert split_blocks is not None
            return _split_dot_product(left, right, out, split_blocks)
        args = (
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(out),
            rows,
            cols,
            k,
            left.stride(1),
            left.stride(2),
            right.stride(1),
            right.stride(2),
        )
        if small and rows * cols <= 256:
            block = max(32, triton.next_power_of_2(rows * cols))
            _narrow_product[(1,)](
                *args, block, 2 if k == 2 else 0, num_warps=block // 32
            )
        elif outer:
            # A single reduction step is a pure outer product.  One unrolled
            # 256-output block beats the padded BMM tile on wide operands.
            _narrow_product[(triton.cdiv(outputs, 256),)](
                *args, 256, 1, num_warps=8, num_stages=1
            )
        elif tiled:
            wide = _wide_complex128_tile(rows, cols, k, left.dtype)
            if wide is not None:
                wide_tm, wide_tn, num_warps, num_stages = wide
                _interleaved_product[(rows * cols // (wide_tm * wide_tn),)](
                    *args,
                    k,
                    (cols, *args[6:]),
                    wide_tm,
                    wide_tn,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            else:
                _interleaved_product[(rows * cols // (tm * tn),)](
                    *args,
                    k if k <= 8 else 0,
                    (cols, *args[6:]) if rows * cols >= 2**23 and k <= 8 else (),
                    tm,
                    tn,
                    num_warps=2 if tm * tn >= 1024 else 1,
                )
        else:
            _narrow_product[(triton.cdiv(rows * cols, 256),)](*args, 256, 0)
        return out
    if left.dtype == torch.complex128:
        require_complex_operands(left, right)
        if not left.is_cuda:
            raise ValueError("Triton TN requires CUDA")
        return _apply_fused_bmm(left, right)
    return matmul(
        left, right, compute_dtype=torch.float32, accumulation_dtype=torch.float32
    )


def _interleaved_layout_product_for_dispatch(
    dtype: torch.dtype,
    tile_m: int,
    tile_n: int,
    reduction: int,
) -> Kernel:
    """Select the measured direct-layout product for an exact dispatch tile."""
    if dtype == torch.complex64:
        if tile_m == 8 and tile_n == 32 and reduction == 8:
            return _interleaved_layout_product_pair_fma
        return _interleaved_layout_product
    if dtype == torch.complex128:
        if (
            tile_m == 8
            and tile_n == 64
            and reduction == 8
            and _FP64_GLUON_LAYOUT_PRODUCT is not None
        ):
            return _FP64_GLUON_LAYOUT_PRODUCT
        return _interleaved_layout_product
    raise ValueError(f"unsupported interleaved layout dtype: {dtype}")


def _layout_product_num_warps(product: Callable[..., object], measured: int) -> int:
    """Return the launch warp count required by the selected layout product."""
    if product is _FP64_GLUON_LAYOUT_PRODUCT and _FP64_GLUON_LAYOUT_PRODUCT is not None:
        return 4
    return measured


@dataclass(frozen=True)
class _InterleavedLayoutProductLaunchPlan:
    product: Callable[..., object]
    tile_m: int
    tile_n: int
    grid: int
    num_warps: int


def _interleaved_layout_product_launch_plan(
    dtype: torch.dtype,
    rows: int,
    columns: int,
    reduction: int,
    tile_m: int,
    tile_n: int,
    measured_warps: int,
) -> _InterleavedLayoutProductLaunchPlan:
    """Select a measured FP64 K=8 kernel and its matching physical tile."""
    measured_square_tile = (
        dtype == torch.complex128
        and columns == 32
        and reduction == 8
        and tile_m == 32
        and tile_n == 32
    )
    if measured_square_tile and rows == 2**19:
        return _InterleavedLayoutProductLaunchPlan(
            product=_interleaved_layout_product_pair_load_k8,
            tile_m=32,
            tile_n=32,
            grid=rows * columns // (32 * 32),
            num_warps=1,
        )
    if measured_square_tile and rows == 2**17:
        tile_m, tile_n = 16, 32
        return _InterleavedLayoutProductLaunchPlan(
            product=_interleaved_layout_product_two_dot_k8,
            tile_m=tile_m,
            tile_n=tile_n,
            grid=rows * columns // (tile_m * tile_n),
            num_warps=1,
        )
    product = _interleaved_layout_product_for_dispatch(
        dtype,
        tile_m,
        tile_n,
        reduction,
    )
    return _InterleavedLayoutProductLaunchPlan(
        product=product,
        tile_m=tile_m,
        tile_n=tile_n,
        grid=rows * columns // (tile_m * tile_n),
        num_warps=_layout_product_num_warps(product, measured_warps),
    )


def tn_matmul_layout(
    left: torch.Tensor,
    right: torch.Tensor,
    layout: tuple[
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, int, int],
        tuple[int, ...],
        tuple[int, ...],
        tuple[
            tuple[int, ...],
            tuple[int, ...],
            tuple[int, ...],
            tuple[int, ...],
        ],
    ],
    descriptors: tuple[tuple[int, ...], ...],
) -> torch.Tensor | None:
    """Contract a wide short pair without materializing transposed operands."""
    _, _, (batch, rows, columns), output_shape, output_order, groups = layout
    reduction = prod(groups[2])
    outputs = rows * columns
    tile = min(rows, columns, 32)
    tm, tn = (min(rows, 64), min(columns, 64)) if tile == 4 else (tile, tile)
    tiled = (
        batch == 1
        and tile in (4, 8, 16, 32)
        and rows % tm == 0
        and columns % tn == 0
        and reduction in (4, 8, 16, 32)
    )
    narrow = outputs <= 256 or max(rows, columns) <= 8
    tall_narrow = columns <= 8 and rows >= 128 and reduction >= 256 and outputs <= 2**18
    eligible = (
        batch == 1
        and (narrow or tall_narrow or (tiled and 2**18 <= outputs <= 2**30))
        and not (left.requires_grad or right.requires_grad)
        and left.is_cuda
        and left.device == right.device
        and left.dtype == right.dtype
        and left.dtype in (torch.complex64, torch.complex128)
        and max(left.untyped_storage().nbytes(), right.untyped_storage().nbytes())
        <= 2**33
    )
    if not eligible:
        return None
    (
        left_row_layout,
        left_reduction_layout,
        right_reduction_layout,
        right_column_layout,
    ) = descriptors
    out = torch.empty((1, rows, columns), dtype=left.dtype, device=left.device)
    if tall_narrow:
        _tall_narrow_layout_product[(triton.cdiv(rows, 8), columns)](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(out),
            rows,
            columns,
            reduction,
            left_row_layout,
            left_reduction_layout,
            right_reduction_layout,
            right_column_layout,
            8,
            64,
            num_warps=4,
        )
        return out.reshape(output_shape).permute(output_order)
    if narrow:
        block = max(32, triton.next_power_of_2(outputs))
        _narrow_layout_product[(triton.cdiv(outputs, block),)](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(out),
            rows,
            columns,
            reduction,
            left_row_layout,
            left_reduction_layout,
            right_reduction_layout,
            right_column_layout,
            block,
            2 if reduction == 2 else 0,
            num_warps=block // 32,
        )
        return out.reshape(output_shape).permute(output_order)
    if not tiled:
        block_m = 32 if rows > 16 else 16
        block_n = 16 if columns <= 16 else 32
        block_k = 32 if reduction > 16 else 16
        _complex_layout_bmm_kernel[
            (
                triton.cdiv(rows, block_m),
                triton.cdiv(columns, block_n),
                1,
            )
        ](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(out),
            m_size=rows,
            n_size=columns,
            k_size=reduction,
            left_batch_strides=(),
            left_row_strides=left_row_layout,
            left_reduction_strides=left_reduction_layout,
            right_batch_strides=(),
            right_reduction_strides=right_reduction_layout,
            right_column_strides=right_column_layout,
            conjugate_left=False,
            conjugate_right=False,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=4,
            num_stages=3,
        )
        return out.reshape(output_shape).permute(output_order)
    layout_tile = _complex128_layout_tile(
        rows,
        columns,
        reduction,
        left.dtype,
        right_column_layout,
    )
    wide = _wide_complex128_tile(rows, columns, reduction, left.dtype)
    if layout_tile is not None:
        tile_m, tile_n, num_warps = layout_tile
        launch_plan = _interleaved_layout_product_launch_plan(
            left.dtype,
            rows,
            columns,
            reduction,
            tile_m,
            tile_n,
            num_warps,
        )
        launch_plan.product[(launch_plan.grid,)](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(out),
            columns,
            reduction,
            left_row_layout,
            left_reduction_layout,
            right_reduction_layout,
            right_column_layout,
            reduction,
            launch_plan.tile_m,
            launch_plan.tile_n,
            num_warps=launch_plan.num_warps,
        )
    elif wide is not None:
        wide_tm, wide_tn, num_warps, num_stages = wide
        launch_plan = _interleaved_layout_product_launch_plan(
            left.dtype,
            rows,
            columns,
            reduction,
            wide_tm,
            wide_tn,
            num_warps,
        )
        launch_plan.product[(launch_plan.grid,)](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(out),
            columns,
            reduction,
            left_row_layout,
            left_reduction_layout,
            right_reduction_layout,
            right_column_layout,
            reduction,
            launch_plan.tile_m,
            launch_plan.tile_n,
            num_warps=launch_plan.num_warps,
            num_stages=num_stages,
        )
    else:
        strip_tile = _complex64_layout_tile(rows, columns, reduction, left.dtype)
        if strip_tile is not None:
            tm, tn, strip_warps = strip_tile
        else:
            strip_warps = 2 if tm * tn >= 1024 else 1
        launch_plan = _interleaved_layout_product_launch_plan(
            left.dtype,
            rows,
            columns,
            reduction,
            tm,
            tn,
            strip_warps,
        )
        launch_plan.product[(launch_plan.grid,)](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(out),
            columns,
            reduction,
            left_row_layout,
            left_reduction_layout,
            right_reduction_layout,
            right_column_layout,
            reduction if reduction <= 8 else 0,
            launch_plan.tile_m,
            launch_plan.tile_n,
            num_warps=launch_plan.num_warps,
        )
    return out.reshape(output_shape).permute(output_order)


def matmul_layout(
    left: torch.Tensor,
    right: torch.Tensor,
    left_permutation: tuple[int, ...],
    right_permutation: tuple[int, ...],
    shapes: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]],
    *,
    compute_dtype: torch.dtype | None = None,
    accumulation_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Multiply explicitly grouped complex operands and return batched matrices.

    The four shape groups describe batch, row, contracted, and column axes.
    Permutations define their order in the original buffers. Precision choices
    follow the same contract as `matmul`.
    """
    require_complex_operands(left, right)
    require_fp32_kernel(left, compute_dtype=compute_dtype)
    require_fp32_kernel(left, compute_dtype=accumulation_dtype)
    batch, rows, reduction, columns = shapes
    for operand, permutation, expected in (
        (left, left_permutation, (*batch, *rows, *reduction)),
        (right, right_permutation, (*batch, *reduction, *columns)),
    ):
        if sorted(permutation) != list(range(operand.ndim)):
            raise ValueError("layout BMM permutation must contain every operand axis")
        if tuple(operand.shape[axis] for axis in permutation) != expected:
            raise ValueError(
                "layout BMM axis groups do not match the permuted operands"
            )
    if not left.numel() or not right.numel():
        raise ValueError("layout BMM requires nonempty operands")
    return fused_complex_layout_bmm(
        left, right, left_permutation, right_permutation, shapes
    )


__all__ = ["fused_complex_bmm", "fused_complex_layout_bmm", "matmul", "matmul_layout"]
