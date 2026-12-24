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

if TYPE_CHECKING:
    from .._jit import jit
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
def _layout_offset(
    index: tl.tensor,
    packed_layout: tl.constexpr,
) -> int | tl.tensor:
    """Decode a grouped tensor position without materializing a permutation."""
    offset = 0
    remaining = index
    for axis_index in tl.static_range(len(packed_layout)):
        packed_axis = packed_layout[axis_index]
        dimension = packed_axis & 0xFFFFFFFF
        offset += (remaining % dimension) * (packed_axis >> 32)
        remaining = remaining // dimension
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


@jit(do_not_specialize=["outputs"])
def _narrow_outer_layout_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    cols: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    outputs,
    output_layout: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Write an outer product directly in its consumer's physical layout."""
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < outputs
    target = _layout_offset(index, output_layout)
    row = index // cols
    col = index - row * cols
    ia = 2 * (row * row_stride)
    ib = 2 * (col * col_stride)
    ar = tl.load(lhs + ia, valid, 0.0)
    ai = tl.load(lhs + ia + 1, valid, 0.0)
    br = tl.load(rhs + ib, valid, 0.0)
    bi = tl.load(rhs + ib + 1, valid, 0.0)
    tl.store(out + 2 * target, ar * br - ai * bi, valid)
    tl.store(out + 2 * target + 1, ar * bi + ai * br, valid)


@jit(do_not_specialize=["outputs"])
def _narrow_outer_layout_tiled_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    cols: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    outputs,
    inverse_layout: tl.constexpr,
    row_logical_layout: tl.constexpr,
    col_logical_layout: tl.constexpr,
    row_physical_layout: tl.constexpr,
    col_physical_layout: tl.constexpr,
    tile_rows: tl.constexpr,
    tile_cols: tl.constexpr,
) -> None:
    """Reuse inputs across a 2D physical-order tile with contiguous stores."""
    tile_outputs: tl.constexpr = tile_rows * tile_cols
    base_physical = tl.program_id(0) * tile_outputs
    base_logical = _layout_offset(base_physical, inverse_layout)
    base_row = base_logical // cols
    base_col = base_logical - base_row * cols

    row_local = tl.arange(0, tile_rows)
    col_local = tl.arange(0, tile_cols)
    rows = base_row + _layout_offset(row_local, row_logical_layout)
    columns = base_col + _layout_offset(col_local, col_logical_layout)

    left_offsets = 2 * (rows * row_stride)
    right_offsets = 2 * (columns * col_stride)
    ar = tl.load(lhs + left_offsets)
    ai = tl.load(lhs + left_offsets + 1)
    br = tl.load(rhs + right_offsets)
    bi = tl.load(rhs + right_offsets + 1)

    real = ar[:, None] * br[None, :] - ai[:, None] * bi[None, :]
    imag = ar[:, None] * bi[None, :] + ai[:, None] * br[None, :]
    row_physical = _layout_offset(row_local, row_physical_layout)
    col_physical = _layout_offset(col_local, col_physical_layout)
    target = base_physical + row_physical[:, None] + col_physical[None, :]
    tl.store(out + 2 * target, real)
    tl.store(out + 2 * target + 1, imag)


@dataclass(frozen=True)
class _OuterLayoutTilePlan:
    inverse_layout: tuple[int, ...]
    row_logical_layout: tuple[int, ...]
    col_logical_layout: tuple[int, ...]
    row_physical_layout: tuple[int, ...]
    col_physical_layout: tuple[int, ...]
    tile_rows: int
    tile_cols: int


def _compact_layout_offset(bit_positions: list[int]) -> tuple[int, ...]:
    """Encode sequential source bits that map to the supplied target bits."""
    if not bit_positions:
        return ()
    entries: list[int] = []
    start = bit_positions[0]
    dimension = 1
    previous = start - 1
    for bit in bit_positions:
        if dimension > 1 and bit != previous + 1:
            entries.append(((1 << start) << 32) | dimension)
            start = bit
            dimension = 1
        dimension *= 2
        previous = bit
    entries.append(((1 << start) << 32) | dimension)
    return tuple(entries)


def _outer_layout_tile_plan(
    packed_layout: tuple[int, ...],
    outputs: int,
    cols: int,
) -> _OuterLayoutTilePlan | None:
    """Build a physical-order tile plan for a compact power-of-two layout."""
    if (
        outputs <= 0
        or outputs & (outputs - 1)
        or cols <= 0
        or cols & (cols - 1)
        or cols > outputs
    ):
        return None
    total_bits = outputs.bit_length() - 1
    cols_bits = cols.bit_length() - 1
    logical_to_physical: dict[int, int] = {}
    used_physical: set[int] = set()
    logical_base = 0
    for packed_axis in packed_layout:
        dimension = packed_axis & 0xFFFFFFFF
        stride = packed_axis >> 32
        if (
            dimension <= 0
            or dimension & (dimension - 1)
            or stride <= 0
            or stride & (stride - 1)
        ):
            return None
        bits = dimension.bit_length() - 1
        physical_base = stride.bit_length() - 1
        for bit in range(bits):
            logical = logical_base + bit
            physical = physical_base + bit
            if (
                logical >= total_bits
                or physical >= total_bits
                or physical in used_physical
            ):
                return None
            logical_to_physical[logical] = physical
            used_physical.add(physical)
        logical_base += bits
    if (
        logical_base != total_bits
        or len(used_physical) != total_bits
        or len(logical_to_physical) != total_bits
    ):
        return None
    physical_to_logical = [0] * total_bits
    for logical, physical in logical_to_physical.items():
        physical_to_logical[physical] = logical

    inverse_entries: list[int] = []
    physical = 0
    while physical < total_bits:
        start = physical_to_logical[physical]
        dimension = 1
        previous = start - 1
        while (
            physical < total_bits
            and physical_to_logical[physical] == previous + 1
        ):
            previous = physical_to_logical[physical]
            dimension *= 2
            physical += 1
        inverse_entries.append(((1 << start) << 32) | dimension)
    inverse_layout = tuple(inverse_entries)

    best: _OuterLayoutTilePlan | None = None
    # One 4x256 tile measured fastest for the large W12 outer products while
    # staying register-light for both complex64 and complex128.
    for block_log in range(1, min(total_bits, 10) + 1):
        low_col_physical = [
            bit for bit in range(block_log) if physical_to_logical[bit] < cols_bits
        ]
        low_row_physical = [
            bit for bit in range(block_log) if physical_to_logical[bit] >= cols_bits
        ]
        col_bits = len(low_col_physical)
        if (
            low_col_physical != list(range(col_bits))
            or low_row_physical != list(range(col_bits, block_log))
        ):
            break
        row_logical_bits = [
            physical_to_logical[bit] - cols_bits for bit in low_row_physical
        ]
        col_logical_bits = [physical_to_logical[bit] for bit in low_col_physical]
        best = _OuterLayoutTilePlan(
            inverse_layout=inverse_layout,
            row_logical_layout=_compact_layout_offset(row_logical_bits),
            col_logical_layout=_compact_layout_offset(col_logical_bits),
            row_physical_layout=_compact_layout_offset(low_row_physical),
            col_physical_layout=_compact_layout_offset(low_col_physical),
            tile_rows=1 << len(low_row_physical),
            tile_cols=1 << len(low_col_physical),
        )
    return best


@jit(do_not_specialize=["rows", "cols", "reduction"])
def _narrow_layout_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    left_row_layout: tl.constexpr,
    left_reduction_layout: tl.constexpr,
    right_reduction_layout: tl.constexpr,
    right_column_layout: tl.constexpr,
    block: tl.constexpr,
    fixed: tl.constexpr,
) -> None:
    """Multiply a narrow product whose operands require axis permutations."""
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < rows * cols
    row = index // cols
    col = index % cols
    zero_offsets = tl.zeros((block,), dtype=tl.int32)
    row_offsets = zero_offsets + _layout_offset(row, left_row_layout)
    col_offsets = zero_offsets + _layout_offset(col, right_column_layout)
    real = tl.zeros((block,), lhs.dtype.element_ty)
    imag = tl.zeros((block,), lhs.dtype.element_ty)
    for k in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        left_offsets = row_offsets + _layout_offset(k, left_reduction_layout)
        right_offsets = _layout_offset(k, right_reduction_layout) + col_offsets
        ar = tl.load(lhs + 2 * left_offsets, valid, 0.0)
        ai = tl.load(lhs + 2 * left_offsets + 1, valid, 0.0)
        br = tl.load(rhs + 2 * right_offsets, valid, 0.0)
        bi = tl.load(rhs + 2 * right_offsets + 1, valid, 0.0)
        real += ar * br - ai * bi
        imag += ar * bi + ai * br
    tl.store(out + 2 * index, real, valid)
    tl.store(out + 2 * index + 1, imag, valid)


@jit(do_not_specialize=["rows", "cols", "reduction"])
def _tall_narrow_layout_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    left_row_layout: tl.constexpr,
    left_reduction_layout: tl.constexpr,
    right_reduction_layout: tl.constexpr,
    right_column_layout: tl.constexpr,
    tm: tl.constexpr,
    tk: tl.constexpr,
) -> None:
    """Contract a tall GEMV-like product without padded dot tiles."""
    row = tl.program_id(0) * tm + tl.arange(0, tm)
    col = tl.program_id(1)
    row_offsets = _layout_offset(row, left_row_layout)
    col_offset = _layout_offset(col, right_column_layout)
    k = tl.arange(0, tk)
    real = tl.zeros((tk, tm), lhs.dtype.element_ty)
    imag = tl.zeros((tk, tm), lhs.dtype.element_ty)
    for step in range(tl.cdiv(reduction, tk)):
        k_indices = step * tk + k
        left_k = _layout_offset(k_indices, left_reduction_layout)
        right_k = _layout_offset(k_indices, right_reduction_layout) + col_offset
        left_offsets = left_k[:, None] + row_offsets[None, :]
        k_valid = k_indices < reduction
        ar = tl.load(
            lhs + 2 * left_offsets,
            mask=k_valid[:, None],
            other=0.0,
        )
        ai = tl.load(
            lhs + 2 * left_offsets + 1,
            mask=k_valid[:, None],
            other=0.0,
        )
        br = tl.load(rhs + 2 * right_k, mask=k_valid, other=0.0)
        bi = tl.load(rhs + 2 * right_k + 1, mask=k_valid, other=0.0)
        real += ar * br[:, None] - ai * bi[:, None]
        imag += ar * bi[:, None] + ai * br[:, None]
    real = tl.sum(real, axis=0)
    imag = tl.sum(imag, axis=0)
    output_offsets = row * cols + col
    valid = row < rows
    tl.store(out + 2 * output_offsets, real, mask=valid)
    tl.store(out + 2 * output_offsets + 1, imag, mask=valid)


@jit(do_not_specialize=["rows", "cols", "reduction", "sa", "sk", "tk", "tb"])
def _interleaved_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    sa: tl.tensor,
    sk: tl.tensor,
    tk: tl.tensor,
    tb: tl.tensor,
    fixed: tl.constexpr,
    layout: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
) -> None:
    # For bandwidth-bound large products keep static address arithmetic.
    if len(layout) > 0:
        cols = layout[0]
        sa = layout[1]
        sk = layout[2]
        tk = layout[3]
        tb = layout[4]
    # Caller requires complete tiles. Each program writes contiguous float
    # pairs rather than two independent stride-two real and imaginary stores.
    pid = tl.program_id(0)
    m = pid // (cols // tn) * tm + tl.arange(0, tm)
    start = pid % (cols // tn) * tn
    n = start + tl.arange(0, tn)
    real = tl.zeros((tm, tn), a.dtype.element_ty)
    imag = tl.zeros((tm, tn), a.dtype.element_ty)
    for i in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        ar = tl.load(a + 2 * (m * sa + i * sk))
        ai = tl.load(a + 2 * (m * sa + i * sk) + 1)
        br = tl.load(b + 2 * (i * tk + n * tb))
        bi = tl.load(b + 2 * (i * tk + n * tb) + 1)
        real += ar[:, None] * br[None, :] - ai[:, None] * bi[None, :]
        imag += ar[:, None] * bi[None, :] + ai[:, None] * br[None, :]
    idx = m[:, None] * (2 * cols) + (start * 2 + tl.arange(0, 2 * tn))[None, :]
    tl.store(out + idx, tl.reshape(tl.join(real, imag), (tm, tn * 2)))


@jit
def _interleaved_layout_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    left_row_layout: tl.constexpr,
    left_reduction_layout: tl.constexpr,
    right_reduction_layout: tl.constexpr,
    right_column_layout: tl.constexpr,
    fixed: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
) -> None:
    """Contract a wide short product directly from grouped strided operands."""
    pid = tl.program_id(0)
    m = pid // (cols // tn) * tm + tl.arange(0, tm)
    start = pid % (cols // tn) * tn
    n = start + tl.arange(0, tn)
    m_offsets = _layout_offset(m, left_row_layout)
    n_offsets = _layout_offset(n, right_column_layout)
    real = tl.zeros((tm, tn), a.dtype.element_ty)
    imag = tl.zeros((tm, tn), a.dtype.element_ty)
    for i in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        left_k = _layout_offset(i, left_reduction_layout)
        right_k = _layout_offset(i, right_reduction_layout)
        left_offsets = m_offsets[:, None] + left_k
        right_offsets = right_k + n_offsets[None, :]
        ar = tl.load(a + 2 * left_offsets)
        ai = tl.load(a + 2 * left_offsets + 1)
        br = tl.load(b + 2 * right_offsets)
        bi = tl.load(b + 2 * right_offsets + 1)
        real += ar * br - ai * bi
        imag += ar * bi + ai * br
    idx = m[:, None] * (2 * cols) + (start * 2 + tl.arange(0, 2 * tn))[None, :]
    tl.store(out + idx, tl.reshape(tl.join(real, imag), (tm, tn * 2)))


_SPLIT_DOT_BLOCK_K = 512
_SPLIT_DOT_MAX_BLOCKS = 128
_SPLIT_DOT_MAX_OUTPUTS = 1024
_SPLIT_DOT_MAX_WORK = 2**19


@jit(do_not_specialize=["cols", "reduction", "sa", "sk", "tk", "tb"])
def _split_dot_partial(
    lhs: tl.tensor,
    rhs: tl.tensor,
    partial: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    sa: tl.tensor,
    sk: tl.tensor,
    tk: tl.tensor,
    tb: tl.tensor,
    block_k: tl.constexpr,
) -> None:
    """Reduce distributed blocks of a narrow complex dot product."""
    output = tl.program_id(0)
    block = tl.program_id(1)
    num_blocks = tl.num_programs(1)
    row = output // cols
    col = output % cols
    offsets = tl.arange(0, block_k)
    real = tl.zeros((block_k,), dtype=lhs.dtype.element_ty)
    imag = tl.zeros((block_k,), dtype=lhs.dtype.element_ty)
    for reduction_block in range(block, tl.cdiv(reduction, block_k), num_blocks):
        indices = reduction_block * block_k + offsets
        valid = indices < reduction
        left = 2 * (row * sa + indices * sk)
        right = 2 * (indices * tk + col * tb)
        ar = tl.load(lhs + left, mask=valid, other=0.0)
        ai = tl.load(lhs + left + 1, mask=valid, other=0.0)
        br = tl.load(rhs + right, mask=valid, other=0.0)
        bi = tl.load(rhs + right + 1, mask=valid, other=0.0)
        real += ar * br - ai * bi
        imag += ar * bi + ai * br
    partial_index = output * num_blocks + block
    tl.store(partial + 2 * partial_index, tl.sum(real, axis=0))
    tl.store(partial + 2 * partial_index + 1, tl.sum(imag, axis=0))


@jit(do_not_specialize=["num_blocks"])
def _split_dot_final(
    partial: tl.tensor,
    out: tl.tensor,
    num_blocks: tl.tensor,
    block_n: tl.constexpr,
) -> None:
    """Sum split-dot partials in a deterministic block order."""
    output = tl.program_id(0)
    offsets = tl.arange(0, block_n)
    valid = offsets < num_blocks
    base = output * num_blocks
    real = tl.load(partial + 2 * (base + offsets), mask=valid, other=0.0)
    imag = tl.load(partial + 2 * (base + offsets) + 1, mask=valid, other=0.0)
    tl.store(out + 2 * output, tl.sum(real, axis=0))
    tl.store(out + 2 * output + 1, tl.sum(imag, axis=0))


def _split_dot_blocks(
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
) -> int | None:
    """Select split-dot for measured narrow-output, long-reduction products."""
    outputs = rows * cols
    if (
        dtype not in (torch.complex64, torch.complex128)
        or rows <= 0
        or cols <= 0
        or reduction < 256
        or outputs > _SPLIT_DOT_MAX_OUTPUTS
        or (outputs * reduction > _SPLIT_DOT_MAX_WORK and outputs > 4)
    ):
        return None
    return min(
        _SPLIT_DOT_MAX_BLOCKS,
        triton.cdiv(reduction, _SPLIT_DOT_BLOCK_K),
    )


def _split_dot_product(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    blocks: int,
) -> torch.Tensor:
    """Launch distributed partial reduction and final summation kernels."""
    _, rows, reduction = left.shape
    cols = right.shape[2]
    left_parts = torch.view_as_real(left)
    right_parts = torch.view_as_real(right)
    partial = torch.empty(
        rows * cols * blocks * 2,
        dtype=left_parts.dtype,
        device=left.device,
    )
    _split_dot_partial[(rows * cols, blocks)](
        left_parts,
        right_parts,
        partial,
        cols,
        reduction,
        left.stride(1),
        left.stride(2),
        right.stride(1),
        right.stride(2),
        _SPLIT_DOT_BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    _split_dot_final[(rows * cols,)](
        partial,
        torch.view_as_real(out),
        blocks,
        triton.next_power_of_2(blocks),
        num_warps=1,
    )
    return out


@jit
def _packed_complex_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
) -> None:
    # B and the accumulator keep alternating real and imaginary columns.
    # For each z in B, i*z has components (-imag(z), real(z)).
    pid = tl.program_id(0)
    m = pid // (cols // tn) * tm + tl.arange(0, tm)
    n = pid % (cols // tn) * (2 * tn) + tl.arange(0, 2 * tn)
    acc = tl.zeros((tm, 2 * tn), a.dtype.element_ty)
    for step in range(reduction // tk):
        ka = step * (2 * tk) + tl.arange(0, 2 * tk)
        kb = step * tk + tl.arange(0, tk)
        x = tl.load(a + m[:, None] * (2 * reduction) + ka[None, :])
        y = tl.load(b + kb[:, None] * (2 * cols) + n[None, :])
        yr, yi = tl.split(tl.reshape(y, (tk, tn, 2)))
        rotated = tl.reshape(tl.join(-yi, yr), (tk, 2 * tn))
        xr, xi = tl.split(tl.reshape(x, (tm, tk, 2)))
        acc = tl.dot(xr, y, acc, input_precision="ieee", out_dtype=a.dtype.element_ty)
        acc = tl.dot(
            xi, rotated, acc, input_precision="ieee", out_dtype=a.dtype.element_ty
        )
    tl.store(out + m[:, None] * (2 * cols) + n[None, :], acc)


@jit
def _four_dot_complex_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
    group_m: tl.constexpr,
) -> None:
    """Contract contiguous FP64 operands with four real dot accumulators."""
    pid = tl.program_id(0)
    num_pid_n = cols // tn
    if group_m > 0:
        num_pid_m = rows // tm
        num_pid_in_group = group_m * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)
        pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
        pid_n = (pid % num_pid_in_group) // group_size_m
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    m = pid_m * tm + tl.arange(0, tm)
    start = pid_n * tn
    packed_n = 2 * start + tl.arange(0, 2 * tn)
    real = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    imag = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    for step in range(reduction // tk):
        ka = step * (2 * tk) + tl.arange(0, 2 * tk)
        kb = step * tk + tl.arange(0, tk)
        x = tl.load(a + m[:, None] * (2 * reduction) + ka[None, :])
        y = tl.load(b + kb[:, None] * (2 * cols) + packed_n[None, :])
        xr, xi = tl.split(tl.reshape(x, (tm, tk, 2)))
        yr, yi = tl.split(tl.reshape(y, (tk, tn, 2)))
        real = tl.dot(
            xr, yr, real, input_precision="ieee", out_dtype=a.dtype.element_ty
        )
        imag = tl.dot(
            xr, yi, imag, input_precision="ieee", out_dtype=a.dtype.element_ty
        )
        real = tl.dot(
            -xi, yi, real, input_precision="ieee", out_dtype=a.dtype.element_ty
        )
        imag = tl.dot(
            xi, yr, imag, input_precision="ieee", out_dtype=a.dtype.element_ty
        )
    packed = tl.reshape(tl.join(real, imag), (tm, 2 * tn))
    offsets = m[:, None] * (2 * cols) + packed_n[None, :]
    tl.store(out + offsets, packed)


@jit
def _load_three_m_tile(pointer: tl.tensor, offsets: tl.tensor) -> tl.tensor:
    """Load a packed tile through a helper that lowers register pressure."""
    return tl.load(pointer + offsets)


@jit
def _store_three_m_tile(
    pointer: tl.tensor,
    offsets: tl.tensor,
    value: tl.tensor,
) -> None:
    """Store a packed tile through the matching register-pressure boundary."""
    tl.store(pointer + offsets, value)


@jit
def _three_m_complex_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
    group_m: tl.constexpr,
    grid_mode: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_row_stride: tl.constexpr,
) -> None:
    """Contract contiguous FP64 operands with a Karatsuba three-product scheme.

    The arrangement computes ``k1 = (xr + xi) @ yr``,
    ``k2 = xr @ (yi - yr)`` and ``k3 = xi @ (yr + yi)`` so that
    ``real = k1 - k3`` and ``imag = k1 + k2``.  This keeps
    imaginary-dominant operands accurate because their imaginary output
    avoids subtracting two large products.  The alternative standard
    Karatsuba arrangement is cheaper for some real-dominant inputs but
    loses too much imaginary precision when ``|imag| >> |real|``.

    Large products with a complete 64-row CTA group use a three-dimensional
    grid with a fixed ``group_m`` row-tile group.  The regular tile keeps its
    power-of-two column-tile schedule, while the wide ``32x128`` tile uses a
    dedicated 3D launch from ``2**24`` outputs for both regular and irregular
    column grids.  Materializing the within-group index once lowers register
    pressure, while the 3D launch order keeps concurrent CTAs on shared
    right-hand columns.  Other shapes retain grouped 1D traversal.
    """
    if grid_mode == 1:
        pid_m = tl.program_id(2) * group_m + tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid = tl.program_id(0)
        num_pid_m = rows // tm
        num_pid_n = cols // tn
        pids_per_group = group_m * num_pid_n
        group_id = pid // pids_per_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)
        within_group = pid % pids_per_group
        pid_m = first_pid_m + within_group % group_size_m
        pid_n = within_group // group_size_m
    m = pid_m * tm + tl.arange(0, tm)
    start = pid_n * tn
    packed_n = 2 * start + tl.arange(0, 2 * tn)
    k1 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    k2 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    k3 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    for step in range(reduction // tk):
        ka = step * (2 * tk) + tl.arange(0, 2 * tk)
        kb = step * tk + tl.arange(0, tk)
        x = _load_three_m_tile(
            a,
            m[:, None] * a_row_stride + ka[None, :],
        )
        y = _load_three_m_tile(
            b,
            kb[:, None] * b_row_stride + packed_n[None, :],
        )
        xr, xi = tl.split(tl.reshape(x, (tm, tk, 2)))
        yr, yi = tl.split(tl.reshape(y, (tk, tn, 2)))
        k1 = tl.dot(
            xr + xi,
            yr,
            k1,
            input_precision="ieee",
            out_dtype=a.dtype.element_ty,
        )
        k2 = tl.dot(
            xr,
            yi - yr,
            k2,
            input_precision="ieee",
            out_dtype=a.dtype.element_ty,
        )
        k3 = tl.dot(
            xi,
            yr + yi,
            k3,
            input_precision="ieee",
            out_dtype=a.dtype.element_ty,
        )
    packed = tl.reshape(tl.join(k1 - k3, k1 + k2), (tm, 2 * tn))
    offsets = m[:, None] * (2 * cols) + packed_n[None, :]
    _store_three_m_tile(out, offsets, packed)


@jit
def _three_m_complex64_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
    group_m: tl.constexpr,
    grid_mode: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_row_stride: tl.constexpr,
) -> None:
    """Contract contiguous FP32 operands with compensated three-product dots.

    Each Karatsuba product uses Triton's three-pass ``tf32x3`` dot, which
    recomputes the high and low TF32 mantissa components to recover FP32-level
    accuracy instead of a single TF32 approximation.  The layout, tiling and
    three-product recombination match the IEEE FP64 kernel.
    """
    if grid_mode == 1:
        pid_m = tl.program_id(2) * group_m + tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid = tl.program_id(0)
        num_pid_m = rows // tm
        num_pid_n = cols // tn
        pids_per_group = group_m * num_pid_n
        group_id = pid // pids_per_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)
        within_group = pid % pids_per_group
        pid_m = first_pid_m + within_group % group_size_m
        pid_n = within_group // group_size_m
    m = pid_m * tm + tl.arange(0, tm)
    start = pid_n * tn
    packed_n = 2 * start + tl.arange(0, 2 * tn)
    p1 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    p2 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    p3 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    for step in range(reduction // tk):
        ka = step * (2 * tk) + tl.arange(0, 2 * tk)
        kb = step * tk + tl.arange(0, tk)
        x = _load_three_m_tile(
            a,
            m[:, None] * a_row_stride + ka[None, :],
        )
        y = _load_three_m_tile(
            b,
            kb[:, None] * b_row_stride + packed_n[None, :],
        )
        xr, xi = tl.split(tl.reshape(x, (tm, tk, 2)))
        yr, yi = tl.split(tl.reshape(y, (tk, tn, 2)))
        p1 = tl.dot(
            xr, yr, p1, input_precision="tf32x3", out_dtype=a.dtype.element_ty
        )
        p2 = tl.dot(
            xi, yi, p2, input_precision="tf32x3", out_dtype=a.dtype.element_ty
        )
        p3 = tl.dot(
            xr + xi,
            yr + yi,
            p3,
            input_precision="tf32x3",
            out_dtype=a.dtype.element_ty,
        )
    packed = tl.reshape(tl.join(p1 - p2, p3 - p1 - p2), (tm, 2 * tn))
    offsets = m[:, None] * (2 * cols) + packed_n[None, :]
    _store_three_m_tile(out, offsets, packed)


@jit
def _three_m_complex64_splitk_product(
    a: tl.tensor,
    b: tl.tensor,
    partial: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
    group_m: tl.constexpr,
    split_k: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_row_stride: tl.constexpr,
) -> None:
    """Contract one reduction slice into a packed FP32 partial output."""
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_m = rows // tm
    num_pid_n = cols // tn
    pids_per_group = group_m * num_pid_n
    group_id = pid // pids_per_group
    first_pid_m = group_id * group_m
    group_size_m = min(num_pid_m - first_pid_m, group_m)
    within_group = pid % pids_per_group
    pid_m = first_pid_m + within_group % group_size_m
    pid_n = within_group // group_size_m
    m = pid_m * tm + tl.arange(0, tm)
    start = pid_n * tn
    packed_n = 2 * start + tl.arange(0, 2 * tn)
    p1 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    p2 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    p3 = tl.zeros((tm, tn), dtype=a.dtype.element_ty)
    steps = reduction // (tk * split_k)
    first_step = pid_k * steps
    for local_step in range(steps):
        step = first_step + local_step
        ka = step * (2 * tk) + tl.arange(0, 2 * tk)
        kb = step * tk + tl.arange(0, tk)
        x = _load_three_m_tile(
            a,
            m[:, None] * a_row_stride + ka[None, :],
        )
        y = _load_three_m_tile(
            b,
            kb[:, None] * b_row_stride + packed_n[None, :],
        )
        xr, xi = tl.split(tl.reshape(x, (tm, tk, 2)))
        yr, yi = tl.split(tl.reshape(y, (tk, tn, 2)))
        p1 = tl.dot(
            xr, yr, p1, input_precision="tf32x3", out_dtype=a.dtype.element_ty
        )
        p2 = tl.dot(
            xi, yi, p2, input_precision="tf32x3", out_dtype=a.dtype.element_ty
        )
        p3 = tl.dot(
            xr + xi,
            yr + yi,
            p3,
            input_precision="tf32x3",
            out_dtype=a.dtype.element_ty,
        )
    packed = tl.reshape(tl.join(p1 - p2, p3 - p1 - p2), (tm, 2 * tn))
    offsets = (
        pid_k * (2 * rows * cols)
        + m[:, None] * (2 * cols)
        + packed_n[None, :]
    )
    _store_three_m_tile(partial, offsets, packed)


@jit
def _three_m_complex64_splitk_final(
    partial: tl.tensor,
    out: tl.tensor,
    total: tl.constexpr,
    split_k: tl.constexpr,
    block: tl.constexpr,
) -> None:
    """Sum packed partial outputs in a fixed reduction order."""
    pid = tl.program_id(0)
    index = pid * block + tl.arange(0, block)
    mask = index < 2 * total
    accumulator = tl.zeros((block,), dtype=tl.float32)
    for block_index in range(split_k):
        accumulator += tl.load(
            partial + block_index * (2 * total) + index,
            mask=mask,
            other=0.0,
        )
    tl.store(out + index, accumulator, mask=mask)


# Guarded FP16x3 fast path.
#
# The production complex64 tile (32, 64, 32, 4, 3) is replaced by the tuned
# FP16x3 tile only inside the measured shape and layout regime.  One exact
# power-of-two scale is chosen per operand on device; the prescaled float32
# copies are split into FP16 high/low expansions whose six dot products are
# accumulated in float32.  A device-side residual-bound detector then decides
# whether the fast product is trustworthy.  The detector is a calibrated risk
# signal, not a strict mathematical error certificate.
_GUARDED_FP16X3_TILE = (16, 128, 32, 4, 3)
_GUARDED_FP16X3_PRODUCTION_TILE = (32, 64, 32, 4, 3)
_GUARDED_FP16X3_SCAN_STEPS = 8


@jit
def _guarded_power_of_two_scales(max_bits: tl.tensor):
    """Return exact power-of-two (scale, reciprocal) for normal positive values."""
    exponent = (max_bits >> 23) & 0xFF
    reciprocal_bits = tl.where(
        exponent == 254,
        0x00400000,
        (254 - exponent) << 23,
    )
    reciprocal = reciprocal_bits.to(tl.float32, bitcast=True)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    active = (exponent > 0) & (exponent < 255)
    return tl.where(active, scale, 1.0), tl.where(active, reciprocal, 1.0)


@jit
def _guarded_split_fp16(value: tl.tensor):
    """Split a block-scaled FP32 tile into an FP16 high/low expansion."""
    high = value.to(tl.float16)
    low = ((value - high.to(tl.float32)) * 2048.0).to(tl.float16)
    return high, low


_GUARDED_FP16X3_RESIDUAL_MARGIN = 2.0e-5
_GUARDED_FP16X3_UNCERTAIN_MARGIN = 0.05


@jit
def _initialize_guard_state(
    state: tl.tensor, stats: tl.tensor
) -> None:
    # Integer state:
    #   0: left maximum abs bit pattern
    #   1: right maximum abs bit pattern
    #   2: issue flags (1: FP32 subnormal, 2: non-finite)
    tl.store(state, 0)
    tl.store(state + 1, 0)
    tl.store(state + 2, 0)
    # Float statistics, all in the globally prescaled units:
    #   0/1: left/right squared norms
    #   2/3: left/right squared reconstruction residuals
    #   4/5: left/right squared FP16-subnormal-region norms
    #   6: output squared norm
    for index in range(7):
        tl.store(stats + index, 0.0)


@jit
def _scan_matrix_bounds(
    a: tl.tensor,
    b: tl.tensor,
    state: tl.tensor,
    side: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tk: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_row_stride: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    steps_per_program: tl.constexpr,
) -> None:
    MIN_NORMAL_BITS: tl.constexpr = 0x00800000
    INF_BITS: tl.constexpr = 0x7F800000
    local_max_bits = 0
    local_subnormal = 0
    local_nonfinite = 0
    if side == 0:
        row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
        row_valid = row < rows
        for local_step in range(steps_per_program):
            step = tl.program_id(1) * steps_per_program + local_step
            packed_k = step * (2 * tk) + tl.arange(0, 2 * tk)
            k_mask = packed_k < 2 * reduction
            left_values = tl.load(
                a + row[:, None] * a_row_stride + packed_k[None, :],
                mask=row_valid[:, None] & k_mask[None, :],
                other=0.0,
            )
            left_real, left_imag = tl.split(
                tl.reshape(left_values, (block_rows, tk, 2))
            )
            real_bits = left_real.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            imag_bits = left_imag.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            tile_real_bits = tl.max(real_bits, axis=1)
            tile_imag_bits = tl.max(imag_bits, axis=1)
            tile_max_bits = tl.maximum(tile_real_bits, tile_imag_bits)
            local_max_bits = tl.maximum(
                local_max_bits, tl.max(tile_max_bits, axis=0)
            )
            subnormal = (
                ((real_bits > 0) & (real_bits < MIN_NORMAL_BITS))
                | ((imag_bits > 0) & (imag_bits < MIN_NORMAL_BITS))
            ).to(tl.int32)
            local_subnormal = tl.maximum(
                local_subnormal,
                tl.max(tl.max(subnormal, axis=1), axis=0),
            )
            nonfinite = (
                (real_bits >= INF_BITS) | (imag_bits >= INF_BITS)
            ).to(tl.int32)
            local_nonfinite = tl.maximum(
                local_nonfinite,
                tl.max(tl.max(nonfinite, axis=1), axis=0),
            )
        if local_max_bits > 0:
            tl.atomic_max(state, local_max_bits)
    else:
        start = tl.program_id(0) * block_cols
        packed_n = 2 * start + tl.arange(0, 2 * block_cols)
        col_mask = packed_n < 2 * cols
        for local_step in range(steps_per_program):
            step = tl.program_id(1) * steps_per_program + local_step
            k = step * tk + tl.arange(0, tk)
            k_valid = k < reduction
            right_values = tl.load(
                b + k[:, None] * b_row_stride + packed_n[None, :],
                mask=k_valid[:, None] & col_mask[None, :],
                other=0.0,
            )
            right_real, right_imag = tl.split(
                tl.reshape(right_values, (tk, block_cols, 2))
            )
            real_bits = right_real.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            imag_bits = right_imag.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            tile_real_bits = tl.max(real_bits, axis=0)
            tile_imag_bits = tl.max(imag_bits, axis=0)
            tile_max_bits = tl.maximum(tile_real_bits, tile_imag_bits)
            local_max_bits = tl.maximum(
                local_max_bits, tl.max(tile_max_bits, axis=0)
            )
            subnormal = (
                ((real_bits > 0) & (real_bits < MIN_NORMAL_BITS))
                | ((imag_bits > 0) & (imag_bits < MIN_NORMAL_BITS))
            ).to(tl.int32)
            local_subnormal = tl.maximum(
                local_subnormal,
                tl.max(tl.max(subnormal, axis=0), axis=0),
            )
            nonfinite = (
                (real_bits >= INF_BITS) | (imag_bits >= INF_BITS)
            ).to(tl.int32)
            local_nonfinite = tl.maximum(
                local_nonfinite,
                tl.max(tl.max(nonfinite, axis=0), axis=0),
            )
        if local_max_bits > 0:
            tl.atomic_max(state + 1, local_max_bits)
    if local_subnormal > 0:
        tl.atomic_max(state + 2, 1)
    if local_nonfinite > 0:
        tl.atomic_max(state + 2, 2)


@jit
def _prescale_pair_with_stats(
    a: tl.tensor,
    b: tl.tensor,
    out_a: tl.tensor,
    out_b: tl.tensor,
    state: tl.tensor,
    stats: tl.tensor,
    a_count: tl.constexpr,
    a_width: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_count: tl.constexpr,
    b_width: tl.constexpr,
    b_row_stride: tl.constexpr,
    block: tl.constexpr,
) -> None:
    _, a_reciprocal = _guarded_power_of_two_scales(tl.load(state))
    _, b_reciprocal = _guarded_power_of_two_scales(tl.load(state + 1))
    index = tl.program_id(0) * block + tl.arange(0, block)

    a_mask = index < a_count
    if a_row_stride == a_width:
        a_offset = index
    else:
        a_row = index // a_width
        a_col = index - a_row * a_width
        a_offset = a_row * a_row_stride + a_col
    a_value = tl.load(a + a_offset, mask=a_mask, other=0.0)
    a_scaled = a_value * a_reciprocal
    tl.store(out_a + index, a_scaled, mask=a_mask)
    a_high_half = a_scaled.to(tl.float16)
    a_high = a_high_half.to(tl.float32)
    a_low = ((a_scaled - a_high) * 2048.0).to(tl.float16)
    a_reconstructed = a_high + a_low.to(tl.float32) * 0.00048828125
    a_delta = a_scaled - a_reconstructed
    a_subnormal = (
        a_mask
        & (tl.abs(a_scaled) > 0.0)
        & (tl.abs(a_scaled) < 6.103515625e-05)
    )
    tl.atomic_add(
        stats,
        tl.sum(tl.where(a_mask, a_scaled * a_scaled, 0.0), axis=0),
    )
    tl.atomic_add(
        stats + 2,
        tl.sum(
            tl.where(
                a_mask & (a_subnormal == 0), a_delta * a_delta, 0.0
            ),
            axis=0,
        ),
    )
    tl.atomic_add(
        stats + 4,
        tl.sum(tl.where(a_subnormal, a_scaled * a_scaled, 0.0), axis=0),
    )

    b_mask = index < b_count
    if b_row_stride == b_width:
        b_offset = index
    else:
        b_row = index // b_width
        b_col = index - b_row * b_width
        b_offset = b_row * b_row_stride + b_col
    b_value = tl.load(b + b_offset, mask=b_mask, other=0.0)
    b_scaled = b_value * b_reciprocal
    tl.store(out_b + index, b_scaled, mask=b_mask)
    b_high_half = b_scaled.to(tl.float16)
    b_high = b_high_half.to(tl.float32)
    b_low = ((b_scaled - b_high) * 2048.0).to(tl.float16)
    b_reconstructed = b_high + b_low.to(tl.float32) * 0.00048828125
    b_delta = b_scaled - b_reconstructed
    b_subnormal = (
        b_mask
        & (tl.abs(b_scaled) > 0.0)
        & (tl.abs(b_scaled) < 6.103515625e-05)
    )
    tl.atomic_add(
        stats + 1,
        tl.sum(tl.where(b_mask, b_scaled * b_scaled, 0.0), axis=0),
    )
    tl.atomic_add(
        stats + 3,
        tl.sum(
            tl.where(
                b_mask & (b_subnormal == 0), b_delta * b_delta, 0.0
            ),
            axis=0,
        ),
    )
    tl.atomic_add(
        stats + 5,
        tl.sum(tl.where(b_subnormal, b_scaled * b_scaled, 0.0), axis=0),
    )


@jit
def _fp16x3_prescaled_stats_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    state: tl.tensor,
    stats: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
    group_m: tl.constexpr,
    grid_mode: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_row_stride: tl.constexpr,
) -> None:
    if grid_mode == 1:
        pid_m = tl.program_id(2) * group_m + tl.program_id(0)
        pid_n = tl.program_id(1)
    else:
        pid = tl.program_id(0)
        num_pid_m = rows // tm
        num_pid_n = cols // tn
        pids_per_group = group_m * num_pid_n
        group_id = pid // pids_per_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)
        within_group = pid % pids_per_group
        pid_m = first_pid_m + within_group % group_size_m
        pid_n = within_group // group_size_m
    xscale, _ = _guarded_power_of_two_scales(tl.load(state))
    yscale, _ = _guarded_power_of_two_scales(tl.load(state + 1))
    m = pid_m * tm + tl.arange(0, tm)
    start = pid_n * tn
    packed_n = 2 * start + tl.arange(0, 2 * tn)
    real_high = tl.zeros((tm, tn), dtype=tl.float32)
    imag_high = tl.zeros((tm, tn), dtype=tl.float32)
    real_low = tl.zeros((tm, tn), dtype=tl.float32)
    imag_low = tl.zeros((tm, tn), dtype=tl.float32)
    for step in range(reduction // tk):
        ka = step * (2 * tk) + tl.arange(0, 2 * tk)
        kb = step * tk + tl.arange(0, tk)
        x = tl.load(a + m[:, None] * a_row_stride + ka[None, :])
        y = tl.load(b + kb[:, None] * b_row_stride + packed_n[None, :])
        xr, xi = tl.split(tl.reshape(x, (tm, tk, 2)))
        yr, yi = tl.split(tl.reshape(y, (tk, tn, 2)))

        xr_hi, xr_lo = _guarded_split_fp16(xr)
        xi_hi, xi_lo = _guarded_split_fp16(xi)
        yr_hi, yr_lo = _guarded_split_fp16(yr)
        yi_hi, yi_lo = _guarded_split_fp16(yi)
        xs_hi, xs_lo = _guarded_split_fp16(xr + xi)
        ys_hi, ys_lo = _guarded_split_fp16(yr + yi)

        d1 = tl.dot(xr_hi, yr_hi, out_dtype=tl.float32)
        d2 = tl.dot(xi_hi, yi_hi, out_dtype=tl.float32)
        d3 = tl.dot(xs_hi, ys_hi, out_dtype=tl.float32)
        d1_low = tl.dot(
            xr_hi, yr_lo, out_dtype=tl.float32
        ) + tl.dot(xr_lo, yr_hi, out_dtype=tl.float32)
        d2_low = tl.dot(
            xi_hi, yi_lo, out_dtype=tl.float32
        ) + tl.dot(xi_lo, yi_hi, out_dtype=tl.float32)
        d3_low = tl.dot(
            xs_hi, ys_lo, out_dtype=tl.float32
        ) + tl.dot(xs_lo, ys_hi, out_dtype=tl.float32)
        real_high += d1 - d2
        imag_high += d3 - d1 - d2
        real_low += d1_low - d2_low
        imag_low += d3_low - d1_low - d2_low

    real_scaled = real_high + real_low * 0.00048828125
    imag_scaled = imag_high + imag_low * 0.00048828125
    squared_norm = real_scaled * real_scaled + imag_scaled * imag_scaled
    tl.atomic_add(
        stats + 6,
        tl.sum(tl.sum(squared_norm, axis=1), axis=0),
    )
    output_scale = xscale * yscale
    packed = tl.reshape(
        tl.join(real_scaled * output_scale, imag_scaled * output_scale),
        (tm, 2 * tn),
    )
    offsets = m[:, None] * (2 * cols) + packed_n[None, :]
    tl.store(out + offsets, packed)


@jit
def _guarded_ieee_complex64_product(
    a: tl.tensor,
    b: tl.tensor,
    out: tl.tensor,
    state: tl.tensor,
    stats: tl.tensor,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reduction: tl.constexpr,
    tm: tl.constexpr,
    tn: tl.constexpr,
    tk: tl.constexpr,
    residual_margin: tl.constexpr,
    uncertain_margin: tl.constexpr,
    a_row_stride: tl.constexpr,
    b_row_stride: tl.constexpr,
) -> None:
    issue = tl.load(state + 2)
    left_norm = tl.sqrt(tl.maximum(tl.load(stats + 0), 0.0))
    right_norm = tl.sqrt(tl.maximum(tl.load(stats + 1), 0.0))
    left_residual = tl.sqrt(tl.maximum(tl.load(stats + 2), 0.0))
    right_residual = tl.sqrt(tl.maximum(tl.load(stats + 3), 0.0))
    left_subnormal = tl.sqrt(tl.maximum(tl.load(stats + 4), 0.0))
    right_subnormal = tl.sqrt(tl.maximum(tl.load(stats + 5), 0.0))
    output_norm = tl.sqrt(tl.maximum(tl.load(stats + 6), 0.0))
    residual_bound = (
        left_residual * right_norm
        + left_norm * right_residual
        + left_residual * right_residual
    )
    left_uncertain = left_residual + left_subnormal
    right_uncertain = right_residual + right_subnormal
    uncertain_bound = (
        left_uncertain * right_norm
        + left_norm * right_uncertain
        + left_uncertain * right_uncertain
    )
    unsafe = (
        (issue != 0)
        | (residual_bound > residual_margin * output_norm)
        | (uncertain_bound > uncertain_margin * output_norm)
    )
    if unsafe:
        m = tl.program_id(0) * tm + tl.arange(0, tm)
        n = tl.program_id(1) * tn + tl.arange(0, tn)
        real = tl.zeros((tm, tn), dtype=tl.float32)
        imag = tl.zeros((tm, tn), dtype=tl.float32)
        for step in range(tl.cdiv(reduction, tk)):
            k = step * tk + tl.arange(0, tk)
            m_valid = m < rows
            n_valid = n < cols
            k_valid = k < reduction
            left_offsets = (
                m[:, None] * a_row_stride + 2 * k[None, :]
            )
            right_offsets = (
                k[:, None] * b_row_stride + 2 * n[None, :]
            )
            left_mask = m_valid[:, None] & k_valid[None, :]
            right_mask = k_valid[:, None] & n_valid[None, :]
            ar = tl.load(a + left_offsets, mask=left_mask, other=0.0)
            ai = tl.load(a + left_offsets + 1, mask=left_mask, other=0.0)
            br = tl.load(b + right_offsets, mask=right_mask, other=0.0)
            bi = tl.load(b + right_offsets + 1, mask=right_mask, other=0.0)
            real += tl.dot(
                ar, br, input_precision="ieee", out_dtype=tl.float32
            )
            real -= tl.dot(
                ai, bi, input_precision="ieee", out_dtype=tl.float32
            )
            imag += tl.dot(
                ar, bi, input_precision="ieee", out_dtype=tl.float32
            )
            imag += tl.dot(
                ai, br, input_precision="ieee", out_dtype=tl.float32
            )
        output = tl.reshape(
            tl.join(real, imag), (tm, tn * 2)
        )
        output_offsets = (
            m[:, None] * (2 * cols)
            + 2 * tl.program_id(1) * tn
            + tl.arange(0, 2 * tn)[None, :]
        )
        output_mask = (
            (m[:, None] < rows)
            & (2 * tl.program_id(1) * tn + tl.arange(0, 2 * tn)[None, :]
               < 2 * cols)
        )
        tl.store(out + output_offsets, output, mask=output_mask)


@jit
def _strassen_prepare_complex128(
    source: tl.tensor,
    out1: tl.tensor,
    out2: tl.tensor,
    out3: tl.tensor,
    out4: tl.tensor,
    out5: tl.tensor,
    n: tl.constexpr,
    side: tl.constexpr,
    block_elements: tl.constexpr,
) -> None:
    """Materialize the five non-view Strassen operand combinations."""
    half = n // 2
    index = tl.program_id(0) * block_elements + tl.arange(0, block_elements)
    mask = index < half * half
    row = index // half
    column = index % half
    pair = tl.arange(0, 2)
    source_index = 2 * (row[:, None] * n + column[:, None]) + pair[None, :]
    source_offsets = tl.where(mask[:, None], source_index, 0)
    x11 = tl.load(source + source_offsets)
    x12 = tl.load(source + source_offsets + 2 * half)
    x21 = tl.load(source + source_offsets + 2 * half * n)
    x22 = tl.load(source + source_offsets + 2 * half * n + 2 * half)
    destination = 2 * index[:, None] + pair[None, :]
    destination = tl.where(mask[:, None], destination, 0)
    if side == 0:
        tl.store(out1 + destination, x11 + x22, mask=mask[:, None])
        tl.store(out2 + destination, x21 + x22, mask=mask[:, None])
        tl.store(out3 + destination, x11 + x12, mask=mask[:, None])
        tl.store(out4 + destination, x21 - x11, mask=mask[:, None])
        tl.store(out5 + destination, x12 - x22, mask=mask[:, None])
    else:
        tl.store(out1 + destination, x11 + x22, mask=mask[:, None])
        tl.store(out2 + destination, x12 - x22, mask=mask[:, None])
        tl.store(out3 + destination, x21 - x11, mask=mask[:, None])
        tl.store(out4 + destination, x11 + x12, mask=mask[:, None])
        tl.store(out5 + destination, x21 + x22, mask=mask[:, None])


@jit
def _strassen_combine_complex128(
    m1: tl.tensor,
    m2: tl.tensor,
    m3: tl.tensor,
    m4: tl.tensor,
    m5: tl.tensor,
    m6: tl.tensor,
    m7: tl.tensor,
    out: tl.tensor,
    n: tl.constexpr,
    block_elements: tl.constexpr,
) -> None:
    """Combine the seven products and scatter all four output quadrants."""
    half = n // 2
    index = tl.program_id(0) * block_elements + tl.arange(0, block_elements)
    mask = index < half * half
    row = index // half
    column = index % half
    pair = tl.arange(0, 2)
    offsets = tl.where(mask[:, None], 2 * index[:, None] + pair[None, :], 0)
    a = tl.load(m1 + offsets)
    b = tl.load(m2 + offsets)
    c = tl.load(m3 + offsets)
    d = tl.load(m4 + offsets)
    e = tl.load(m5 + offsets)
    f = tl.load(m6 + offsets)
    g = tl.load(m7 + offsets)
    top_left = a + d - e + g
    top_right = c + e
    bottom_left = b + d
    bottom_right = a - b + c + f
    top_destination = tl.where(
        mask[:, None], 2 * (row * n + column)[:, None] + pair[None, :], 0
    )
    top_right_destination = tl.where(
        mask[:, None],
        2 * (row * n + column + half)[:, None] + pair[None, :],
        0,
    )
    bottom_destination = tl.where(
        mask[:, None],
        2 * ((row + half) * n + column)[:, None] + pair[None, :],
        0,
    )
    bottom_right_destination = tl.where(
        mask[:, None],
        2 * ((row + half) * n + column + half)[:, None] + pair[None, :],
        0,
    )
    tl.store(out + top_destination, top_left, mask=mask[:, None])
    tl.store(out + top_right_destination, top_right, mask=mask[:, None])
    tl.store(out + bottom_destination, bottom_left, mask=mask[:, None])
    tl.store(
        out + bottom_right_destination, bottom_right, mask=mask[:, None]
    )


def _packed_complex_tile(
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
) -> tuple[int, int, int, int, int] | None:
    """Return measured packed-GEMM tiles for contiguous inference products."""
    if dtype == torch.complex64:
        if reduction not in (64, 128, 256):
            return None
        tile = (64, 32, 16, 4, 2)
    elif dtype == torch.complex128:
        if reduction < 64 or reduction % 16 != 0:
            return None
        edge = 16 if max(rows, cols) <= 256 else 32
        tile = (edge, edge, 16, 4, 3)
    else:
        return None
    tm, tn, _, _, _ = tile
    if rows % tm != 0 or cols % tn != 0:
        return None
    return tile


def _four_dot_complex128_tile(
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
) -> tuple[int, int, int, int, int, int] | None:
    """Select measured four-dot FP64 tiles for large square products."""
    if dtype != torch.complex128 or rows * cols < 2**18 or rows < 512 or cols < 512:
        return None
    if reduction == 512 and rows % 16 == 0 and cols % 32 == 0:
        return 16, 32, 16, 4, 3, 4
    if reduction == 1024 and rows % 64 == 0 and cols % 32 == 0:
        return 64, 32, 16, 4, 3, 0
    return None


def _three_m_complex128_tile(
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
) -> tuple[int, int, int, int, int] | None:
    """Select Karatsuba 3M tiles for large FP64 products.

    cuTensorNet's FP64 contractions switch to a three-product kernel from
    reduction 768 upward on the measured shapes, while its 512 reduction uses
    an exact four-product kernel.  Restricting three-product dispatch to this
    regime keeps precision behaviour aligned with the vendor baseline.
    """
    if (
        dtype != torch.complex128
        or reduction < 768
        or reduction % 16 != 0
        or rows < 256
        or cols < 256
    ):
        return None
    if (
        rows * cols >= 2**24
        and reduction >= 1024
        and rows % 32 == 0
        and cols % 128 == 0
    ):
        return 32, 128, 16, 4, 3
    if rows % 32 == 0 and cols % 64 == 0:
        return 32, 64, 16, 4, 3
    if rows % 64 == 0 and cols % 32 == 0:
        return 64, 32, 16, 4, 3
    return None


def _three_m_complex64_tile(
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
) -> tuple[int, int, int, int, int] | None:
    """Select measured compensated three-product tiles for large FP32 products."""
    if (
        dtype != torch.complex64
        or reduction % 16 != 0
        or rows < 256
        or cols < 256
    ):
        return None
    outputs = rows * cols
    if (
        outputs <= 2**18
        and reduction >= 512
        and rows % 16 == 0
        and cols % 64 == 0
    ):
        # Small outputs need more resident programs to fill the GPU.  Direct
        # paired measurements on A800 put this tile ahead of both the packed
        # kernel and cuTensorNet at 512 squared.
        return 16, 64, 32, 4, 3
    if reduction < 768:
        return None
    if rows % 32 == 0 and cols % 64 == 0:
        # Paired A800 runs at 1024-4096 show that a 32-wide reduction tile
        # with three pipeline stages wins across every measured size.
        return 32, 64, 32, 4, 3
    return None


_THREE_M_COMPLEX64_SPLITK_TILE = (32, 64, 32, 4, 3)
_THREE_M_COMPLEX64_SPLITK_MAX_TILES = 288
_THREE_M_COMPLEX64_SPLITK_GAPPED_LOW_TILES = 160
_THREE_M_COMPLEX64_SPLITK_GAPPED_HIGH_TILES = 256
_THREE_M_COMPLEX64_SPLITK_MAX_PROGRAMS = 4096
_THREE_M_COMPLEX64_SPLITK_MIN_STEPS = 4
_THREE_M_COMPLEX64_SPLITK_MAX_PARTIAL_BYTES = 64 * 2**20
_THREE_M_COMPLEX64_SPLITK_CANDIDATES = (2, 3, 4, 6, 8, 12, 16, 24, 32)


def _three_m_complex64_splitk_target_programs(
    row_tiles: int,
    col_tiles: int,
    reduction: int,
) -> int:
    """Return the measured program-count target for Split-K."""
    base_tiles = row_tiles * col_tiles
    total_steps = reduction // _THREE_M_COMPLEX64_SPLITK_TILE[2]

    # Direct A800 sweeps at K=4096, 6144, and 8192 show that a single
    # program-count formula leaves 3-14% on the table.  The winning target
    # changes with both the reduction band and the tile-grid aspect ratio.
    # Keep these as program-count targets so irregular grids and constrained
    # divisors still fall back to the nearest launchable candidate.
    if reduction >= 7680:
        if base_tiles <= 96:
            return 16 * base_tiles
        if base_tiles >= 288:
            return 4 * base_tiles
        if base_tiles == 128:
            return (16 if col_tiles >= 2 * row_tiles else 8) * base_tiles
        if base_tiles == 160:
            return 4 * base_tiles
        if base_tiles == 192 and col_tiles <= 6:
            return 16 * base_tiles
        return 8 * base_tiles

    if reduction >= 5120:
        if base_tiles <= 72:
            return 6 * base_tiles
        if base_tiles <= 112:
            return 12 * base_tiles
        if base_tiles <= 136:
            return 4 * base_tiles
        if base_tiles <= 152:
            return 3 * base_tiles
        if base_tiles <= 176:
            return 4 * base_tiles
        if base_tiles <= 208:
            return (8 if col_tiles <= 6 else 6) * base_tiles
        if base_tiles <= 272:
            return 8 * base_tiles
        return 3 * base_tiles

    if reduction >= 3584:
        if base_tiles <= 72:
            return 16 * base_tiles
        if base_tiles <= 136:
            return 4 * base_tiles
        if base_tiles <= 152:
            return 8 * base_tiles
        if base_tiles <= 176:
            return 4 * base_tiles
        if base_tiles <= 192:
            if row_tiles == 16 and col_tiles == 12:
                return 4 * base_tiles
            return 8 * base_tiles
        if base_tiles <= 240:
            return 8 * base_tiles
        if base_tiles <= 272:
            return (8 if col_tiles >= 24 else 4) * base_tiles
        return 4 * base_tiles

    if base_tiles <= 64 and total_steps >= 32:
        return 512
    if (
        reduction <= 1024
        and base_tiles == 256
        and col_tiles >= 2 * row_tiles
    ):
        return 2 * base_tiles
    return max(192, 3 * base_tiles)


def _three_m_complex64_splitk_plan(
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
) -> tuple[tuple[int, int, int, int, int], int] | None:
    """Select split-K for small-output shapes that under-fill the GPU.

    A 32x64x32 TF32x3 tile measured fastest across the screened shapes once
    the reduction was split.  On A800, grids through 160 base tiles benefit,
    as do the measured 256-288 tile band.  The 192-tile band loses through
    K=2048 because the extra partial-output traffic is not repaid by better
    wave utilization, so it starts at K=4096.  Grids above 288 base tiles,
    including 1024 squared, retain the unsplit kernel.

    The target program count is calibrated directly per reduction band and
    tile-grid shape.  It covers the measured K=4096, 6144, and 8192 plateaus,
    including orientation-dependent cases where transposed grids prefer a
    different split.  Uncalibrated shapes use the original occupancy target
    max(192, 3 * base_tiles), with the small-grid and low-K measurement
    adjustments.  Programs at or above the target win ties against smaller
    programs.
    """
    if dtype != torch.complex64 or rows < 256 or cols < 256:
        return None
    tm, tn, tk, _, _ = _THREE_M_COMPLEX64_SPLITK_TILE
    if rows % tm != 0 or cols % tn != 0 or reduction % tk != 0:
        return None
    base_tiles = (rows // tm) * (cols // tn)
    if base_tiles > _THREE_M_COMPLEX64_SPLITK_MAX_TILES:
        return None
    if (
        _THREE_M_COMPLEX64_SPLITK_GAPPED_LOW_TILES
        < base_tiles
        < _THREE_M_COMPLEX64_SPLITK_GAPPED_HIGH_TILES
        and reduction < 4096
    ):
        return None
    total_steps = reduction // tk
    if total_steps < 2 * _THREE_M_COMPLEX64_SPLITK_MIN_STEPS:
        return None
    row_tiles = rows // tm
    col_tiles = cols // tn
    target = _three_m_complex64_splitk_target_programs(
        row_tiles,
        col_tiles,
        reduction,
    )
    target = min(target, _THREE_M_COMPLEX64_SPLITK_MAX_PROGRAMS)
    output_bytes = rows * cols * 8
    best_split: int | None = None
    best_score: tuple[bool, int, int] | None = None
    for split_k in _THREE_M_COMPLEX64_SPLITK_CANDIDATES:
        if total_steps % split_k != 0:
            continue
        if total_steps // split_k < _THREE_M_COMPLEX64_SPLITK_MIN_STEPS:
            continue
        programs = base_tiles * split_k
        if programs > _THREE_M_COMPLEX64_SPLITK_MAX_PROGRAMS:
            continue
        if split_k * output_bytes > _THREE_M_COMPLEX64_SPLITK_MAX_PARTIAL_BYTES:
            continue
        score = (programs < target, abs(programs - target), split_k)
        if best_score is None or score < best_score:
            best_score = score
            best_split = split_k
    if best_split is None:
        return None
    return _THREE_M_COMPLEX64_SPLITK_TILE, best_split


def _three_m_launch_config(
    rows: int,
    cols: int,
    tm: int,
    tn: int,
    *,
    prefer_linear: bool = False,
) -> tuple[int, int, tuple[int, ...]]:
    """Select the measured launch order for the Karatsuba three-product kernel.

    Direct paired measurements on A800 show that the 3D grid wins from
    ``2**21`` outputs for the regular tile when the 64-row group is complete
    and the column-tile count is a power of two.  The wide ``32x128`` FP64
    tile has a separate measured schedule from ``2**24`` outputs: its lower
    register and spill count makes group-64 3D traversal beneficial even for
    irregular column grids, where the regular tile retains grouped 1D
    traversal.

    The compensated FP32 kernel uses a different occupancy profile.  Paired
    measurements at 2048 squared show that grouped linear traversal is about
    10% faster than every 3D grid measured, so that path opts into it while
    FP64 preserves its independently measured 3D schedule.
    """
    num_pid_m = rows // tm
    num_pid_n = cols // tn
    outputs = rows * cols
    if prefer_linear and (tm, tn) == (32, 64):
        return 32, 0, (num_pid_m * num_pid_n,)
    if (
        (tm, tn) == (32, 128)
        and outputs >= 2**24
        and num_pid_m % 64 == 0
    ):
        return 64, 1, (64, num_pid_n, num_pid_m // 64)
    if (
        outputs >= 2**21
        and num_pid_m % 64 == 0
        and (num_pid_n & (num_pid_n - 1)) == 0
    ):
        return 64, 1, (64, num_pid_n, num_pid_m // 64)
    return 32, 0, (num_pid_m * num_pid_n,)


_GUARDED_FP16X3_FALLBACK_TILE = 16
_GUARDED_FP16X3_MIN_WORK = 1_500_000_000


def _guarded_fp16x3_scratch_bytes(rows: int, cols: int, reduction: int) -> int:
    """Peak bytes for the two globally prescaled float32 operand copies."""
    return 8 * (rows * reduction + reduction * cols)


def _guarded_fp16x3_eligible(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    cols: int,
    reduction: int,
    tile: tuple[int, int, int, int, int],
) -> bool:
    """Whether guarded FP16x3 replaces the measured FP32 tile."""
    if tile != _GUARDED_FP16X3_PRODUCTION_TILE:
        return False
    if rows * cols * reduction < _GUARDED_FP16X3_MIN_WORK:
        return False
    if (
        left.dtype != torch.complex64
        or right.dtype != torch.complex64
        or out.dtype != torch.complex64
    ):
        return False
    if not (
        left.is_cuda
        and left.device == right.device
        and left.device == out.device
    ):
        return False
    if _three_m_complex64_tile(rows, cols, reduction, torch.complex64) != tile:
        return False
    tm, tn, tk, _, _ = _GUARDED_FP16X3_TILE
    if rows % tm != 0 or cols % tn != 0 or reduction % tk != 0:
        return False
    if left.ndim == 3:
        if (
            left.shape != (1, rows, reduction)
            or right.shape != (1, reduction, cols)
            or out.shape != (1, rows, cols)
        ):
            return False
    elif left.ndim == 2:
        if (
            left.shape != (rows, reduction)
            or right.shape != (reduction, cols)
            or out.shape != (rows, cols)
        ):
            return False
    else:
        return False
    if left.stride(-1) != 1 or right.stride(-1) != 1 or out.stride(-1) != 1:
        return False
    if out.stride(-2) != cols:
        return False
    if 2 * left.stride(-2) < 2 * reduction or 2 * right.stride(-2) < 2 * cols:
        return False
    total_memory = torch.cuda.get_device_properties(left.device).total_memory
    if _guarded_fp16x3_scratch_bytes(rows, cols, reduction) > total_memory // 4:
        return False
    return True


def _launch_guarded_fp16x3_complex64(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    cols: int,
    reduction: int,
    *,
    tile: tuple[int, int, int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the device-guarded FP16x3 complex64 contraction."""
    tm, tn, tk, num_warps, num_stages = (
        _GUARDED_FP16X3_TILE if tile is None else tile
    )
    a = torch.view_as_real(left)
    b = torch.view_as_real(right)
    output = torch.view_as_real(out)
    a_row_stride = 2 * left.stride(-2)
    b_row_stride = 2 * right.stride(-2)
    a_width = 2 * reduction
    b_width = 2 * cols
    a_count = rows * a_width
    b_count = reduction * b_width
    state = torch.empty(3, dtype=torch.int32, device=left.device)
    stats = torch.empty(7, dtype=torch.float32, device=left.device)
    _initialize_guard_state[(1,)](state, stats, num_warps=1)
    block_rows = 8
    block_cols = 16
    steps_per_program = _GUARDED_FP16X3_SCAN_STEPS
    scan_m = triton.cdiv(rows, block_rows)
    scan_n = triton.cdiv(cols, block_cols)
    scan_k_groups = triton.cdiv(reduction // tk, steps_per_program)
    _scan_matrix_bounds[(scan_m, scan_k_groups)](
        a,
        b,
        state,
        side=0,
        rows=rows,
        cols=cols,
        reduction=reduction,
        tk=tk,
        a_row_stride=a_row_stride,
        b_row_stride=b_row_stride,
        block_rows=block_rows,
        block_cols=block_cols,
        steps_per_program=steps_per_program,
        num_warps=4,
    )
    _scan_matrix_bounds[(scan_n, scan_k_groups)](
        a,
        b,
        state,
        side=1,
        rows=rows,
        cols=cols,
        reduction=reduction,
        tk=tk,
        a_row_stride=a_row_stride,
        b_row_stride=b_row_stride,
        block_rows=block_rows,
        block_cols=block_cols,
        steps_per_program=steps_per_program,
        num_warps=4,
    )
    scaled_a = torch.empty(
        (rows, a_width), dtype=torch.float32, device=left.device
    )
    scaled_b = torch.empty(
        (reduction, b_width), dtype=torch.float32, device=left.device
    )
    block = 2048
    _prescale_pair_with_stats[
        (triton.cdiv(max(a_count, b_count), block),)
    ](
        a,
        b,
        scaled_a,
        scaled_b,
        state,
        stats,
        a_count=a_count,
        a_width=a_width,
        a_row_stride=a_row_stride,
        b_count=b_count,
        b_width=b_width,
        b_row_stride=b_row_stride,
        block=block,
        num_warps=8,
    )
    group_m, grid_mode, grid = _three_m_launch_config(rows, cols, tm, tn)
    _fp16x3_prescaled_stats_product[grid](
        scaled_a,
        scaled_b,
        output,
        state,
        stats,
        rows=rows,
        cols=cols,
        reduction=reduction,
        tm=tm,
        tn=tn,
        tk=tk,
        group_m=group_m,
        grid_mode=grid_mode,
        a_row_stride=a_width,
        b_row_stride=b_width,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    fallback_tile = _GUARDED_FP16X3_FALLBACK_TILE
    _guarded_ieee_complex64_product[
        (triton.cdiv(rows, fallback_tile), triton.cdiv(cols, fallback_tile))
    ](
        a,
        b,
        output,
        state,
        stats,
        rows=rows,
        cols=cols,
        reduction=reduction,
        tm=fallback_tile,
        tn=fallback_tile,
        tk=fallback_tile,
        residual_margin=_GUARDED_FP16X3_RESIDUAL_MARGIN,
        uncertain_margin=_GUARDED_FP16X3_UNCERTAIN_MARGIN,
        a_row_stride=a_row_stride,
        b_row_stride=b_row_stride,
        num_warps=4,
    )
    return state, stats


def _strassen_complex128_enabled(
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
    device_memory: int | None = None,
) -> bool:
    """Use one level of Strassen only where it amortizes transform traffic."""
    if (
        dtype != torch.complex128
        or batch != 1
        or rows != cols
        or rows != reduction
        or rows < 4096
        or rows > 8192
        or rows % 256 != 0
    ):
        return False
    # Inputs, transformed operands, products and output peak near 132*n^2
    # bytes.  Keep half of device memory available for surrounding tensors.
    if device_memory is not None and 132 * rows * rows > device_memory // 2:
        return False
    return True


def _strassen_complex64_enabled(
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
    device_memory: int | None = None,
) -> bool:
    """Use one level of Strassen for large FP32 products only.

    Direct paired measurements on A800 show the transform traffic outweighs
    the saved product at 2048.  The crossover is 4096 and above.
    """
    if (
        dtype != torch.complex64
        or batch != 1
        or rows != cols
        or rows != reduction
        or rows < 4096
        or rows > 8192
        or rows % 256 != 0
    ):
        return False
    # FP32 complex tensors use half the bytes of FP64, so the same traffic
    # model peaks near 66*n^2 bytes.
    if device_memory is not None and 66 * rows * rows > device_memory // 2:
        return False
    return True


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


def _launch_three_m_tf32x3_tile(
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
    group_m, grid_mode, grid = _three_m_launch_config(
        rows,
        cols,
        tm,
        tn,
        prefer_linear=left.dtype == torch.complex64,
    )
    kernel = (
        _three_m_complex64_product
        if left.dtype == torch.complex64
        else _three_m_complex_product
    )
    kernel[grid](
        torch.view_as_real(left),
        torch.view_as_real(right),
        torch.view_as_real(out),
        rows,
        cols,
        reduction,
        tm,
        tn,
        tk,
        group_m,
        grid_mode,
        2 * left.stride(-2),
        2 * right.stride(-2),
        num_warps=num_warps,
        num_stages=num_stages,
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
    split_plan = _three_m_complex64_splitk_plan(
        rows, cols, reduction, left.dtype
    )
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
    if _guarded_fp16x3_eligible(
        left, right, out, rows, cols, reduction, tile
    ):
        _launch_guarded_fp16x3_complex64(
            left, right, out, rows, cols, reduction
        )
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


def _launch_three_m_complex64_splitk_tile(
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
    split_k: int,
) -> None:
    """Launch tiled TF32x3 split-K and its deterministic reduction."""
    group_m, _, _ = _three_m_launch_config(
        rows, cols, tm, tn, prefer_linear=True
    )
    partial = torch.empty(
        (split_k, rows, cols), dtype=left.dtype, device=left.device
    )
    _three_m_complex64_splitk_product[
        ((rows // tm) * (cols // tn), split_k)
    ](
        torch.view_as_real(left),
        torch.view_as_real(right),
        torch.view_as_real(partial),
        rows,
        cols,
        reduction,
        tm,
        tn,
        tk,
        group_m,
        split_k,
        2 * left.stride(-2),
        2 * right.stride(-2),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    block = 1024
    total = rows * cols
    _three_m_complex64_splitk_final[(triton.cdiv(2 * total, block),)](
        torch.view_as_real(partial),
        torch.view_as_real(out),
        total=total,
        split_k=split_k,
        block=block,
        num_warps=4,
    )


def _strassen_complex_product(
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Evaluate one level of Strassen around the fused 3M kernel."""
    n = left.shape[-1]
    half = n // 2
    block_elements = 512
    grid = (triton.cdiv(half * half, block_elements),)
    prepared: list[list[torch.Tensor]] = []
    for side, operand in enumerate((left, right)):
        transformed = [
            torch.empty(
                (1, half, half), dtype=operand.dtype, device=operand.device
            )
            for _ in range(5)
        ]
        _strassen_prepare_complex128[grid](
            torch.view_as_real(operand),
            *(torch.view_as_real(item) for item in transformed),
            n=n,
            side=side,
            block_elements=block_elements,
            num_warps=4,
        )
        top_left = operand[:, :half, :half]
        bottom_right = operand[:, half:, half:]
        if side == 0:
            prepared.append(
                [
                    transformed[0],
                    transformed[1],
                    top_left,
                    bottom_right,
                    transformed[2],
                    transformed[3],
                    transformed[4],
                ]
            )
        else:
            prepared.append(
                [
                    transformed[0],
                    top_left,
                    transformed[1],
                    transformed[2],
                    bottom_right,
                    transformed[3],
                    transformed[4],
                ]
            )
    products = []
    for left_part, right_part in zip(prepared[0], prepared[1], strict=True):
        product = torch.empty(
            (1, half, half), dtype=left.dtype, device=left.device
        )
        _launch_three_m_complex_contiguous(
            left_part, right_part, product, half, half, half
        )
        products.append(product)
    del prepared
    output = torch.empty_like(left)
    _strassen_combine_complex128[grid](
        *(torch.view_as_real(item).reshape(-1) for item in products),
        torch.view_as_real(output),
        n=n,
        block_elements=block_elements,
        num_warps=4,
    )
    return output


def _wide_complex128_tile(
    rows: int, cols: int, reduction: int, dtype: torch.dtype
) -> tuple[int, int, int, int] | None:
    """Use a long tile for large, short double-precision products."""
    if (
        dtype == torch.complex128
        and reduction == 8
        and rows >= 2**18
        and cols >= 256
        and rows % 4 == 0
        and cols % 128 == 0
    ):
        # The long single-warp tile with one pipeline stage measured faster
        # than the square two-warp tile for these large, short products.
        return 4, 128, 1, 1
    return None


def _complex128_layout_tile(
    rows: int,
    columns: int,
    reduction: int,
    dtype: torch.dtype,
    right_column_layout: tuple[int, ...],
) -> tuple[int, int, int] | None:
    """Select measured FP64 tiles for large, scattered direct-layout products."""
    if dtype != torch.complex128 or rows * columns < 2**28 or columns % 32 != 0:
        return None
    if reduction == 16 and rows == 16:
        # More physical address sectors benefit from a longer single-warp tile.
        tile_n = 64 if len(right_column_layout) >= 8 and columns % 64 == 0 else 32
        return 16, tile_n, 1
    if reduction == 16 and rows >= 32 and rows % 32 == 0:
        # A 32x32 FP64 tile already fills one warp's useful register budget.
        return 32, 32, 1
    if reduction == 8 and rows == 8 and columns % 64 == 0:
        return 8, 64, 1
    return None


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
                torch.cuda.get_device_properties(left.device).total_memory,
            )
            or _strassen_complex64_enabled(
                batch,
                rows,
                cols,
                k,
                left.dtype,
                torch.cuda.get_device_properties(left.device).total_memory,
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
    if (
        left.is_contiguous()
        and right.is_contiguous()
        and left.dtype == right.dtype
    ):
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
        _interleaved_layout_product[(rows * columns // (tile_m * tile_n),)](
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
            tile_m,
            tile_n,
            num_warps=num_warps,
        )
    elif wide is not None:
        wide_tm, wide_tn, num_warps, num_stages = wide
        _interleaved_layout_product[(rows * columns // (wide_tm * wide_tn),)](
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
            wide_tm,
            wide_tn,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _interleaved_layout_product[(rows * columns // (tm * tn),)](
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
            tm,
            tn,
            num_warps=2 if tm * tn >= 1024 else 1,
        )
    return out.reshape(output_shape).permute(output_order)


def tn_matmul_outer_layout(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    order: tuple[int, ...],
    packed_layout: tuple[int, ...],
) -> torch.Tensor | None:
    """Contract an outer product into a preselected physical layout."""
    if (
        left.dtype not in (torch.complex64, torch.complex128)
        or left.dtype != right.dtype
        or not left.is_cuda
        or not right.is_cuda
        or left.device != right.device
        or len(shape) != len(strides)
    ):
        return None
    batch, rows, reduction = left.shape
    right_batch, right_reduction, cols = right.shape
    if (
        batch != 1
        or right_batch != 1
        or reduction != 1
        or right_reduction != 1
        or rows * cols != prod(shape)
    ):
        return None
    storage = torch.empty(rows * cols, dtype=left.dtype, device=left.device)
    out = torch.as_strided(storage, shape, strides).permute(order)
    tile_plan = (
        _outer_layout_tile_plan(packed_layout, rows * cols, cols)
        if rows * cols >= 2**20
        else None
    )
    if tile_plan is None:
        _narrow_outer_layout_product[(triton.cdiv(rows * cols, 256),)](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(storage),
            cols,
            left.stride(1),
            right.stride(2),
            rows * cols,
            packed_layout,
            256,
            num_warps=8,
            num_stages=1,
        )
    else:
        tile_outputs = tile_plan.tile_rows * tile_plan.tile_cols
        _narrow_outer_layout_tiled_product[(rows * cols // tile_outputs,)](
            torch.view_as_real(left),
            torch.view_as_real(right),
            torch.view_as_real(storage),
            cols,
            left.stride(1),
            right.stride(2),
            rows * cols,
            tile_plan.inverse_layout,
            tile_plan.row_logical_layout,
            tile_plan.col_logical_layout,
            tile_plan.row_physical_layout,
            tile_plan.col_physical_layout,
            tile_plan.tile_rows,
            tile_plan.tile_cols,
            num_warps=8,
            num_stages=1,
        )
    return out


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
