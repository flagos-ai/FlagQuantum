"""Core Triton kernels for complex batched matrix multiplication."""

from __future__ import annotations

from typing import TYPE_CHECKING

import triton.language as tl

from .complex_bmm_outer_layout import _layout_offset

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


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
