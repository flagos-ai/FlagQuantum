"""Batched tiny contiguous complex contractions for wavefront replay."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from ...kernels.triton._jit import jit
else:
    from triton import jit


@jit
def _layout_offset(index: tl.tensor, packed_layout: tl.constexpr) -> int | tl.tensor:
    offset = 0
    remaining = index
    for axis_index in tl.static_range(len(packed_layout)):
        packed_axis = packed_layout[axis_index]
        dimension = packed_axis & 0xFFFFFFFF
        offset += (remaining % dimension) * (packed_axis >> 32)
        remaining = remaining // dimension
    return offset


@jit(do_not_specialize=["batch", "rows", "cols", "reduction"])
def _batched_narrow_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    batch: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    block: tl.constexpr,
    fixed: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    output_per_batch = rows * cols
    valid = index < batch * output_per_batch
    b = index // output_per_batch
    local = index - b * output_per_batch
    row = local // cols
    col = local - row * cols
    left_base = (b * rows + row) * reduction
    right_base = b * reduction * cols + col
    real = tl.zeros((block,), lhs.dtype.element_ty)
    imag = tl.zeros((block,), lhs.dtype.element_ty)
    for k in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        ia = 2 * (left_base + k)
        ib = 2 * (right_base + k * cols)
        ar = tl.load(lhs + ia, valid, 0.0)
        ai = tl.load(lhs + ia + 1, valid, 0.0)
        br = tl.load(rhs + ib, valid, 0.0)
        bi = tl.load(rhs + ib + 1, valid, 0.0)
        real += ar * br - ai * bi
        imag += ar * bi + ai * br
    tl.store(out + 2 * index, real, valid)
    tl.store(out + 2 * index + 1, imag, valid)


@jit(
    do_not_specialize=[
        "batch",
        "rows",
        "cols",
        "reduction",
        "left_batch_stride",
        "right_batch_stride",
    ]
)
def _batched_narrow_direct_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    left_indices: tl.tensor,
    right_indices: tl.tensor,
    batch: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    reduction: tl.tensor,
    left_batch_stride: tl.tensor,
    right_batch_stride: tl.tensor,
    left_layout: tl.constexpr,
    right_layout: tl.constexpr,
    left_direct: tl.constexpr,
    right_direct: tl.constexpr,
    left_address_table: tl.constexpr,
    right_address_table: tl.constexpr,
    block: tl.constexpr,
    fixed: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    output_per_batch = rows * cols
    valid = index < batch * output_per_batch
    b = index // output_per_batch
    local = index - b * output_per_batch
    row = local // cols
    col = local - row * cols
    left_pointer = lhs
    if left_direct:
        if left_address_table:
            left_pointer = tl.load(left_indices + b, valid, 0).to(
                tl.pointer_type(lhs.dtype.element_ty)
            )
            left_base = 0
        else:
            source = tl.load(left_indices + b, valid, 0).to(tl.int64)
            left_base = source * left_batch_stride
    else:
        left_base = b.to(tl.int64) * rows * reduction
    right_pointer = rhs
    if right_direct:
        if right_address_table:
            right_pointer = tl.load(right_indices + b, valid, 0).to(
                tl.pointer_type(rhs.dtype.element_ty)
            )
            right_base = 0
        else:
            source = tl.load(right_indices + b, valid, 0).to(tl.int64)
            right_base = source * right_batch_stride
    else:
        right_base = b.to(tl.int64) * reduction * cols
    real = tl.zeros((block,), lhs.dtype.element_ty)
    imag = tl.zeros((block,), lhs.dtype.element_ty)
    for k in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        if left_direct:
            left_local = _layout_offset(row * reduction + k, left_layout)
            left_offset = left_base + left_local
        else:
            left_offset = left_base + row * reduction + k
        if right_direct:
            right_local = _layout_offset(k * cols + col, right_layout)
            right_offset = right_base + right_local
        else:
            right_offset = right_base + k * cols + col
        ia = 2 * left_offset
        ib = 2 * right_offset
        ar = tl.load(left_pointer + ia, valid, 0.0)
        ai = tl.load(left_pointer + ia + 1, valid, 0.0)
        br = tl.load(right_pointer + ib, valid, 0.0)
        bi = tl.load(right_pointer + ib + 1, valid, 0.0)
        real += ar * br - ai * bi
        imag += ar * bi + ai * br
    tl.store(out + 2 * index, real, valid)
    tl.store(out + 2 * index + 1, imag, valid)


def launch_batched_narrow_product(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
) -> None:
    """Launch one kernel over ``batch`` contiguous complex matrices."""
    outputs = batch * rows * cols
    block = 32 if outputs <= 32 else min(256, triton.next_power_of_2(outputs))
    fixed = 2 if reduction == 2 else 0
    _batched_narrow_product[(triton.cdiv(outputs, block),)](
        lhs,
        rhs,
        out,
        batch,
        rows,
        cols,
        reduction,
        block=block,
        fixed=fixed,
        num_warps=block // 32,
    )


def launch_batched_narrow_direct_product(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
    left_indices: torch.Tensor,
    right_indices: torch.Tensor,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    left_batch_stride: int,
    right_batch_stride: int,
    left_layout: tuple[int, ...],
    right_layout: tuple[int, ...],
    left_direct: bool,
    right_direct: bool,
    left_address_table: bool,
    right_address_table: bool,
) -> None:
    """Launch a batch that reads selected rows from strided source views."""
    outputs = batch * rows * cols
    block = 32 if outputs <= 32 else min(256, triton.next_power_of_2(outputs))
    fixed = 2 if reduction == 2 else 0
    _batched_narrow_direct_product[(triton.cdiv(outputs, block),)](
        torch.view_as_real(lhs),
        torch.view_as_real(rhs),
        torch.view_as_real(out),
        left_indices,
        right_indices,
        batch,
        rows,
        cols,
        reduction,
        left_batch_stride,
        right_batch_stride,
        left_layout,
        right_layout,
        left_direct,
        right_direct,
        left_address_table,
        right_address_table,
        block=block,
        fixed=fixed,
        num_warps=block // 32,
    )
