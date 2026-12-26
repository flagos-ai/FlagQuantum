"""Async FP64 Gluon tile product with a warp-local interleaved epilogue."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

if TYPE_CHECKING:
    from .._jit import Kernel

    def jit(fn: Callable[..., Any], /) -> Kernel: ...

else:
    jit = gluon.jit


@jit
def _layout_offset(index, packed_layout):  # type: ignore[no-untyped-def]
    offset = 0
    remaining = index
    for axis_index in gl.static_range(len(packed_layout)):
        packed_axis = packed_layout[axis_index]
        dimension = packed_axis & 0xFFFFFFFF
        offset += (remaining % dimension) * (packed_axis >> 32)
        remaining = remaining // dimension
    return offset


@jit
def _fp64_8x64_k8_layout_product(  # type: ignore[no-untyped-def]
    a,
    b,
    out,
    cols,
    reduction,
    left_row_layout,
    left_reduction_layout,
    right_reduction_layout,
    right_column_layout,
    fixed: gl.constexpr,
    tm: gl.constexpr,
    tn: gl.constexpr,
):
    """Contract an 8x64 FP64 tile from eight complex reductions."""
    pid = gl.program_id(0)
    tile_cols = cols // tn
    row_block = pid // tile_cols
    start = pid % tile_cols * tn

    copy_a_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 1],
        threads_per_warp=[4, 8],
        warps_per_cta=[2, 2],
        order=[1, 0],
    )
    copy_b_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[2, 1],
        threads_per_warp=[8, 4],
        warps_per_cta=[1, 4],
        order=[1, 0],
    )
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0],
        warps_per_cta=[1, 4],
        instr_shape=[16, 8],
    )
    lhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mma_layout, k_width=1
    )
    rhs_layout: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mma_layout, k_width=1
    )
    shared_layout: gl.constexpr = gl.NVMMASharedLayout(
        swizzle_byte_width=128,
        element_bitwidth=64,
        rank=2,
        transposed=False,
    )

    smem_a_real = gl.allocate_shared_memory(
        gl.float64, [tm, 2 * fixed], layout=shared_layout
    )
    smem_a_imag = gl.allocate_shared_memory(
        gl.float64, [tm, 2 * fixed], layout=shared_layout
    )
    smem_b = gl.allocate_shared_memory(
        gl.float64, [2 * fixed, tn], layout=shared_layout
    )

    a_m = (
        row_block * tm
        + gl.arange(0, tm, layout=gl.SliceLayout(1, copy_a_layout))[:, None]
    )
    a_pair = gl.arange(0, 2 * fixed, layout=gl.SliceLayout(0, copy_a_layout))[None, :]
    a_base = 2 * (
        _layout_offset(a_m, left_row_layout)
        + _layout_offset(a_pair // 2, left_reduction_layout)
    )
    a_parity = a_pair & 1
    async_copy.async_copy_global_to_shared(smem_a_real, a + a_base + a_parity)
    a_source_pair = a_pair ^ 1
    a_source_base = 2 * (
        _layout_offset(a_m, left_row_layout)
        + _layout_offset(a_source_pair // 2, left_reduction_layout)
    )
    async_copy.async_copy_global_to_shared(
        smem_a_imag, a + a_source_base + (a_source_pair & 1)
    )

    b_pair = gl.arange(0, 2 * fixed, layout=gl.SliceLayout(1, copy_b_layout))[:, None]
    b_n = start + gl.arange(0, tn, layout=gl.SliceLayout(0, copy_b_layout))[None, :]
    b_parity = b_pair & 1
    b_base = 2 * (
        _layout_offset(b_pair // 2, right_reduction_layout)
        + _layout_offset(b_n, right_column_layout)
    )
    async_copy.async_copy_global_to_shared(smem_b, b + b_base + b_parity)
    async_copy.commit_group()
    async_copy.wait_group(0)
    gl.barrier()

    lhs = smem_a_real.load(lhs_layout)
    lhs_swapped = smem_a_imag.load(lhs_layout)
    rhs = smem_b.load(rhs_layout)
    lhs_k = gl.arange(0, 2 * fixed, layout=gl.SliceLayout(0, lhs_layout))[None, :]
    sign = gl.where((lhs_k & 1) == 0, 1.0, -1.0)
    initial = gl.zeros([tm, tn], gl.float64, layout=mma_layout)
    real = mma_v2(lhs * sign, rhs, initial, input_precision="ieee")
    imag = mma_v2(lhs_swapped, rhs, initial, input_precision="ieee")

    packed = gl.reshape(gl.join(real, imag), (tm, 2 * tn))
    # Preserve the fragment's warp ownership while packing each real/imag pair
    # adjacent in registers for coalesced 128-bit stores.
    output_layout: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[0, 1], [4, 0], [0, 64]],
        lane_bases=[[0, 2], [0, 4], [0, 8], [1, 0], [2, 0]],
        warp_bases=[[0, 16], [0, 32]],
        block_bases=[],
        shape=[tm, 2 * tn],
    )
    packed_out = gl.convert_layout(packed, output_layout)
    out_m = (
        row_block * tm
        + gl.arange(0, tm, layout=gl.SliceLayout(1, output_layout))[:, None]
    )
    out_col = (
        start * 2
        + gl.arange(0, 2 * tn, layout=gl.SliceLayout(0, output_layout))[None, :]
    )
    gl.store(out + out_m * (2 * cols) + out_col, packed_out)
