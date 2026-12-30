"""Outer-product kernels and physical layout planning for complex BMM."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, cast

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _layout_offset(
    index: tl.tensor,
    packed_layout: tl.constexpr,
) -> int | tl.tensor:
    """Decode a grouped tensor position without materializing a permutation."""
    offset = 0
    remaining = index
    for axis_index in tl.static_range(len(packed_layout)):
        # Keep the 32-bit mask in constant arithmetic even for zero strides.
        dimension = packed_layout[axis_index] & 0xFFFFFFFF
        stride = packed_layout[axis_index] >> 32
        offset += (remaining % dimension) * stride
        remaining = remaining // dimension
    return offset


@jit(do_not_specialize=["outputs"])
def _narrow_outer_layout_product(
    lhs: tl.tensor,
    rhs: tl.tensor,
    out: tl.tensor,
    cols: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    outputs: int,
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
    outputs: int,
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
        while physical < total_bits and physical_to_logical[physical] == previous + 1:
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
        if low_col_physical != list(range(col_bits)) or low_row_physical != list(
            range(col_bits, block_log)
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


@jit
def _interleaved_layout_product_pair_fma(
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
    """Load interleaved complex64 pairs together and use explicit FP32 FMAs."""
    pid = tl.program_id(0)
    m = pid // (cols // tn) * tm + tl.arange(0, tm)
    start = pid % (cols // tn) * tn
    n = start + tl.arange(0, tn)
    m_offsets = _layout_offset(m, left_row_layout)
    n_offsets = _layout_offset(n, right_column_layout)
    pair = tl.arange(0, 2)
    real = tl.zeros((tm, tn), a.dtype.element_ty)
    imag = tl.zeros((tm, tn), a.dtype.element_ty)
    for i in tl.range(
        fixed if fixed else reduction, loop_unroll_factor=fixed if fixed else 1
    ):
        left_k = _layout_offset(i, left_reduction_layout)
        right_k = _layout_offset(i, right_reduction_layout)
        left_offsets = 2 * (m_offsets + left_k)
        right_offsets = 2 * (right_k + n_offsets)
        left_pairs = tl.load(a + left_offsets[:, None] + pair[None, :])
        right_pairs = tl.load(b + right_offsets[:, None] + pair[None, :])
        ar, ai = tl.split(left_pairs)
        br, bi = tl.split(right_pairs)
        real = tl.fma(ar[:, None], br[None, :], real)
        real = tl.fma(-ai[:, None], bi[None, :], real)
        imag = tl.fma(ar[:, None], bi[None, :], imag)
        imag = tl.fma(ai[:, None], br[None, :], imag)
    idx = m[:, None] * (2 * cols) + (start * 2 + tl.arange(0, 2 * tn))[None, :]
    tl.store(out + idx, tl.reshape(tl.join(real, imag), (tm, tn * 2)))


@jit
def _load_interleaved_complex_pair(
    pointer: tl.tensor,
    offsets: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    """Load real and imaginary components with one vector memory operation."""
    pair = tl.arange(0, 2)
    values = tl.load(pointer + 2 * offsets[:, None] + pair[None, :])
    return cast(tuple[tl.tensor, tl.tensor], tl.split(values))


@jit
def _accumulate_complex_product(
    real: tl.tensor,
    imag: tl.tensor,
    ar: tl.tensor,
    ai: tl.tensor,
    br: tl.tensor,
    bi: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    return (
        real + ar[:, None] * br[None, :] - ai[:, None] * bi[None, :],
        imag + ar[:, None] * bi[None, :] + ai[:, None] * br[None, :],
    )


@jit
def _interleaved_layout_product_pair_load_k8(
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
    """Contract K=8 with paired loads and exact FP64 complex arithmetic."""
    pid = tl.program_id(0)
    tile_columns = cols // tn
    m = pid // tile_columns * tm + tl.arange(0, tm)
    start = pid % tile_columns * tn
    n = start + tl.arange(0, tn)
    m_offsets = _layout_offset(m, left_row_layout)
    n_offsets = _layout_offset(n, right_column_layout)
    real = tl.zeros((tm, tn), a.dtype.element_ty)
    imag = tl.zeros((tm, tn), a.dtype.element_ty)
    for k in tl.static_range(8):
        left_k = _layout_offset(k, left_reduction_layout)
        right_k = _layout_offset(k, right_reduction_layout)
        ar, ai = _load_interleaved_complex_pair(a, m_offsets + left_k)
        br, bi = _load_interleaved_complex_pair(b, right_k + n_offsets)
        real, imag = _accumulate_complex_product(
            real,
            imag,
            ar,
            ai,
            br,
            bi,
        )
    idx = m[:, None] * (2 * cols) + (start * 2 + tl.arange(0, 2 * tn))[None, :]
    tl.store(out + idx, tl.reshape(tl.join(real, imag), (tm, tn * 2)))


@jit
def _interleaved_layout_product_two_dot_k8(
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
    """Compute K=8 complexity with two interleaved K=16 IEEE FP64 dots."""
    pid = tl.program_id(0)
    tile_columns = cols // tn
    m = pid // tile_columns * tm + tl.arange(0, tm)
    start = pid % tile_columns * tn
    n = start + tl.arange(0, tn)
    k = tl.arange(0, 8)
    m_offsets = _layout_offset(m, left_row_layout)
    n_offsets = _layout_offset(n, right_column_layout)
    left_k = _layout_offset(k, left_reduction_layout)
    right_k = _layout_offset(k, right_reduction_layout)
    left_offsets = m_offsets[:, None] + left_k[None, :]
    right_offsets = right_k[:, None] + n_offsets[None, :]
    ar = tl.load(a + 2 * left_offsets)
    ai = tl.load(a + 2 * left_offsets + 1)
    br = tl.load(b + 2 * right_offsets)
    bi = tl.load(b + 2 * right_offsets + 1)
    a_real = tl.interleave(ar, -ai)
    a_imag = tl.interleave(ar, ai)
    b_real = tl.trans(tl.interleave(tl.trans(br), tl.trans(bi)))
    b_imag = tl.trans(tl.interleave(tl.trans(bi), tl.trans(br)))
    real = tl.dot(a_real, b_real, input_precision="ieee", out_dtype=tl.float64)
    imag = tl.dot(a_imag, b_imag, input_precision="ieee", out_dtype=tl.float64)
    idx = m[:, None] * (2 * cols) + (start * 2 + tl.arange(0, 2 * tn))[None, :]
    tl.store(out + idx, tl.reshape(tl.join(real, imag), (tm, tn * 2)))
