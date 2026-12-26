"""Specialized Triton kernels and tile selectors for complex matrix products."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit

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
        (reduction + _SPLIT_DOT_BLOCK_K - 1) // _SPLIT_DOT_BLOCK_K,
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
def _three_m_grouped_complex128_product(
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
    """Contract packed FP64 matrices in one launch with the existing 3M tile.

    ``a``, ``b`` and ``out`` have a leading matrix dimension followed by
    ``rows x cols`` complex entries.  Flattening the matrix and tile indices
    keeps every tile's arithmetic identical to the single-product kernel while
    removing repeated launch gaps and tail-wave imbalance across the 49
    Strassen inner products.
    """
    pid = tl.program_id(0)
    num_pid_m: tl.constexpr = rows // tm
    num_pid_n: tl.constexpr = cols // tn
    tiles: tl.constexpr = num_pid_m * num_pid_n
    matrix = pid // tiles
    local = pid - matrix * tiles
    if grid_mode == 1:
        pid_inner = local % group_m
        remainder = local // group_m
        pid_n = remainder % num_pid_n
        pid_outer = remainder // num_pid_n
        pid_m = pid_outer * group_m + pid_inner
    else:
        pids_per_group: tl.constexpr = group_m * num_pid_n
        group_id = local // pids_per_group
        first_pid_m = group_id * group_m
        group_size_m = num_pid_m - group_id * group_m
        group_size_m = tl.minimum(group_size_m, group_m)
        within_group = local % pids_per_group
        pid_m = first_pid_m + within_group % group_size_m
        pid_n = within_group // group_size_m

    matrix_stride: tl.constexpr = 2 * rows * cols
    a_base = matrix * matrix_stride
    b_base = matrix * matrix_stride
    c_base = matrix * matrix_stride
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
            a + a_base,
            m[:, None] * a_row_stride + ka[None, :],
        )
        y = _load_three_m_tile(
            b + b_base,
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
    _store_three_m_tile(out + c_base, offsets, packed)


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
    """Select Karatsuba 3M tiles for packed FP64 products.

    cuTensorNet's FP64 contractions switch to a three-product kernel from
    reduction 768 upward on the measured shapes, while its 512 reduction uses
    an exact four-product kernel.  Restricting three-product dispatch to this
    regime keeps precision behaviour aligned with the vendor baseline.

    Short-row products need smaller tiles than square products.  Paired A800
    measurements keep roughly 512 CTAs in flight: 16x32 for smaller outputs,
    32x64 once there are at least 2**19 outputs, and 64x16 for wider row
    counts with at most 4096 columns.
    """
    if (
        dtype != torch.complex128
        or reduction < 768
        or reduction % 16 != 0
        or cols < 256
    ):
        return None
    if rows < 256:
        if rows >= 128 and cols <= 4096 and rows % 64 == 0 and cols % 16 == 0:
            return 64, 16, 16, 4, 3
        if rows >= 32 and rows * cols >= 2**19 and rows % 32 == 0 and cols % 64 == 0:
            return 32, 64, 16, 4, 3
        if rows % 16 == 0 and cols % 32 == 0:
            return 16, 32, 16, 4, 3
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
    if dtype != torch.complex128:
        return None
    outputs = rows * columns
    if outputs < 2**28:
        # Medium strip-shaped products are launch-latency and memory-sector
        # bound. Stretching along the long output axis keeps one warp busy
        # without the register pressure of a multi-warp square tile.
        if reduction == 8:
            if rows == 8 and columns >= 2**16 and columns % 64 == 0:
                return 8, 64, 1
            if columns == 8 and rows >= 2**16 and rows % 64 == 0:
                return 64, 4, 1
        if reduction == 4:
            if rows == 4 and columns >= 2**16 and columns % 32 == 0:
                return 4, 32, 1
            if columns == 4 and rows >= 2**16 and rows % 32 == 0:
                return 32, 4, 1
        return None
    if columns % 32 != 0:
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


def _complex64_layout_tile(
    rows: int,
    columns: int,
    reduction: int,
    dtype: torch.dtype,
) -> tuple[int, int, int] | None:
    """Select measured FP32 tiles for large strip-shaped direct-layout products.

    Square 8x8 and 16x16 tiles under-utilize the memory pipeline when one
    output dimension is only one or two groups wide and the other is huge.
    The measured single-warp tiles below stretch along the long output axis
    while keeping enough programs to occupy the GPU.
    """
    if dtype != torch.complex64 or rows * columns < 2**18:
        return None
    if reduction not in (8, 16) or reduction != min(rows, columns):
        return None
    if rows >= columns:
        if columns == 8 and rows >= 2**16 and rows % 64 == 0:
            return 64, 4, 1
        if columns == 16 and rows >= 2**16 and rows % 64 == 0:
            return 64, 8, 1
    else:
        if rows == 8 and columns >= 2**16 and columns % 32 == 0:
            return 8, 32, 1
        if rows == 16 and columns >= 2**16 and columns % 64 == 0:
            return 8, 64, 1
    return None
