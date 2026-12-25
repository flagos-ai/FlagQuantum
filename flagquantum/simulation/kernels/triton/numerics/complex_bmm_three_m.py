"""Compensated three-product kernels and launch planning for complex BMM."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .complex_bmm_tiles import (
    _load_three_m_tile,
    _store_three_m_tile,
    _three_m_complex128_tile,
    _three_m_complex_product,
    _three_m_grouped_complex128_product,
)

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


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
        p1 = tl.dot(xr, yr, p1, input_precision="tf32x3", out_dtype=a.dtype.element_ty)
        p2 = tl.dot(xi, yi, p2, input_precision="tf32x3", out_dtype=a.dtype.element_ty)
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
        p1 = tl.dot(xr, yr, p1, input_precision="tf32x3", out_dtype=a.dtype.element_ty)
        p2 = tl.dot(xi, yi, p2, input_precision="tf32x3", out_dtype=a.dtype.element_ty)
        p3 = tl.dot(
            xr + xi,
            yr + yi,
            p3,
            input_precision="tf32x3",
            out_dtype=a.dtype.element_ty,
        )
    packed = tl.reshape(tl.join(p1 - p2, p3 - p1 - p2), (tm, 2 * tn))
    offsets = pid_k * (2 * rows * cols) + m[:, None] * (2 * cols) + packed_n[None, :]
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


def _three_m_complex64_tile(
    rows: int,
    cols: int,
    reduction: int,
    dtype: torch.dtype,
) -> tuple[int, int, int, int, int] | None:
    """Select measured compensated three-product tiles for large FP32 products."""
    if dtype != torch.complex64 or reduction % 16 != 0 or rows < 256 or cols < 256:
        return None
    outputs = rows * cols
    if outputs <= 2**18 and reduction >= 512 and rows % 16 == 0 and cols % 64 == 0:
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
    if reduction <= 1024 and base_tiles == 256 and col_tiles >= 2 * row_tiles:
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
    if (tm, tn) == (32, 128) and outputs >= 2**24 and num_pid_m % 64 == 0:
        return 64, 1, (64, num_pid_n, num_pid_m // 64)
    if outputs >= 2**21 and num_pid_m % 64 == 0 and (num_pid_n & (num_pid_n - 1)) == 0:
        return 64, 1, (64, num_pid_n, num_pid_m // 64)
    return 32, 0, (num_pid_m * num_pid_n,)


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


def _launch_three_m_grouped_complex128(
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    inner: int,
) -> None:
    """Launch all packed FP64 inner products as one grouped 3M kernel."""
    tile = _three_m_complex128_tile(inner, inner, inner, left.dtype)
    if tile is None:
        raise RuntimeError(
            "grouped three-product dispatch selected an unsupported tile"
        )
    tm, tn, tk, num_warps, num_stages = tile
    group_m, grid_mode, _ = _three_m_launch_config(inner, inner, tm, tn)
    matrices = int(left.shape[0])
    tiles = (inner // tm) * (inner // tn)
    _three_m_grouped_complex128_product[(matrices * tiles,)](
        torch.view_as_real(left),
        torch.view_as_real(right),
        torch.view_as_real(out),
        inner,
        inner,
        inner,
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
    group_m, _, _ = _three_m_launch_config(rows, cols, tm, tn, prefer_linear=True)
    partial = torch.empty((split_k, rows, cols), dtype=left.dtype, device=left.device)
    _three_m_complex64_splitk_product[((rows // tm) * (cols // tn), split_k)](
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
