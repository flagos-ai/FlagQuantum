"""Guarded FP16x3 complex64 fast path."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .complex_bmm_three_m import _three_m_complex64_tile, _three_m_launch_config

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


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
def _guarded_power_of_two_scales(
    max_bits: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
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
def _guarded_split_fp16(value: tl.tensor) -> tuple[tl.tensor, tl.tensor]:
    """Split a block-scaled FP32 tile into an FP16 high/low expansion."""
    high = value.to(tl.float16)
    low = ((value - high.to(tl.float32)) * 2048.0).to(tl.float16)
    return high, low


_GUARDED_FP16X3_RESIDUAL_MARGIN = 2.0e-5
_GUARDED_FP16X3_UNCERTAIN_MARGIN = 0.05


@jit
def _initialize_guard_state(state: tl.tensor, stats: tl.tensor) -> None:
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
    min_normal_bits: tl.constexpr = 0x00800000
    inf_bits: tl.constexpr = 0x7F800000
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
            local_max_bits = tl.maximum(local_max_bits, tl.max(tile_max_bits, axis=0))
            subnormal = (
                ((real_bits > 0) & (real_bits < min_normal_bits))
                | ((imag_bits > 0) & (imag_bits < min_normal_bits))
            ).to(tl.int32)
            local_subnormal = tl.maximum(
                local_subnormal,
                tl.max(tl.max(subnormal, axis=1), axis=0),
            )
            nonfinite = ((real_bits >= inf_bits) | (imag_bits >= inf_bits)).to(tl.int32)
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
            local_max_bits = tl.maximum(local_max_bits, tl.max(tile_max_bits, axis=0))
            subnormal = (
                ((real_bits > 0) & (real_bits < min_normal_bits))
                | ((imag_bits > 0) & (imag_bits < min_normal_bits))
            ).to(tl.int32)
            local_subnormal = tl.maximum(
                local_subnormal,
                tl.max(tl.max(subnormal, axis=0), axis=0),
            )
            nonfinite = ((real_bits >= inf_bits) | (imag_bits >= inf_bits)).to(tl.int32)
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
        a_mask & (tl.abs(a_scaled) > 0.0) & (tl.abs(a_scaled) < 6.103515625e-05)
    )
    tl.atomic_add(
        stats,
        tl.sum(tl.where(a_mask, a_scaled * a_scaled, 0.0), axis=0),
    )
    tl.atomic_add(
        stats + 2,
        tl.sum(
            tl.where(a_mask & (a_subnormal == 0), a_delta * a_delta, 0.0),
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
        b_mask & (tl.abs(b_scaled) > 0.0) & (tl.abs(b_scaled) < 6.103515625e-05)
    )
    tl.atomic_add(
        stats + 1,
        tl.sum(tl.where(b_mask, b_scaled * b_scaled, 0.0), axis=0),
    )
    tl.atomic_add(
        stats + 3,
        tl.sum(
            tl.where(b_mask & (b_subnormal == 0), b_delta * b_delta, 0.0),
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
        d1_low = tl.dot(xr_hi, yr_lo, out_dtype=tl.float32) + tl.dot(
            xr_lo, yr_hi, out_dtype=tl.float32
        )
        d2_low = tl.dot(xi_hi, yi_lo, out_dtype=tl.float32) + tl.dot(
            xi_lo, yi_hi, out_dtype=tl.float32
        )
        d3_low = tl.dot(xs_hi, ys_lo, out_dtype=tl.float32) + tl.dot(
            xs_lo, ys_hi, out_dtype=tl.float32
        )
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
            left_offsets = m[:, None] * a_row_stride + 2 * k[None, :]
            right_offsets = k[:, None] * b_row_stride + 2 * n[None, :]
            left_mask = m_valid[:, None] & k_valid[None, :]
            right_mask = k_valid[:, None] & n_valid[None, :]
            ar = tl.load(a + left_offsets, mask=left_mask, other=0.0)
            ai = tl.load(a + left_offsets + 1, mask=left_mask, other=0.0)
            br = tl.load(b + right_offsets, mask=right_mask, other=0.0)
            bi = tl.load(b + right_offsets + 1, mask=right_mask, other=0.0)
            real += tl.dot(ar, br, input_precision="ieee", out_dtype=tl.float32)
            real -= tl.dot(ai, bi, input_precision="ieee", out_dtype=tl.float32)
            imag += tl.dot(ar, bi, input_precision="ieee", out_dtype=tl.float32)
            imag += tl.dot(ai, br, input_precision="ieee", out_dtype=tl.float32)
        output = tl.reshape(tl.join(real, imag), (tm, tn * 2))
        output_offsets = (
            m[:, None] * (2 * cols)
            + 2 * tl.program_id(1) * tn
            + tl.arange(0, 2 * tn)[None, :]
        )
        output_mask = (m[:, None] < rows) & (
            2 * tl.program_id(1) * tn + tl.arange(0, 2 * tn)[None, :] < 2 * cols
        )
        tl.store(out + output_offsets, output, mask=output_mask)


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
    if not (left.is_cuda and left.device == right.device and left.device == out.device):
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
    total_memory = (
        torch.get_device_module(left.device)
        .get_device_properties(left.device)
        .total_memory
    )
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
    tm, tn, tk, num_warps, num_stages = _GUARDED_FP16X3_TILE if tile is None else tile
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
    scaled_a = torch.empty((rows, a_width), dtype=torch.float32, device=left.device)
    scaled_b = torch.empty(
        (reduction, b_width), dtype=torch.float32, device=left.device
    )
    block = 2048
    _prescale_pair_with_stats[(triton.cdiv(max(a_count, b_count), block),)](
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
