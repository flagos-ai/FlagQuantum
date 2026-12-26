"""Fused one/two-qubit forward-tangent kernels for the generic QNG driver."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flagquantum.simulation.kernels.triton.statevector._indexing import (
    _insert_zero_bit,
)


@triton.jit  # type: ignore[untyped-decorator]
def _forward_1q_kernel(  # type: ignore[no-untyped-def]
    state_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    combo_ptr,
    parameter_lane,
    scale,
    bit: tl.constexpr,
    size: tl.constexpr,
    block: tl.constexpr,
) -> None:
    pairs = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.program_id(1)
    mask = pairs < size // 2
    index0 = _insert_zero_bit(pairs, bit)
    index1 = index0 | (1 << bit)
    offset = lane * size
    x0r = tl.load(state_ptr + 2 * (offset + index0), mask=mask, other=0.0)
    x0i = tl.load(state_ptr + 2 * (offset + index0) + 1, mask=mask, other=0.0)
    x1r = tl.load(state_ptr + 2 * (offset + index1), mask=mask, other=0.0)
    x1i = tl.load(state_ptr + 2 * (offset + index1) + 1, mask=mask, other=0.0)
    c = tl.load(cos_ptr)
    s = tl.load(sin_ptr)
    c00 = tl.load(combo_ptr)
    c00i = tl.load(combo_ptr + 1)
    c01 = tl.load(combo_ptr + 2)
    c01i = tl.load(combo_ptr + 3)
    c10 = tl.load(combo_ptr + 4)
    c10i = tl.load(combo_ptr + 5)
    c11 = tl.load(combo_ptr + 6)
    c11i = tl.load(combo_ptr + 7)
    u00r = c + s * c00
    u00i = s * c00i
    u01r = s * c01
    u01i = s * c01i
    u10r = s * c10
    u10i = s * c10i
    u11r = c + s * c11
    u11i = s * c11i
    y0r = u00r * x0r - u00i * x0i + u01r * x1r - u01i * x1i
    y0i = u00r * x0i + u00i * x0r + u01r * x1i + u01i * x1r
    y1r = u10r * x0r - u10i * x0i + u11r * x1r - u11i * x1i
    y1i = u10r * x0i + u10i * x0r + u11r * x1i + u11i * x1r

    p0r = tl.load(state_ptr + 2 * index0, mask=mask, other=0.0)
    p0i = tl.load(state_ptr + 2 * index0 + 1, mask=mask, other=0.0)
    p1r = tl.load(state_ptr + 2 * index1, mask=mask, other=0.0)
    p1i = tl.load(state_ptr + 2 * index1 + 1, mask=mask, other=0.0)
    dc = 0.5 * c * scale
    ds = -0.5 * s * scale
    d00r = ds + dc * c00
    d00i = dc * c00i
    d01r = dc * c01
    d01i = dc * c01i
    d10r = dc * c10
    d10i = dc * c10i
    d11r = ds + dc * c11
    d11i = dc * c11i
    selected = lane == parameter_lane
    y0r += tl.where(selected, d00r * p0r - d00i * p0i + d01r * p1r - d01i * p1i, 0.0)
    y0i += tl.where(selected, d00r * p0i + d00i * p0r + d01r * p1i + d01i * p1r, 0.0)
    y1r += tl.where(selected, d10r * p0r - d10i * p0i + d11r * p1r - d11i * p1i, 0.0)
    y1i += tl.where(selected, d10r * p0i + d10i * p0r + d11r * p1i + d11i * p1r, 0.0)
    tl.store(out_ptr + 2 * (offset + index0), y0r, mask=mask)
    tl.store(out_ptr + 2 * (offset + index0) + 1, y0i, mask=mask)
    tl.store(out_ptr + 2 * (offset + index1), y1r, mask=mask)
    tl.store(out_ptr + 2 * (offset + index1) + 1, y1i, mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _forward_2q_kernel(  # type: ignore[no-untyped-def]
    state_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    combo_ptr,
    parameter_lane,
    scale,
    first_bit: tl.constexpr,
    second_bit: tl.constexpr,
    size: tl.constexpr,
    block: tl.constexpr,
) -> None:
    groups = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.program_id(1)
    mask = groups < size // 4
    low: tl.constexpr = min(first_bit, second_bit)
    high: tl.constexpr = max(first_bit, second_bit)
    base0 = _insert_zero_bit(_insert_zero_bit(groups, low), high)
    index00 = lane * size + base0
    index01 = index00 + (1 << second_bit)
    index10 = index00 + (1 << first_bit)
    index11 = index10 + (1 << second_bit)
    x00r = tl.load(state_ptr + 2 * index00, mask=mask, other=0.0)
    x00i = tl.load(state_ptr + 2 * index00 + 1, mask=mask, other=0.0)
    x01r = tl.load(state_ptr + 2 * index01, mask=mask, other=0.0)
    x01i = tl.load(state_ptr + 2 * index01 + 1, mask=mask, other=0.0)
    x10r = tl.load(state_ptr + 2 * index10, mask=mask, other=0.0)
    x10i = tl.load(state_ptr + 2 * index10 + 1, mask=mask, other=0.0)
    x11r = tl.load(state_ptr + 2 * index11, mask=mask, other=0.0)
    x11i = tl.load(state_ptr + 2 * index11 + 1, mask=mask, other=0.0)
    p00r = tl.load(state_ptr + 2 * base0, mask=mask, other=0.0)
    p00i = tl.load(state_ptr + 2 * base0 + 1, mask=mask, other=0.0)
    p01r = tl.load(state_ptr + 2 * (base0 + (1 << second_bit)), mask=mask, other=0.0)
    p01i = tl.load(
        state_ptr + 2 * (base0 + (1 << second_bit)) + 1, mask=mask, other=0.0
    )
    p10r = tl.load(state_ptr + 2 * (base0 + (1 << first_bit)), mask=mask, other=0.0)
    p10i = tl.load(state_ptr + 2 * (base0 + (1 << first_bit)) + 1, mask=mask, other=0.0)
    p11r = tl.load(
        state_ptr + 2 * (base0 + (1 << first_bit) + (1 << second_bit)),
        mask=mask,
        other=0.0,
    )
    p11i = tl.load(
        state_ptr + 2 * (base0 + (1 << first_bit) + (1 << second_bit)) + 1,
        mask=mask,
        other=0.0,
    )
    c = tl.load(cos_ptr)
    s = tl.load(sin_ptr)
    dc = 0.5 * c * scale
    ds = -0.5 * s * scale
    selected = lane == parameter_lane
    xs_r = (x00r, x01r, x10r, x11r)
    xs_i = (x00i, x01i, x10i, x11i)
    ps_r = (p00r, p01r, p10r, p11r)
    ps_i = (p00i, p01i, p10i, p11i)
    out_idx = (index00, index01, index10, index11)
    for row in tl.static_range(4):
        rr = tl.zeros((block,), dtype=tl.float32)
        ri = tl.zeros((block,), dtype=tl.float32)
        dr = tl.zeros((block,), dtype=tl.float32)
        di = tl.zeros((block,), dtype=tl.float32)
        for col in tl.static_range(4):
            q = row * 4 + col
            cr = tl.load(combo_ptr + 2 * q)
            ci = tl.load(combo_ptr + 2 * q + 1)
            ur = s * cr + (c if row == col else 0.0)
            ui = s * ci
            rr += ur * xs_r[col] - ui * xs_i[col]
            ri += ur * xs_i[col] + ui * xs_r[col]
            dur = dc * cr + (ds if row == col else 0.0)
            dui = dc * ci
            dr += dur * ps_r[col] - dui * ps_i[col]
            di += dur * ps_i[col] + dui * ps_r[col]
        tl.store(
            out_ptr + 2 * out_idx[row], rr + tl.where(selected, dr, 0.0), mask=mask
        )
        tl.store(
            out_ptr + 2 * out_idx[row] + 1, ri + tl.where(selected, di, 0.0), mask=mask
        )


def fused_1q(
    state: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    combo: torch.Tensor,
    parameter_lane: int,
    scale: float,
    bit: int,
) -> torch.Tensor:
    batch, size = state.shape
    out = torch.empty_like(state)
    block = 256
    grid = (triton.cdiv(size // 2, block), batch)
    _forward_1q_kernel[grid](
        torch.view_as_real(state),
        torch.view_as_real(out),
        cos,
        sin,
        torch.view_as_real(combo),
        parameter_lane,
        float(scale),
        bit=bit,
        size=size,
        block=block,
        num_warps=4,
    )
    return out


def fused_2q(
    state: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    combo: torch.Tensor,
    parameter_lane: int,
    scale: float,
    first_bit: int,
    second_bit: int,
) -> torch.Tensor:
    batch, size = state.shape
    out = torch.empty_like(state)
    block = 256
    grid = (triton.cdiv(size // 4, block), batch)
    _forward_2q_kernel[grid](
        torch.view_as_real(state),
        torch.view_as_real(out),
        cos,
        sin,
        torch.view_as_real(combo),
        parameter_lane,
        float(scale),
        first_bit=first_bit,
        second_bit=second_bit,
        size=size,
        block=block,
        num_warps=4,
    )
    return out


@triton.jit  # type: ignore[untyped-decorator]
def _static_1q_kernel(  # type: ignore[no-untyped-def]
    state_ptr,
    out_ptr,
    matrix_ptr,
    bit: tl.constexpr,
    size: tl.constexpr,
    block: tl.constexpr,
) -> None:
    pairs = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.program_id(1)
    mask = pairs < size // 2
    index0 = _insert_zero_bit(pairs, bit)
    index1 = index0 | (1 << bit)
    offset = lane * size
    x0r = tl.load(state_ptr + 2 * (offset + index0), mask=mask, other=0.0)
    x0i = tl.load(state_ptr + 2 * (offset + index0) + 1, mask=mask, other=0.0)
    x1r = tl.load(state_ptr + 2 * (offset + index1), mask=mask, other=0.0)
    x1i = tl.load(state_ptr + 2 * (offset + index1) + 1, mask=mask, other=0.0)
    u00r = tl.load(matrix_ptr)
    u00i = tl.load(matrix_ptr + 1)
    u01r = tl.load(matrix_ptr + 2)
    u01i = tl.load(matrix_ptr + 3)
    u10r = tl.load(matrix_ptr + 4)
    u10i = tl.load(matrix_ptr + 5)
    u11r = tl.load(matrix_ptr + 6)
    u11i = tl.load(matrix_ptr + 7)
    y0r = u00r * x0r - u00i * x0i + u01r * x1r - u01i * x1i
    y0i = u00r * x0i + u00i * x0r + u01r * x1i + u01i * x1r
    y1r = u10r * x0r - u10i * x0i + u11r * x1r - u11i * x1i
    y1i = u10r * x0i + u10i * x0r + u11r * x1i + u11i * x1r
    tl.store(out_ptr + 2 * (offset + index0), y0r, mask=mask)
    tl.store(out_ptr + 2 * (offset + index0) + 1, y0i, mask=mask)
    tl.store(out_ptr + 2 * (offset + index1), y1r, mask=mask)
    tl.store(out_ptr + 2 * (offset + index1) + 1, y1i, mask=mask)


@triton.jit  # type: ignore[untyped-decorator]
def _static_2q_kernel(  # type: ignore[no-untyped-def]
    state_ptr,
    out_ptr,
    matrix_ptr,
    first_bit: tl.constexpr,
    second_bit: tl.constexpr,
    size: tl.constexpr,
    block: tl.constexpr,
) -> None:
    groups = tl.program_id(0) * block + tl.arange(0, block)
    lane = tl.program_id(1)
    mask = groups < size // 4
    low: tl.constexpr = min(first_bit, second_bit)
    high: tl.constexpr = max(first_bit, second_bit)
    base0 = _insert_zero_bit(_insert_zero_bit(groups, low), high)
    index00 = lane * size + base0
    index01 = index00 + (1 << second_bit)
    index10 = index00 + (1 << first_bit)
    index11 = index10 + (1 << second_bit)
    x00r = tl.load(state_ptr + 2 * index00, mask=mask, other=0.0)
    x00i = tl.load(state_ptr + 2 * index00 + 1, mask=mask, other=0.0)
    x01r = tl.load(state_ptr + 2 * index01, mask=mask, other=0.0)
    x01i = tl.load(state_ptr + 2 * index01 + 1, mask=mask, other=0.0)
    x10r = tl.load(state_ptr + 2 * index10, mask=mask, other=0.0)
    x10i = tl.load(state_ptr + 2 * index10 + 1, mask=mask, other=0.0)
    x11r = tl.load(state_ptr + 2 * index11, mask=mask, other=0.0)
    x11i = tl.load(state_ptr + 2 * index11 + 1, mask=mask, other=0.0)
    xs_r = (x00r, x01r, x10r, x11r)
    xs_i = (x00i, x01i, x10i, x11i)
    out_idx = (index00, index01, index10, index11)
    for row in tl.static_range(4):
        rr = tl.zeros((block,), dtype=tl.float32)
        ri = tl.zeros((block,), dtype=tl.float32)
        for col in tl.static_range(4):
            q = row * 4 + col
            ur = tl.load(matrix_ptr + 2 * q)
            ui = tl.load(matrix_ptr + 2 * q + 1)
            rr += ur * xs_r[col] - ui * xs_i[col]
            ri += ur * xs_i[col] + ui * xs_r[col]
        tl.store(out_ptr + 2 * out_idx[row], rr, mask=mask)
        tl.store(out_ptr + 2 * out_idx[row] + 1, ri, mask=mask)


def static_1q(state: torch.Tensor, matrix: torch.Tensor, bit: int) -> torch.Tensor:
    batch, size = state.shape
    out = torch.empty_like(state)
    block = 256
    _static_1q_kernel[(triton.cdiv(size // 2, block), batch)](
        torch.view_as_real(state),
        torch.view_as_real(out),
        torch.view_as_real(matrix),
        bit=bit,
        size=size,
        block=block,
        num_warps=4,
    )
    return out


def static_2q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    first_bit: int,
    second_bit: int,
) -> torch.Tensor:
    batch, size = state.shape
    out = torch.empty_like(state)
    block = 256
    _static_2q_kernel[(triton.cdiv(size // 4, block), batch)](
        torch.view_as_real(state),
        torch.view_as_real(out),
        torch.view_as_real(matrix),
        first_bit=first_bit,
        second_bit=second_bit,
        size=size,
        block=block,
        num_warps=4,
    )
    return out
