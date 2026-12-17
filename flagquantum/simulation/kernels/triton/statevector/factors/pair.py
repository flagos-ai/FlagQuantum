"""Apply two disjoint CUDA two-qubit factors in a single state pass."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..tiles.inplace import _pack_complex, _unpack_complex


@triton.jit
def _mix_four(real, imag, matrix, row: tl.constexpr, block: tl.constexpr):
    out_real = tl.full((block,), 0, tl.float32)
    out_imag = tl.full((block,), 0, tl.float32)
    for column in tl.static_range(4):
        offset = 2 * (row * 4 + column)
        mr = tl.load(matrix + offset)
        mi = tl.load(matrix + offset + 1)
        out_real += mr * real[column] - mi * imag[column]
        out_imag += mr * imag[column] + mi * real[column]
    return out_real, out_imag


@triton.jit(do_not_specialize=["groups", "a", "b", "c", "d"])
def _apply_factor_pair(
    state, left, right, output, groups, a, b, c, d, block: tl.constexpr
):
    group = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = group < groups
    low = tl.minimum(tl.minimum(a, b), tl.minimum(c, d))
    high = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
    mid_left = tl.maximum(tl.minimum(a, b), tl.minimum(c, d))
    mid_right = tl.minimum(tl.maximum(a, b), tl.maximum(c, d))
    ordered = (
        low,
        tl.minimum(mid_left, mid_right),
        tl.maximum(mid_left, mid_right),
        high,
    )
    base = group
    for position in tl.static_range(4):
        mask = (1 << ordered[position]) - 1
        base = (base & mask) | ((base & ~mask) << 1)

    lhs = ()
    rhs = ()
    for lane in tl.static_range(4):
        lhs += ((((lane >> 1) & 1) << a) | ((lane & 1) << b),)
        rhs += ((((lane >> 1) & 1) << c) | ((lane & 1) << d),)

    # Hold the 16 input amplitudes in registers, grouped into columns of the
    # right factor. Apply the left factor down each column, then the right
    # factor across the resulting row.
    real = ()
    imag = ()
    for column in tl.static_range(4):
        column_real = ()
        column_imag = ()
        for row in tl.static_range(4):
            amplitude = tl.load(state + (base | lhs[row] | rhs[column]), valid, 0)
            ar, ai = _unpack_complex(amplitude)
            column_real += (ar,)
            column_imag += (ai,)
        real += (column_real,)
        imag += (column_imag,)

    for row in tl.static_range(4):
        mixed_real = ()
        mixed_imag = ()
        for column in tl.static_range(4):
            ar, ai = _mix_four(real[column], imag[column], left, row, block)
            mixed_real += (ar,)
            mixed_imag += (ai,)
        for column in tl.static_range(4):
            ar, ai = _mix_four(mixed_real, mixed_imag, right, column, block)
            tl.store(
                output + (base | lhs[row] | rhs[column]), _pack_complex(ar, ai), valid
            )


def launch_factor_pair(
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, torch.Tensor],
    qubits: tuple[tuple[int, ...], tuple[int, ...]],
) -> torch.Tensor:
    output = torch.empty_like(state)
    n_qubits = state.numel().bit_length() - 1
    a, b, c, d = (n_qubits - 1 - wire for operands in qubits for wire in operands)
    groups = state.numel() // 16
    block = 128
    left, right = matrices
    _apply_factor_pair[(triton.cdiv(groups, block),)](
        state.view(torch.uint64),
        torch.view_as_real(left),
        torch.view_as_real(right),
        output.view(torch.uint64),
        groups,
        a,
        b,
        c,
        d,
        block=block,
    )
    return output
