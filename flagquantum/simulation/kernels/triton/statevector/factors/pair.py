"""Apply two disjoint CUDA two-qubit factors in a single state pass."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from ..tiles.inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _mix_four(
    real: tl.tensor,
    imag: tl.tensor,
    matrix: tl.tensor,
    row: tl.constexpr,
    block: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    out_real = tl.full((block,), 0, tl.float32)
    out_imag = tl.full((block,), 0, tl.float32)
    for column in tl.static_range(4):
        offset = 2 * (row * 4 + column)
        mr = tl.load(matrix + offset)
        mi = tl.load(matrix + offset + 1)
        out_real += mr * real[column] - mi * imag[column]
        out_imag += mr * imag[column] + mi * real[column]
    return out_real, out_imag


@jit(do_not_specialize=["groups", "a", "b", "c", "d"])
def _apply_factor_pair(
    state: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    output: tl.tensor,
    groups: tl.tensor,
    a: tl.tensor,
    b: tl.tensor,
    c: tl.tensor,
    d: tl.tensor,
    block: tl.constexpr,
) -> None:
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

    lhs = ()  # type: tuple[tl.tensor, ...]
    rhs = ()  # type: tuple[tl.tensor, ...]
    for lane in tl.static_range(4):
        lhs += ((((lane >> 1) & 1) << a) | ((lane & 1) << b),)
        rhs += ((((lane >> 1) & 1) << c) | ((lane & 1) << d),)

    # Hold the 16 input amplitudes in registers, grouped into columns of the
    # right factor. Apply the left factor down each column, then the right
    # factor across the resulting row.
    real = ()  # type: tuple[tl.tensor, ...]
    imag = ()  # type: tuple[tl.tensor, ...]
    for column in tl.static_range(4):
        column_real = ()  # type: tuple[tl.tensor, ...]
        column_imag = ()  # type: tuple[tl.tensor, ...]
        for row in tl.static_range(4):
            amplitude = tl.load(state + (base | lhs[row] | rhs[column]), valid, 0)
            ar, ai = _unpack_complex(amplitude)
            column_real += (ar,)
            column_imag += (ai,)
        real += (column_real,)
        imag += (column_imag,)

    for row in tl.static_range(4):
        mixed_real = ()  # type: tuple[tl.tensor, ...]
        mixed_imag = ()  # type: tuple[tl.tensor, ...]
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
