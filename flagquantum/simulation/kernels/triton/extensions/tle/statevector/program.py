"""TLE matrix application with arbitrary ordered gate qubits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

if TYPE_CHECKING:
    from ...._jit import jit
else:
    from triton import jit


@jit
def _apply_matrix(
    state: tl.tensor,
    matrix: tl.tensor,
    output: tl.tensor,
    n: tl.constexpr,
    bits: tl.constexpr,
    dim: tl.constexpr,
    block: tl.constexpr,
) -> None:
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < n
    base = index
    row = tl.full((block,), 0, tl.int32)
    for position in tl.static_range(len(bits)):
        bit = bits[position]
        row = row | (((index >> bit) & 1) << (len(bits) - position - 1))
        base = base & ~(1 << bit)
    real = tl.full((block,), 0, tl.float32)
    imag = tl.full((block,), 0, tl.float32)
    for column in range(dim):
        source = base
        for position in tl.static_range(len(bits)):
            source = source | (
                ((column >> (len(bits) - position - 1)) & 1) << bits[position]
            )
        ar = tle.load(state + 2 * source, mask=valid, other=0.0, is_async=True)
        ai = tle.load(state + 2 * source + 1, mask=valid, other=0.0, is_async=True)
        mr = tl.load(matrix + 2 * (row * dim + column), mask=valid, other=0.0)
        mi = tl.load(matrix + 2 * (row * dim + column) + 1, mask=valid, other=0.0)
        real += mr * ar - mi * ai
        imag += mr * ai + mi * ar
    tl.store(output + 2 * index, real, mask=valid)
    tl.store(output + 2 * index + 1, imag, mask=valid)


def launch_matrix(
    state: torch.Tensor, matrix: torch.Tensor, qubits: tuple[int, ...]
) -> torch.Tensor:
    output = torch.empty_like(state)
    n_qubits = state.numel().bit_length() - 1
    _apply_matrix[(triton.cdiv(state.numel(), 128),)](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        torch.view_as_real(output),
        n=state.numel(),
        bits=tuple(n_qubits - wire - 1 for wire in qubits),
        dim=matrix.shape[0],
        block=128,
    )
    return output
