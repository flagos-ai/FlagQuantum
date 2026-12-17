"""Apply three disjoint two-qubit CUDA matrix factors in a single state pass."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from ..runtime_tile_aot import pack_factor_bits
from ..tiles.inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _mix_factor(
    real: tl.tensor,
    imag: tl.tensor,
    matrix: tl.tensor,
    lane: tl.tensor,
    shift: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    row = (lane >> shift) & 3
    base = lane & ~(3 << shift)
    out_real = tl.full(real.shape, 0, tl.float32)
    out_imag = tl.full(imag.shape, 0, tl.float32)
    for column in tl.static_range(4):
        address = tl.broadcast_to((base | (column << shift))[:, None], real.shape)
        ar = tl.gather(real, address, axis=0)
        ai = tl.gather(imag, address, axis=0)
        offset = 2 * (row * 4 + column)
        mr = tl.load(matrix + offset)[:, None]
        mi = tl.load(matrix + offset + 1)[:, None]
        out_real += mr * ar - mi * ai
        out_imag += mr * ai + mi * ar
    return out_real, out_imag


@jit(do_not_specialize=["groups", "factor_bits", "ordered_bits"])
def _apply_factor_triple(
    state: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    third: tl.tensor,
    output: tl.tensor,
    groups: tl.tensor,
    factor_bits: tl.tensor,
    ordered_bits: tl.tensor,
    block: tl.constexpr,
) -> None:
    group = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = group < groups
    base = group
    lane = tl.arange(0, 64)
    lane_offset = tl.full((64,), 0, tl.int32)
    for position in tl.static_range(6):
        ordered = (ordered_bits >> (5 * position)) & 31
        bit = (factor_bits >> (5 * position)) & 31
        mask = (1 << ordered) - 1
        base = (base & mask) | ((base & ~mask) << 1)
        lane_offset |= ((lane >> (5 - position)) & 1) << bit
    address = lane_offset[:, None] | base[None, :]
    real, imag = _unpack_complex(tl.load(state + address, valid[None, :], 0))
    real, imag = _mix_factor(real, imag, first, lane, 4)
    real, imag = _mix_factor(real, imag, second, lane, 2)
    real, imag = _mix_factor(real, imag, third, lane, 0)
    tl.store(output + address, _pack_complex(real, imag), valid[None, :])


def launch_factor_triple(
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    qubits: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
) -> torch.Tensor:
    output = torch.empty_like(state)
    n_qubits = state.numel().bit_length() - 1
    bits = tuple(n_qubits - 1 - wire for operands in qubits for wire in operands)
    groups = state.numel() // 64
    factor_bits, ordered_bits = pack_factor_bits(bits)
    first, second, third = (torch.view_as_real(matrix) for matrix in matrices)
    block = 16
    _apply_factor_triple[(triton.cdiv(groups, block),)](
        state.view(torch.uint64),
        first,
        second,
        third,
        output.view(torch.uint64),
        groups,
        factor_bits,
        ordered_bits,
        block=block,
    )
    return output
