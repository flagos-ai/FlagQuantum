"""Apply four disjoint CUDA two-qubit factors in a single state pass."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from ..aot.catalog import FACTOR_QUAD_BLOCK
from ..runtime_tile_aot import pack_quad_bits
from ..tiles.inplace import _pack_complex, _unpack_complex

if TYPE_CHECKING:
    from ..._jit import jit
else:
    from triton import jit


@jit
def _factor_columns(
    value: tl.tensor, shift: tl.constexpr, block: tl.constexpr
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    outer: tl.constexpr = 1 << (6 - shift)
    inner: tl.constexpr = 1 << shift
    value = value.reshape((outer, 4, inner, block)).permute((0, 2, 3, 1))
    even, odd = tl.split(value.reshape((outer, inner, block, 2, 2)))
    zero, two = tl.split(even)
    one, three = tl.split(odd)
    return zero, one, two, three


@jit
def _mix_quad_row(
    matrix: tl.tensor,
    row: tl.constexpr,
    real: tl.tensor,
    imag: tl.tensor,
    chained: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    out_real = tl.full(real[0].shape, 0, tl.float32)
    out_imag = tl.full(imag[0].shape, 0, tl.float32)
    for column in tl.static_range(4):
        offset = 2 * (row * 4 + column)
        mr = tl.load(matrix + offset)
        mi = tl.load(matrix + offset + 1)
        if chained:
            out_real = out_real + mr * real[column] - mi * imag[column]
            out_imag = out_imag + mr * imag[column] + mi * real[column]
        else:
            out_real += mr * real[column] - mi * imag[column]
            out_imag += mr * imag[column] + mi * real[column]
    return out_real, out_imag


@jit
def _restore_factor(
    zero: tl.tensor,
    one: tl.tensor,
    two: tl.tensor,
    three: tl.tensor,
    shift: tl.constexpr,
    block: tl.constexpr,
) -> tl.tensor:
    outer: tl.constexpr = 1 << (6 - shift)
    inner: tl.constexpr = 1 << shift
    values = tl.join(tl.join(zero, two), tl.join(one, three))
    values = values.reshape((outer, inner, block, 4)).permute((0, 3, 1, 2))
    return values.reshape((256, block))


@jit
def _mix_quad_factor(
    real: tl.tensor,
    imag: tl.tensor,
    matrix: tl.tensor,
    shift: tl.constexpr,
    block: tl.constexpr,
    chained: tl.constexpr = False,
) -> tuple[tl.tensor, tl.tensor]:
    real = _factor_columns(real, shift, block)
    imag = _factor_columns(imag, shift, block)
    real_0, imag_0 = _mix_quad_row(matrix, 0, real, imag, chained)
    real_1, imag_1 = _mix_quad_row(matrix, 1, real, imag, chained)
    real_2, imag_2 = _mix_quad_row(matrix, 2, real, imag, chained)
    real_3, imag_3 = _mix_quad_row(matrix, 3, real, imag, chained)
    return (
        _restore_factor(real_0, real_1, real_2, real_3, shift, block),
        _restore_factor(imag_0, imag_1, imag_2, imag_3, shift, block),
    )


@jit
def _swap_nibbles(value: tl.tensor, block: tl.constexpr) -> tl.tensor:
    return value.reshape((16, 16, block)).permute((1, 0, 2)).reshape((256, block))


@jit(do_not_specialize=["groups", "bits_low", "bits_high", "order_low", "order_high"])
def _apply_factor_quad(
    state: tl.tensor,
    first: tl.tensor,
    second: tl.tensor,
    third: tl.tensor,
    fourth: tl.tensor,
    output: tl.tensor,
    groups: tl.tensor,
    bits_low: tl.tensor,
    bits_high: tl.tensor,
    order_low: tl.tensor,
    order_high: tl.tensor,
    block: tl.constexpr,
    hopper_tile: tl.constexpr = False,
) -> None:
    group = tl.program_id(0) * block + tl.arange(0, block)
    if hopper_tile:
        base = group
    else:
        base = group.to(tl.int64)
    lane = tl.arange(0, 256)
    lane_offset = tl.full((256,), 0, tl.int32)
    for position in tl.static_range(8):
        if position < 4:
            ordered = (order_low >> (5 * position)) & 31
            bit = (bits_low >> (5 * position)) & 31
        else:
            ordered = (order_high >> (5 * (position - 4))) & 31
            bit = (bits_high >> (5 * (position - 4))) & 31
        mask = (1 << ordered) - 1
        base = (base & mask) | ((base & ~mask) << 1)
        lane_offset |= ((lane >> (7 - position)) & 1) << bit
    address = lane_offset[:, None] | base[None, :]
    if hopper_tile:
        # The SM90 AOT launcher uses whole tiles and at most 31 address bits.
        # Disjoint factors commute. Work on the low nibble of the lane index
        # twice, swapping nibbles once per pair of factors.
        real, imag = _unpack_complex(tl.load(state + address))
        real, imag = _mix_quad_factor(real, imag, fourth, 0, block, True)
        real, imag = _mix_quad_factor(real, imag, third, 2, block, True)
        real = _swap_nibbles(real, block)
        imag = _swap_nibbles(imag, block)
        real, imag = _mix_quad_factor(real, imag, second, 0, block, True)
        real, imag = _mix_quad_factor(real, imag, first, 2, block, True)
        real = _swap_nibbles(real, block)
        imag = _swap_nibbles(imag, block)
        tl.store(output + address, _pack_complex(real, imag))
    else:
        valid = group < groups
        real, imag = _unpack_complex(tl.load(state + address, valid[None, :], 0))
        real, imag = _mix_quad_factor(real, imag, first, 6, block)
        real, imag = _mix_quad_factor(real, imag, second, 4, block)
        real, imag = _mix_quad_factor(real, imag, third, 2, block)
        real, imag = _mix_quad_factor(real, imag, fourth, 0, block)
        tl.store(output + address, _pack_complex(real, imag), valid[None, :])


def launch_factor_quad(
    state: torch.Tensor,
    matrices: tuple[torch.Tensor, ...],
    qubits: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    output = torch.empty_like(state)
    n_qubits = state.numel().bit_length() - 1
    bits = tuple(n_qubits - 1 - wire for operands in qubits for wire in operands)
    groups = state.numel() // 256
    _apply_factor_quad[(triton.cdiv(groups, FACTOR_QUAD_BLOCK),)](
        state.view(torch.uint64),
        *(torch.view_as_real(matrix) for matrix in matrices),
        output.view(torch.uint64),
        groups,
        *pack_quad_bits(bits),
        block=FACTOR_QUAD_BLOCK,
        num_warps=4,
    )
    return output
