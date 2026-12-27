"""Fused application of two disjoint small tensors to a large binary tensor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

try:
    from .plan_builder import FusedPairPlan
except ImportError:  # pragma: no cover - standalone benchmark import
    from plan_builder import FusedPairPlan  # type: ignore[no-redef]

if TYPE_CHECKING:
    from ...kernels.triton._jit import jit
else:
    from triton import jit

# Large FP64 pair inputs are consumed once. Marking these reads evict-first
# avoids displacing reusable data and prevents an occupancy cliff on sm80;
# smaller inputs do not benefit.
PAIR_INPUT_EVICT_FIRST_MIN_BYTES = 16 << 20


@jit
def _mapped_offset(coord: tl.tensor, mapping: tl.constexpr) -> int | tl.tensor:
    offset = 0
    for position in tl.static_range(len(mapping)):
        bit = mapping[position][0]
        stride = mapping[position][1]
        offset += ((coord >> bit) & 1) * stride
    return offset


@jit
def _static_bit_offset(index: tl.tensor, mapping: tl.constexpr) -> int | tl.tensor:
    offset = 0
    for position in tl.static_range(len(mapping)):
        bit = mapping[position][0]
        stride = mapping[position][1]
        offset += ((index >> bit) & 1) * stride
    return offset


@jit
def _unpack_complex_fp32(
    packed: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    real = packed.to(tl.uint32).to(tl.float32, bitcast=True)
    imag = (packed >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    return real, imag


@jit
def _pack_complex_fp32(real: tl.tensor, imag: tl.tensor) -> tl.tensor:
    real_bits = real.to(tl.uint32, bitcast=True).to(tl.uint64)
    imag_bits = imag.to(tl.uint32, bitcast=True).to(tl.uint64)
    return real_bits | (imag_bits << 32)


@jit
def _split_quad_to_scalars(
    x: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    mat = tl.reshape(x, (2, 2))
    even, odd = tl.split(mat)
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    return x0, x1, x2, x3


@jit
def _fma_sub(acc: tl.tensor, left: tl.tensor, right: tl.tensor) -> tl.tensor:
    return acc - left * right


@jit
def _reduce_c2_fma_c4(
    first_real: tl.tensor,
    first_imag: tl.tensor,
    gate2_real: tl.tensor,
    gate2_imag: tl.tensor,
    group: tl.constexpr,
    tile: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    r_even, r_odd = tl.split(tl.reshape(first_real, (group, tile, 2, 2)))
    r0, r2 = tl.split(r_even)
    r1, r3 = tl.split(r_odd)
    i_even, i_odd = tl.split(tl.reshape(first_imag, (group, tile, 2, 2)))
    i0, i2 = tl.split(i_even)
    i1, i3 = tl.split(i_odd)
    g0r, g1r, g2r, g3r = _split_quad_to_scalars(gate2_real)
    g0i, g1i, g2i, g3i = _split_quad_to_scalars(gate2_imag)

    acc_real = g0r * r0
    acc_real = _fma_sub(acc_real, g0i, i0)
    acc_real = tl.fma(g1r, r1, acc_real)
    acc_real = _fma_sub(acc_real, g1i, i1)
    acc_real = tl.fma(g2r, r2, acc_real)
    acc_real = _fma_sub(acc_real, g2i, i2)
    acc_real = tl.fma(g3r, r3, acc_real)
    acc_real = _fma_sub(acc_real, g3i, i3)

    acc_imag = g0r * i0
    acc_imag = tl.fma(g0i, r0, acc_imag)
    acc_imag = tl.fma(g1r, i1, acc_imag)
    acc_imag = tl.fma(g1i, r1, acc_imag)
    acc_imag = tl.fma(g2r, i2, acc_imag)
    acc_imag = tl.fma(g2i, r2, acc_imag)
    acc_imag = tl.fma(g3r, i3, acc_imag)
    acc_imag = tl.fma(g3i, r3, acc_imag)
    return acc_real, acc_imag


@jit
def _reduce_c2_fma_c2(
    first_real: tl.tensor,
    first_imag: tl.tensor,
    gate2_real: tl.tensor,
    gate2_imag: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    r0, r1 = tl.split(first_real)
    i0, i1 = tl.split(first_imag)
    g0r, g1r = tl.split(gate2_real)
    g0i, g1i = tl.split(gate2_imag)

    acc_real = g0r * r0
    acc_real = _fma_sub(acc_real, g0i, i0)
    acc_real = tl.fma(g1r, r1, acc_real)
    acc_real = _fma_sub(acc_real, g1i, i1)

    acc_imag = g0r * i0
    acc_imag = tl.fma(g0i, r0, acc_imag)
    acc_imag = tl.fma(g1r, i1, acc_imag)
    acc_imag = tl.fma(g1i, r1, acc_imag)
    return acc_real, acc_imag


@jit
def _reduce_loaded_gate2(
    first_real: tl.tensor,
    first_imag: tl.tensor,
    gate2_real: tl.tensor,
    gate2_imag: tl.tensor,
    c2: tl.constexpr,
    group: tl.constexpr,
    tile: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    if c2 == 4:
        return _reduce_c2_fma_c4(  # type: ignore[no-any-return]
            first_real,
            first_imag,
            gate2_real,
            gate2_imag,
            group,
            tile,
        )
    if c2 == 2:
        return _reduce_c2_fma_c2(  # type: ignore[no-any-return]
            first_real,
            first_imag,
            gate2_real,
            gate2_imag,
        )
    g2r = gate2_real[None, None, :]
    g2i = gate2_imag[None, None, :]
    result_real = tl.sum(tl.fma(g2r, first_real, -(g2i * first_imag)), axis=2)
    result_imag = tl.sum(tl.fma(g2r, first_imag, g2i * first_real), axis=2)
    return result_real, result_imag


@jit(do_not_specialize=["patches"])
def _fused_disjoint_pair_n1bundled_fma_u64(
    big: tl.tensor,
    gate1: tl.tensor,
    gate2: tl.tensor,
    out: tl.tensor,
    patches: tl.tensor,
    c1: tl.constexpr,
    c2: tl.constexpr,
    n1: tl.constexpr,
    n2: tl.constexpr,
    input_c1: tl.constexpr,
    input_c2: tl.constexpr,
    input_outer: tl.constexpr,
    gate1_c1: tl.constexpr,
    gate1_n1: tl.constexpr,
    gate2_c2: tl.constexpr,
    gate2_n2: tl.constexpr,
    output_n1: tl.constexpr,
    output_n2: tl.constexpr,
    output_outer: tl.constexpr,
    group: tl.constexpr,
    tile: tl.constexpr,
    packed_n2: tl.constexpr,
) -> None:
    lanes = tl.arange(0, tile)
    n1_groups = n1 // group
    n1_base = (lanes % n1_groups) * group
    patch = tl.program_id(0) * (tile // n1_groups) + lanes // n1_groups
    valid = patch < patches
    n1_index = n1_base[None, :] + tl.arange(0, group)[:, None]

    input_outer_offset = _mapped_offset(patch, input_outer)
    gate1_n1_offset = _mapped_offset(n1_index, gate1_n1)

    first_real = tl.zeros((group, c2, tile), dtype=tl.float32)
    first_imag = tl.zeros((group, c2, tile), dtype=tl.float32)
    c2_index = tl.arange(0, c2)[:, None]
    input_c2_base = _mapped_offset(c2_index, input_c2)

    for c1_index in tl.static_range(c1):
        gate1_offset = gate1_n1_offset + _static_bit_offset(c1_index, gate1_c1)
        gate1_real, gate1_imag = _unpack_complex_fp32(tl.load(gate1 + gate1_offset))
        input_offset = (
            input_outer_offset[None, :]
            + input_c2_base
            + _static_bit_offset(c1_index, input_c1)
        )
        input_real, input_imag = _unpack_complex_fp32(
            tl.load(big + input_offset, valid[None, :], 0)
        )
        gate1_real = gate1_real[:, None, :]
        gate1_imag = gate1_imag[:, None, :]
        input_real = input_real[None, :, :]
        input_imag = input_imag[None, :, :]
        first_real = tl.fma(gate1_real, input_real, first_real)
        first_real = _fma_sub(first_real, gate1_imag, input_imag)
        first_imag = tl.fma(gate1_real, input_imag, first_imag)
        first_imag = tl.fma(gate1_imag, input_real, first_imag)

    # Move c2 to the last axis so the reduction can be unrolled with
    # tl.split into scalar register slices without extra additions.
    first_real = tl.permute(first_real, 0, 2, 1)
    first_imag = tl.permute(first_imag, 0, 2, 1)

    out_n1_offset = _mapped_offset(n1_index, output_n1)
    out_outer_offset = _mapped_offset(patch, output_outer)
    gate2_c2_base = _mapped_offset(tl.arange(0, c2), gate2_c2)

    if packed_n2:
        n2_indices = tl.arange(0, n2)
        if n2 == 4:
            gate2_offset = gate2_c2_base + _static_bit_offset(0, gate2_n2)
            gate2_real, gate2_imag = _unpack_complex_fp32(tl.load(gate2 + gate2_offset))
            r0, i0 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            gate2_offset = gate2_c2_base + _static_bit_offset(1, gate2_n2)
            gate2_real, gate2_imag = _unpack_complex_fp32(tl.load(gate2 + gate2_offset))
            r1, i1 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            gate2_offset = gate2_c2_base + _static_bit_offset(2, gate2_n2)
            gate2_real, gate2_imag = _unpack_complex_fp32(tl.load(gate2 + gate2_offset))
            r2, i2 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            gate2_offset = gate2_c2_base + _static_bit_offset(3, gate2_n2)
            gate2_real, gate2_imag = _unpack_complex_fp32(tl.load(gate2 + gate2_offset))
            r3, i3 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            packed_real = tl.reshape(
                tl.join(tl.join(r0, r2), tl.join(r1, r3)),
                (group, tile, 4),
            )
            packed_imag = tl.reshape(
                tl.join(tl.join(i0, i2), tl.join(i1, i3)),
                (group, tile, 4),
            )
        else:
            packed_real = tl.zeros((group, tile, n2), dtype=tl.float32)
            packed_imag = tl.zeros((group, tile, n2), dtype=tl.float32)
            for n2_index in tl.static_range(n2):
                gate2_offset = gate2_c2_base + _static_bit_offset(n2_index, gate2_n2)
                gate2_real, gate2_imag = _unpack_complex_fp32(
                    tl.load(gate2 + gate2_offset)
                )
                result_real, result_imag = _reduce_loaded_gate2(
                    first_real,
                    first_imag,
                    gate2_real,
                    gate2_imag,
                    c2,
                    group,
                    tile,
                )
                selected = n2_indices[None, None, :] == n2_index
                packed_real = tl.where(selected, result_real[:, :, None], packed_real)
                packed_imag = tl.where(selected, result_imag[:, :, None], packed_imag)
        output_offset = (
            out_outer_offset[None, :, None]
            + out_n1_offset[:, :, None]
            + _mapped_offset(n2_indices, output_n2)[None, None, :]
        )
        tl.store(
            out + output_offset,
            _pack_complex_fp32(packed_real, packed_imag),
            valid[None, :, None],
        )
    else:
        for n2_index in tl.static_range(n2):
            gate2_offset = gate2_c2_base + _static_bit_offset(n2_index, gate2_n2)
            gate2_real, gate2_imag = _unpack_complex_fp32(tl.load(gate2 + gate2_offset))
            if c2 == 4:
                result_real, result_imag = _reduce_c2_fma_c4(
                    first_real,
                    first_imag,
                    gate2_real,
                    gate2_imag,
                    group,
                    tile,
                )
            elif c2 == 2:
                result_real, result_imag = _reduce_c2_fma_c2(
                    first_real,
                    first_imag,
                    gate2_real,
                    gate2_imag,
                )
            else:
                g2r = gate2_real[None, None, :]
                g2i = gate2_imag[None, None, :]
                result_real = tl.sum(
                    tl.fma(g2r, first_real, -(g2i * first_imag)), axis=2
                )
                result_imag = tl.sum(tl.fma(g2r, first_imag, g2i * first_real), axis=2)
            output_offset = (
                out_outer_offset[None, :]
                + out_n1_offset
                + _static_bit_offset(n2_index, output_n2)
            )
            tl.store(
                out + output_offset,
                _pack_complex_fp32(result_real, result_imag),
                valid[None, :],
            )


@jit(do_not_specialize=["patches"])
def _fused_disjoint_pair_n1bundled_fma_f64(
    big: tl.tensor,
    gate1: tl.tensor,
    gate2: tl.tensor,
    out: tl.tensor,
    patches: tl.tensor,
    c1: tl.constexpr,
    c2: tl.constexpr,
    n1: tl.constexpr,
    n2: tl.constexpr,
    input_c1: tl.constexpr,
    input_c2: tl.constexpr,
    input_outer: tl.constexpr,
    gate1_c1: tl.constexpr,
    gate1_n1: tl.constexpr,
    gate2_c2: tl.constexpr,
    gate2_n2: tl.constexpr,
    output_n1: tl.constexpr,
    output_n2: tl.constexpr,
    output_outer: tl.constexpr,
    group: tl.constexpr,
    tile: tl.constexpr,
    packed_n2: tl.constexpr,
    evict_first: tl.constexpr,
) -> None:
    lanes = tl.arange(0, tile)
    n1_groups = n1 // group
    n1_base = (lanes % n1_groups) * group
    patch = tl.program_id(0) * (tile // n1_groups) + lanes // n1_groups
    valid = patch < patches
    n1_index = n1_base[None, :] + tl.arange(0, group)[:, None]

    input_outer_offset = _mapped_offset(patch, input_outer)
    gate1_n1_offset = _mapped_offset(n1_index, gate1_n1)

    first_real = tl.zeros((group, c2, tile), dtype=tl.float64)
    first_imag = tl.zeros((group, c2, tile), dtype=tl.float64)
    c2_index = tl.arange(0, c2)[:, None]
    pair_axis = tl.arange(0, 2)
    input_c2_base = _mapped_offset(c2_index, input_c2)

    for c1_index in tl.static_range(c1):
        gate1_offset = gate1_n1_offset + _static_bit_offset(c1_index, gate1_c1)
        gate1_pair = tl.load(
            gate1 + (2 * gate1_offset)[:, :, None] + pair_axis[None, None, :]
        )
        gate1_real, gate1_imag = tl.split(gate1_pair)
        input_offset = (
            input_outer_offset[None, :]
            + input_c2_base
            + _static_bit_offset(c1_index, input_c1)
        )
        if evict_first:
            input_pair = tl.load(
                big + (2 * input_offset)[:, :, None] + pair_axis[None, None, :],
                valid[None, :, None],
                0.0,
                eviction_policy="evict_first",
            )
        else:
            input_pair = tl.load(
                big + (2 * input_offset)[:, :, None] + pair_axis[None, None, :],
                valid[None, :, None],
                0.0,
            )
        input_real, input_imag = tl.split(input_pair)
        gate1_real = gate1_real[:, None, :]
        gate1_imag = gate1_imag[:, None, :]
        input_real = input_real[None, :, :]
        input_imag = input_imag[None, :, :]
        first_real = tl.fma(gate1_real, input_real, first_real)
        first_real = _fma_sub(first_real, gate1_imag, input_imag)
        first_imag = tl.fma(gate1_real, input_imag, first_imag)
        first_imag = tl.fma(gate1_imag, input_real, first_imag)

    first_real = tl.permute(first_real, 0, 2, 1)
    first_imag = tl.permute(first_imag, 0, 2, 1)

    out_n1_offset = _mapped_offset(n1_index, output_n1)
    out_outer_offset = _mapped_offset(patch, output_outer)
    gate2_c2_base = _mapped_offset(tl.arange(0, c2), gate2_c2)

    if packed_n2:
        n2_indices = tl.arange(0, n2)
        if n2 == 4:
            gate2_offset = gate2_c2_base + _static_bit_offset(0, gate2_n2)
            gate2_pair = tl.load(
                gate2 + (2 * gate2_offset)[:, None] + pair_axis[None, :]
            )
            gate2_real, gate2_imag = tl.split(gate2_pair)
            r0, i0 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            gate2_offset = gate2_c2_base + _static_bit_offset(1, gate2_n2)
            gate2_pair = tl.load(
                gate2 + (2 * gate2_offset)[:, None] + pair_axis[None, :]
            )
            gate2_real, gate2_imag = tl.split(gate2_pair)
            r1, i1 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            gate2_offset = gate2_c2_base + _static_bit_offset(2, gate2_n2)
            gate2_pair = tl.load(
                gate2 + (2 * gate2_offset)[:, None] + pair_axis[None, :]
            )
            gate2_real, gate2_imag = tl.split(gate2_pair)
            r2, i2 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            gate2_offset = gate2_c2_base + _static_bit_offset(3, gate2_n2)
            gate2_pair = tl.load(
                gate2 + (2 * gate2_offset)[:, None] + pair_axis[None, :]
            )
            gate2_real, gate2_imag = tl.split(gate2_pair)
            r3, i3 = _reduce_loaded_gate2(
                first_real, first_imag, gate2_real, gate2_imag, c2, group, tile
            )
            packed_real = tl.reshape(
                tl.join(tl.join(r0, r2), tl.join(r1, r3)),
                (group, tile, 4),
            )
            packed_imag = tl.reshape(
                tl.join(tl.join(i0, i2), tl.join(i1, i3)),
                (group, tile, 4),
            )
        else:
            packed_real = tl.zeros((group, tile, n2), dtype=tl.float64)
            packed_imag = tl.zeros((group, tile, n2), dtype=tl.float64)
            for n2_index in tl.static_range(n2):
                gate2_offset = gate2_c2_base + _static_bit_offset(n2_index, gate2_n2)
                gate2_pair = tl.load(
                    gate2 + (2 * gate2_offset)[:, None] + pair_axis[None, :]
                )
                gate2_real, gate2_imag = tl.split(gate2_pair)
                result_real, result_imag = _reduce_loaded_gate2(
                    first_real,
                    first_imag,
                    gate2_real,
                    gate2_imag,
                    c2,
                    group,
                    tile,
                )
                selected = n2_indices[None, None, :] == n2_index
                packed_real = tl.where(selected, result_real[:, :, None], packed_real)
                packed_imag = tl.where(selected, result_imag[:, :, None], packed_imag)
        output_offset = (
            out_outer_offset[None, :, None]
            + out_n1_offset[:, :, None]
            + _mapped_offset(n2_indices, output_n2)[None, None, :]
        )
        tl.store(
            out + (2 * output_offset)[:, :, :, None] + pair_axis[None, None, None, :],
            tl.join(packed_real, packed_imag),
            valid[None, :, None, None],
        )
    else:
        for n2_index in tl.static_range(n2):
            gate2_offset = gate2_c2_base + _static_bit_offset(n2_index, gate2_n2)
            gate2_pair = tl.load(
                gate2 + (2 * gate2_offset)[:, None] + pair_axis[None, :]
            )
            gate2_real, gate2_imag = tl.split(gate2_pair)
            if c2 == 4:
                result_real, result_imag = _reduce_c2_fma_c4(
                    first_real,
                    first_imag,
                    gate2_real,
                    gate2_imag,
                    group,
                    tile,
                )
            elif c2 == 2:
                result_real, result_imag = _reduce_c2_fma_c2(
                    first_real,
                    first_imag,
                    gate2_real,
                    gate2_imag,
                )
            else:
                g2r = gate2_real[None, None, :]
                g2i = gate2_imag[None, None, :]
                result_real = tl.sum(
                    tl.fma(g2r, first_real, -(g2i * first_imag)), axis=2
                )
                result_imag = tl.sum(tl.fma(g2r, first_imag, g2i * first_real), axis=2)
            output_offset = (
                out_outer_offset[None, :]
                + out_n1_offset
                + _static_bit_offset(n2_index, output_n2)
            )
            tl.store(
                out + (2 * output_offset)[:, :, None] + pair_axis[None, None, :],
                tl.join(result_real, result_imag),
                valid[None, :, None],
            )


def launch_fused_disjoint_pair(
    big: torch.Tensor,
    gate1: torch.Tensor,
    gate2: torch.Tensor,
    out: torch.Tensor,
    plan: FusedPairPlan,
    *,
    block: int = 32,
    num_warps: int = 1,
    variant: str,
) -> None:
    """Write the fused result into storage laid out by ``plan`` and ``out``."""
    variants = {
        "n1x1_fma_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            False,
        ),
        "n1x2_fma_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            False,
        ),
        "n1x4_fma_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            False,
        ),
        "n1x8_fma_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            False,
        ),
        "n1x1_n2packed_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            True,
        ),
        "n1x2_n2packed_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            True,
        ),
        "n1x4_n2packed_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            True,
        ),
        "n1x8_n2packed_u64": (
            _fused_disjoint_pair_n1bundled_fma_u64,
            torch.complex64,
            True,
        ),
        "n1x1_fma_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            False,
        ),
        "n1x2_fma_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            False,
        ),
        "n1x4_fma_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            False,
        ),
        "n1x8_fma_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            False,
        ),
        "n1x1_n2packed_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            True,
        ),
        "n1x2_n2packed_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            True,
        ),
        "n1x4_n2packed_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            True,
        ),
        "n1x8_n2packed_f64": (
            _fused_disjoint_pair_n1bundled_fma_f64,
            torch.complex128,
            True,
        ),
    }
    entry = variants.get(variant)
    if entry is None:
        raise ValueError(f"unknown fused pair variant: {variant}")
    kernel, dtype, packed_n2 = entry
    if big.dtype != dtype or out.dtype != dtype:
        raise ValueError(f"{variant} requires {dtype} tensors")
    group = int(variant[3])
    if plan.n1 % group:
        raise ValueError(f"{variant} requires n1 divisible by {group}")
    n1_groups = plan.n1 // group
    if block % n1_groups:
        raise ValueError(f"{variant} tile must be a multiple of n1 // {group}")
    if dtype == torch.complex64:
        big_ptr = torch.view_as_real(big).view(torch.uint64)
        gate1_ptr = torch.view_as_real(gate1).view(torch.uint64)
        gate2_ptr = torch.view_as_real(gate2).view(torch.uint64)
        out_ptr = torch.view_as_real(out).view(torch.uint64)
    else:
        big_ptr = torch.view_as_real(big)
        gate1_ptr = torch.view_as_real(gate1)
        gate2_ptr = torch.view_as_real(gate2)
        out_ptr = torch.view_as_real(out)
    grid = (triton.cdiv(plan.patches, block // n1_groups),)
    launch_options = {
        "c1": plan.c1,
        "c2": plan.c2,
        "n1": plan.n1,
        "n2": plan.n2,
        "input_c1": plan.input_c1,
        "input_c2": plan.input_c2,
        "input_outer": plan.input_outer,
        "gate1_c1": plan.gate1_c1,
        "gate1_n1": plan.gate1_n1,
        "gate2_c2": plan.gate2_c2,
        "gate2_n2": plan.gate2_n2,
        "output_n1": plan.output_n1,
        "output_n2": plan.output_n2,
        "output_outer": plan.output_outer,
        "group": group,
        "tile": block,
        "packed_n2": packed_n2,
        "num_warps": num_warps,
    }
    if dtype == torch.complex128:
        input_bytes = plan.patches * plan.c1 * plan.c2 * 16
        launch_options["evict_first"] = input_bytes >= PAIR_INPUT_EVICT_FIRST_MIN_BYTES
    kernel[grid](
        big_ptr,
        gate1_ptr,
        gate2_ptr,
        out_ptr,
        plan.patches,
        **launch_options,
    )
