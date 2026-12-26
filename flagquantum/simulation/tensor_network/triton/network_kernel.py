"""Static bit-axis kernel for connected four-gate FP64 components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from .gate_pair_kernel import (
    _mapped_offset,
    _static_bit_offset,
)
from .network_plan_builder import FusedNetworkPlan

if TYPE_CHECKING:
    from ...kernels.triton._jit import jit
else:
    from triton import jit


@jit
def _fma_sub(acc: tl.tensor, left: tl.tensor, right: tl.tensor) -> tl.tensor:
    return acc - left * right


@jit
def _gate_quad(
    gate: tl.tensor,
    gate_c: tl.constexpr,
    gate_n: tl.constexpr,
    n: tl.constexpr,
) -> tuple[
    tl.tensor,
    tl.tensor,
    tl.tensor,
    tl.tensor,
    tl.tensor,
    tl.tensor,
    tl.tensor,
    tl.tensor,
]:
    pair_axis = tl.arange(0, 2)
    base = _static_bit_offset(n, gate_n)
    g0 = tl.load(
        gate + 2 * (_static_bit_offset(0, gate_c) + base) + pair_axis
    )
    g1 = tl.load(
        gate + 2 * (_static_bit_offset(1, gate_c) + base) + pair_axis
    )
    g2 = tl.load(
        gate + 2 * (_static_bit_offset(2, gate_c) + base) + pair_axis
    )
    g3 = tl.load(
        gate + 2 * (_static_bit_offset(3, gate_c) + base) + pair_axis
    )
    g0r, g0i = tl.split(g0)
    g1r, g1i = tl.split(g1)
    g2r, g2i = tl.split(g2)
    g3r, g3i = tl.split(g3)
    return g0r, g0i, g1r, g1i, g2r, g2i, g3r, g3i


@jit
def _reduce_quad(
    r0: tl.tensor,
    i0: tl.tensor,
    r1: tl.tensor,
    i1: tl.tensor,
    r2: tl.tensor,
    i2: tl.tensor,
    r3: tl.tensor,
    i3: tl.tensor,
    g0r: tl.tensor,
    g0i: tl.tensor,
    g1r: tl.tensor,
    g1i: tl.tensor,
    g2r: tl.tensor,
    g2i: tl.tensor,
    g3r: tl.tensor,
    g3i: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    out_r = g0r * r0
    out_r = _fma_sub(out_r, g0i, i0)
    out_r = tl.fma(g1r, r1, out_r)
    out_r = _fma_sub(out_r, g1i, i1)
    out_r = tl.fma(g2r, r2, out_r)
    out_r = _fma_sub(out_r, g2i, i2)
    out_r = tl.fma(g3r, r3, out_r)
    out_r = _fma_sub(out_r, g3i, i3)

    out_i = g0r * i0
    out_i = tl.fma(g0i, r0, out_i)
    out_i = tl.fma(g1r, i1, out_i)
    out_i = tl.fma(g1i, r1, out_i)
    out_i = tl.fma(g2r, i2, out_i)
    out_i = tl.fma(g2i, r2, out_i)
    out_i = tl.fma(g3r, i3, out_i)
    out_i = tl.fma(g3i, r3, out_i)
    return out_r, out_i


@jit
def _reduce_accumulated(
    r0: tl.tensor,
    i0: tl.tensor,
    r1: tl.tensor,
    i1: tl.tensor,
    r2: tl.tensor,
    i2: tl.tensor,
    r3: tl.tensor,
    i3: tl.tensor,
    g0r: tl.tensor,
    g0i: tl.tensor,
    g1r: tl.tensor,
    g1i: tl.tensor,
    g2r: tl.tensor,
    g2i: tl.tensor,
    g3r: tl.tensor,
    g3i: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    """Match the first gate of each production fused-pair launch."""
    zero = tl.zeros(r0.shape, tl.float64)
    out_r = tl.fma(g0r, r0, zero)
    out_r = _fma_sub(out_r, g0i, i0)
    out_r = tl.fma(g1r, r1, out_r)
    out_r = _fma_sub(out_r, g1i, i1)
    out_r = tl.fma(g2r, r2, out_r)
    out_r = _fma_sub(out_r, g2i, i2)
    out_r = tl.fma(g3r, r3, out_r)
    out_r = _fma_sub(out_r, g3i, i3)

    out_i = tl.fma(g0r, i0, zero)
    out_i = tl.fma(g0i, r0, out_i)
    out_i = tl.fma(g1r, i1, out_i)
    out_i = tl.fma(g1i, r1, out_i)
    out_i = tl.fma(g2r, i2, out_i)
    out_i = tl.fma(g2i, r2, out_i)
    out_i = tl.fma(g3r, i3, out_i)
    out_i = tl.fma(g3i, r3, out_i)
    return out_r, out_i


@jit
def _reduce_selected(
    r0: tl.tensor,
    i0: tl.tensor,
    r1: tl.tensor,
    i1: tl.tensor,
    r2: tl.tensor,
    i2: tl.tensor,
    r3: tl.tensor,
    i3: tl.tensor,
    gate: tuple[tl.tensor, ...],
    accumulated: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    if accumulated:
        return _reduce_accumulated(  # type: ignore[no-any-return]
            r0,
            i0,
            r1,
            i1,
            r2,
            i2,
            r3,
            i3,
            gate[0],
            gate[1],
            gate[2],
            gate[3],
            gate[4],
            gate[5],
            gate[6],
            gate[7],
        )
    return _reduce_quad(  # type: ignore[no-any-return]
        r0,
        i0,
        r1,
        i1,
        r2,
        i2,
        r3,
        i3,
        gate[0],
        gate[1],
        gate[2],
        gate[3],
        gate[4],
        gate[5],
        gate[6],
        gate[7],
    )


@jit
def _reshape_state(state: tl.tensor, shape: tl.constexpr) -> tl.tensor:
    return tl.reshape(state, shape)


@jit
def _permute_state(
    state: tl.tensor, rank: tl.constexpr, perm: tl.constexpr
) -> tl.tensor:
    if rank == 4:
        result = tl.permute(
            state,
            perm[0],
            perm[1],
            perm[2],
            perm[3],
            perm[4],
        )
    elif rank == 5:
        result = tl.permute(
            state,
            perm[0],
            perm[1],
            perm[2],
            perm[3],
            perm[4],
            perm[5],
        )
    elif rank == 6:
        result = tl.permute(
            state,
            perm[0],
            perm[1],
            perm[2],
            perm[3],
            perm[4],
            perm[5],
            perm[6],
        )
    elif rank == 7:
        result = tl.permute(
            state,
            perm[0],
            perm[1],
            perm[2],
            perm[3],
            perm[4],
            perm[5],
            perm[6],
            perm[7],
        )
    else:
        result = tl.permute(
            state,
            perm[0],
            perm[1],
            perm[2],
            perm[3],
            perm[4],
            perm[5],
            perm[6],
            perm[7],
            perm[8],
        )
    return result


@jit
def _restore_permuted(state: tl.tensor, shape: tl.constexpr) -> tl.tensor:
    return tl.reshape(state, shape)


@jit
def _apply_tensor_gate(
    state_r: tl.tensor,
    state_i: tl.tensor,
    gate: tl.tensor,
    rank: tl.constexpr,
    size: tl.constexpr,
    tile: tl.constexpr,
    state_shape: tl.constexpr,
    permuted_shape: tl.constexpr,
    forward: tl.constexpr,
    inverse: tl.constexpr,
    gate_c: tl.constexpr,
    gate_n: tl.constexpr,
    accumulated: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor]:
    state_r = _reshape_state(state_r, state_shape)
    state_i = _reshape_state(state_i, state_shape)
    state_r = _permute_state(state_r, rank, forward)
    state_i = _permute_state(state_i, rank, forward)

    # The two active-bit axes are now the final two dimensions, ordered as
    # (p0, p1).  Splitting p1 and then p0 gives components in the same order
    # as clearing/setting p0 and p1 in P52's flattened index space.
    state_r = tl.reshape(state_r, (size // 4, tile, 2, 2))
    state_i = tl.reshape(state_i, (size // 4, tile, 2, 2))
    even_p1, odd_p1 = tl.split(state_r)
    r0, r1 = tl.split(even_p1)
    r2, r3 = tl.split(odd_p1)
    even_p1, odd_p1 = tl.split(state_i)
    i0, i1 = tl.split(even_p1)
    i2, i3 = tl.split(odd_p1)

    g = _gate_quad(gate, gate_c, gate_n, 0)
    b0r, b0i = _reduce_selected(
        r0, i0, r1, i1, r2, i2, r3, i3, g, accumulated
    )
    g = _gate_quad(gate, gate_c, gate_n, 1)
    b1r, b1i = _reduce_selected(
        r0, i0, r1, i1, r2, i2, r3, i3, g, accumulated
    )
    g = _gate_quad(gate, gate_c, gate_n, 2)
    b2r, b2i = _reduce_selected(
        r0, i0, r1, i1, r2, i2, r3, i3, g, accumulated
    )
    g = _gate_quad(gate, gate_c, gate_n, 3)
    b3r, b3i = _reduce_selected(
        r0, i0, r1, i1, r2, i2, r3, i3, g, accumulated
    )

    state_r = tl.join(tl.join(b0r, b1r), tl.join(b2r, b3r))
    state_i = tl.join(tl.join(b0i, b1i), tl.join(b2i, b3i))
    state_r = _restore_permuted(state_r, permuted_shape)
    state_i = _restore_permuted(state_i, permuted_shape)
    state_r = _permute_state(state_r, rank, inverse)
    state_i = _permute_state(state_i, rank, inverse)
    return (
        tl.reshape(state_r, (size, tile)),
        tl.reshape(state_i, (size, tile)),
    )


@jit(do_not_specialize=["patches"])
def _fused_network_f64(
    big: tl.tensor,
    gate0: tl.tensor,
    gate1: tl.tensor,
    gate2: tl.tensor,
    gate3: tl.tensor,
    out: tl.tensor,
    patches: tl.tensor,
    rank: tl.constexpr,
    input_state: tl.constexpr,
    output_state: tl.constexpr,
    input_outer: tl.constexpr,
    output_outer: tl.constexpr,
    gate0_c: tl.constexpr,
    gate0_n: tl.constexpr,
    gate1_c: tl.constexpr,
    gate1_n: tl.constexpr,
    gate2_c: tl.constexpr,
    gate2_n: tl.constexpr,
    gate3_c: tl.constexpr,
    gate3_n: tl.constexpr,
    state_shape: tl.constexpr,
    permuted_shape: tl.constexpr,
    gate0_forward: tl.constexpr,
    gate0_inverse: tl.constexpr,
    gate1_forward: tl.constexpr,
    gate1_inverse: tl.constexpr,
    gate2_forward: tl.constexpr,
    gate2_inverse: tl.constexpr,
    gate3_forward: tl.constexpr,
    gate3_inverse: tl.constexpr,
    tile: tl.constexpr,
) -> None:
    size: tl.constexpr = 1 << rank
    output_indices = tl.arange(0, size)
    lanes = tl.arange(0, tile)
    patch = tl.program_id(0) * tile + lanes
    valid = patch < patches
    pair_axis = tl.arange(0, 2)

    input_outer_offset = _mapped_offset(patch, input_outer)
    input_state_offset = _mapped_offset(output_indices, input_state)
    input_offset = input_state_offset[:, None] + input_outer_offset[None, :]
    input_pair = tl.load(
        big
        + (2 * input_offset)[:, :, None]
        + pair_axis[None, None, :],
        valid[None, :, None],
        0.0,
    )
    state_r, state_i = tl.split(input_pair)

    state_r, state_i = _apply_tensor_gate(
        state_r,
        state_i,
        gate0,
        rank,
        size,
        tile,
        state_shape,
        permuted_shape,
        gate0_forward,
        gate0_inverse,
        gate0_c,
        gate0_n,
        True,
    )
    state_r, state_i = _apply_tensor_gate(
        state_r,
        state_i,
        gate1,
        rank,
        size,
        tile,
        state_shape,
        permuted_shape,
        gate1_forward,
        gate1_inverse,
        gate1_c,
        gate1_n,
        False,
    )
    state_r, state_i = _apply_tensor_gate(
        state_r,
        state_i,
        gate2,
        rank,
        size,
        tile,
        state_shape,
        permuted_shape,
        gate2_forward,
        gate2_inverse,
        gate2_c,
        gate2_n,
        True,
    )
    state_r, state_i = _apply_tensor_gate(
        state_r,
        state_i,
        gate3,
        rank,
        size,
        tile,
        state_shape,
        permuted_shape,
        gate3_forward,
        gate3_inverse,
        gate3_c,
        gate3_n,
        False,
    )

    output_outer_offset = _mapped_offset(patch, output_outer)
    output_state_offset = _mapped_offset(output_indices, output_state)
    output_offset = output_state_offset[:, None] + output_outer_offset[None, :]
    tl.store(
        out
        + (2 * output_offset)[:, :, None]
        + pair_axis[None, None, :],
        tl.join(state_r, state_i),
        valid[None, :, None],
    )


def _layout(
    rank: int,
    slots: tuple[int, int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    # Flattened rows are row-major over active slots, so slot zero is the
    # least-significant bit and corresponds to the final bit axis.
    p0, p1 = (rank - 1 - slot for slot in slots)
    axes = list(range(rank))
    remaining = [axis for axis in axes if axis != p0 and axis != p1]
    forward = tuple([*remaining, rank, p0, p1])
    inverse = tuple(forward.index(axis) for axis in range(rank + 1))
    return forward, inverse


def launch_fused_network_f64(
    big: torch.Tensor,
    gates: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ],
    out: torch.Tensor,
    plan: FusedNetworkPlan,
    *,
    tile: int = 1,
    num_warps: int = 4,
) -> None:
    if big.dtype != torch.complex128 or out.dtype != torch.complex128:
        raise ValueError("fused networks require complex128 tensors")
    if any(gate.dtype != torch.complex128 for gate in gates):
        raise ValueError("fused networks require complex128 gates")
    if len(gates) != 4 or len(plan.gates) != 4:
        raise ValueError("fused networks require exactly four gates")

    layouts = tuple(_layout(plan.rank, gate.input_slots) for gate in plan.gates)
    state_shape = tuple([2] * plan.rank + [tile])
    permuted_shape = tuple([2] * (plan.rank - 2) + [tile, 2, 2])
    g0, g1, g2, g3 = plan.gates
    _fused_network_f64[(triton.cdiv(plan.patches, tile),)](
        torch.view_as_real(big),
        torch.view_as_real(gates[0]),
        torch.view_as_real(gates[1]),
        torch.view_as_real(gates[2]),
        torch.view_as_real(gates[3]),
        torch.view_as_real(out),
        plan.patches,
        rank=plan.rank,
        input_state=plan.input_state,
        output_state=plan.output_state,
        input_outer=plan.input_outer,
        output_outer=plan.output_outer,
        gate0_c=g0.gate_c,
        gate0_n=g0.gate_n,
        gate1_c=g1.gate_c,
        gate1_n=g1.gate_n,
        gate2_c=g2.gate_c,
        gate2_n=g2.gate_n,
        gate3_c=g3.gate_c,
        gate3_n=g3.gate_n,
        state_shape=state_shape,
        permuted_shape=permuted_shape,
        gate0_forward=layouts[0][0],
        gate0_inverse=layouts[0][1],
        gate1_forward=layouts[1][0],
        gate1_inverse=layouts[1][1],
        gate2_forward=layouts[2][0],
        gate2_inverse=layouts[2][1],
        gate3_forward=layouts[3][0],
        gate3_inverse=layouts[3][1],
        tile=tile,
        num_warps=num_warps,
    )
