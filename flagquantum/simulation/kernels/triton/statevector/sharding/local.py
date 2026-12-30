"""Rank-local matrix and transpose launches."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .._flat import _cdiv, _require_flat_local_address

if TYPE_CHECKING:
    from .aot import Functions


def apply_complex64_local_1q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_position: int,
    following: tuple[tuple[int, torch.Tensor], ...] = (),
    tile_bits: tuple[int, ...] = (),
    shard_functions: Functions | None = None,
    tile_tail: tuple[torch.Tensor, ...] = (),
    tile_omitted: int = 0,
    tile_controlled: bool = False,
    tile_parent_mask: int | None = None,
    layer_dense: tuple[tuple[int, ...], torch.Tensor] | None = None,
    layer_word: tuple[tuple[int, ...], ...] = (),
    layer_matrices: tuple[torch.Tensor, ...] = (),
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an arbitrary 2x2 matrix without materializing basis indices."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton local 1q requires contiguous CUDA complex64 [B, N]")
    if tile_bits:
        if (
            output is not state
            or layer_word
            or following
            or bit_position != tile_bits[0]
        ):
            raise ValueError("factor tiles require in-place local output")
        from .tile import launch_tile

        launch_tile(
            state,
            tile_bits,
            (matrix, *tile_tail),
            shard_functions,
            omitted=tile_omitted,
            controlled=tile_controlled,
            parent_mask=tile_parent_mask,
        )
        return state
    if matrix.shape != (2, 2):
        raise ValueError("Triton local 1q requires a 2x2 matrix")
    if not 0 <= bit_position < (state.shape[1].bit_length() - 1):
        raise ValueError("bit_position is outside the local state address")
    if layer_word:
        if output is not state or following or layer_word[0] != (bit_position,):
            raise ValueError(
                "layer word requires in-place output and matching first bit"
            )
        if layer_dense is not None:
            from .aot import launch_word

            if launch_word(state, *layer_dense, shard_functions):
                return state
        from .rotation import apply_layer_word

        return apply_layer_word(state, layer_word, (matrix, *layer_matrices))
    if following:
        if output is not state:
            raise ValueError("fused local rotations require in-place output")
        from .rotation import rotate_shard

        return rotate_shard(state, ((bit_position, matrix), *following))
    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    output = torch.empty_like(state) if output is None else output
    if (
        output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
    ):
        raise ValueError("Triton local 1q output must match the input state")
    # Exact aliasing is safe: each program loads both amplitudes in its
    # disjoint pair before writing either output.
    pair_count = state.shape[1] // 2
    block_pairs = 256
    grid = (_cdiv(pair_count * state.shape[0], block_pairs),)
    from .aot import launch

    if output is state and launch(
        "shard-single", (state, matrix), (state.numel(), int(bit_position)), grid[0]
    ):
        return output
    from ..gate_jit import _complex64_local_1q_kernel

    _complex64_local_1q_kernel[grid](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        torch.view_as_real(output),
        pair_count,
        state.shape[0],
        state.stride(0),
        int(bit_position),
        BLOCK_PAIRS=block_pairs,
        num_warps=8,
        num_stages=2,
    )
    return output


def apply_complex64_local_2q(
    state: torch.Tensor,
    matrix: torch.Tensor,
    *,
    first_bit_position: int,
    second_bit_position: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an arbitrary 4x4 matrix without permuting the statevector."""

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton local 2q requires contiguous CUDA complex64 [B, N]")
    state_size = state.shape[1]
    if state_size < 4 or state_size & (state_size - 1):
        raise ValueError("Triton local 2q requires a power-of-two state dimension")
    local_bits = state_size.bit_length() - 1
    first_bit_position = int(first_bit_position)
    second_bit_position = int(second_bit_position)
    if (
        first_bit_position == second_bit_position
        or not 0 <= first_bit_position < local_bits
        or not 0 <= second_bit_position < local_bits
    ):
        raise ValueError("Triton local 2q requires two distinct local bit positions")
    if matrix.shape != (4, 4):
        raise ValueError("Triton local 2q requires a 4x4 matrix")
    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    output = torch.empty_like(state) if output is None else output
    if (
        output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "Triton local 2q output must be contiguous and match the input"
        )
    # Exact aliasing is safe: one program owns each disjoint four-amplitude
    # group and loads the complete group before writing any result.
    group_count = state_size // 4
    block_groups = 128
    grid = (_cdiv(group_count * state.shape[0], block_groups),)
    from ..gate_jit import _complex64_local_2q_kernel

    _complex64_local_2q_kernel[grid](
        torch.view_as_real(state),
        torch.view_as_real(matrix),
        torch.view_as_real(output),
        group_count,
        state.shape[0],
        state.stride(0),
        first_bit_position,
        second_bit_position,
        BLOCK_GROUPS=block_groups,
        num_warps=8,
        num_stages=2,
    )
    return output


def apply_complex64_transpose_1q_inplace(
    state: torch.Tensor,
    received: torch.Tensor,
    matrix: torch.Tensor,
    *,
    bit_position: int,
    exchanged_bit_value: int,
) -> torch.Tensor:
    """Fuse a received half-shard transpose with its immediately following 1q gate."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or received.device != state.device
        or received.dtype != state.dtype
        or received.numel() * 2 != state.numel()
    ):
        raise ValueError("fused transpose 1q requires matching CUDA complex64 buffers")
    if matrix.shape != (2, 2) or exchanged_bit_value not in {0, 1}:
        raise ValueError("fused transpose 1q requires a 2x2 matrix and bit value")
    local_bits = state.shape[1].bit_length() - 1
    if not 0 <= bit_position < local_bits:
        raise ValueError("bit_position is outside the local state address")
    matrix = matrix.to(device=state.device, dtype=state.dtype).contiguous()
    pair_count = state.shape[1] // 2
    block_pairs = 256
    from .aot import launch

    if launch(
        "shard-transpose",
        (state, received, matrix),
        (state.numel(), int(bit_position), int(exchanged_bit_value)),
        _cdiv(pair_count, block_pairs),
    ):
        return state
    from ..gate_jit import _complex64_transpose_1q_kernel

    _complex64_transpose_1q_kernel[(_cdiv(pair_count * state.shape[0], block_pairs),)](
        torch.view_as_real(state),
        torch.view_as_real(received.contiguous()),
        torch.view_as_real(matrix),
        pair_count,
        state.shape[0],
        state.stride(0),
        int(bit_position),
        int(exchanged_bit_value),
        BLOCK_PAIRS=block_pairs,
        num_warps=8,
        num_stages=2,
    )
    return state


__all__ = [
    "apply_complex64_local_1q",
    "apply_complex64_local_2q",
    "apply_complex64_transpose_1q_inplace",
]
