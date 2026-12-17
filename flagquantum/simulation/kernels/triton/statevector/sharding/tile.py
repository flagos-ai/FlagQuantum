"""In-place products of local factors on one CUDA shard."""

from __future__ import annotations

import torch

from ..aot.catalog import artifact_kind
from ..runtime_tile_aot import pack_quad_bits
from .aot import Functions


def launch_tile(
    state: torch.Tensor,
    bits: tuple[int, ...],
    matrices: tuple[torch.Tensor, ...],
    cache: Functions | None = None,
    *,
    omitted: int = 0,
) -> object:
    """Launch on whole tiles. Each program owns every lane it writes."""
    width = len(bits)
    count = state.numel()
    if not 2 <= width <= 8:
        raise ValueError("shard tiles require two to eight bits")
    block = 64 if width == 2 else 1 << max(3, 10 - width)
    bridge = width == 8 and len(matrices) == 6
    if (
        len(set(bits)) != width
        or min(bits) < 0
        or max(bits) >= count.bit_length() - 1
        or state.shape[0] != 1
        or count.bit_count() != 1
        or count < block << width
        or state.data_ptr() % 8
        or (not bridge and len(matrices) != (width + 1) // 2)
        or any(
            m.shape != ((4, 4) if bridge or j < width // 2 else (2, 2))
            or m.dtype != state.dtype
            or m.device != state.device
            or not m.is_contiguous()
            for j, m in enumerate(matrices)
        )
    ):
        raise ValueError("invalid shard factors")
    from .aot import launch

    kind = artifact_kind("factor-bridge" if bridge else f"shard-tile{width}")
    args = (state, *matrices, state) if bridge else (state, *matrices)
    if bridge and omitted:
        from ..aot.catalog import BRIDGE_MASKS
        from .aot import function

        # Resolve before launch so the zero-state grid is consumed once.
        # The dense identity operands remain valid for older bundles.
        variant = (
            artifact_kind(f"shard-bridge{omitted}") if omitted in BRIDGE_MASKS else None
        )
        if variant is not None and function(state.device, variant, cache) is not None:
            kind = variant
    if launch(kind, args, pack_quad_bits(bits), count // (block << width), cache):
        return None
    if bridge:
        from ..factors.bridge import _apply_factor_bridge

        packed = state.view(torch.uint64)
        return _apply_factor_bridge[(count // (block << width),)](
            packed,
            *(torch.view_as_real(m) for m in matrices),
            packed,
            *pack_quad_bits(bits),
            block,
            num_warps=4,
        )
    from .jit import _tile

    return _tile[(count // (block << width),)](
        state.view(torch.uint64),
        tuple(torch.view_as_real(m) for m in matrices),
        *pack_quad_bits(bits),
        width,
        block,
        num_warps=4,
    )
