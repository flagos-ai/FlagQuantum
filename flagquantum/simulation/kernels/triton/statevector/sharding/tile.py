"""In-place products of local factors on one CUDA shard."""

from __future__ import annotations

from functools import lru_cache

import torch

from ..aot.catalog import (
    BRIDGE_MASKS,
    LOW_BRIDGE_MASKS,
    ORIENTED_BRIDGES,
    SHARD_ABI,
    artifact_kind,
)
from ..aot.launch import pack_quad_bits
from .aot import Functions

# The four ABI words depend only on the ordered address bits. Never retain
# matrices, shard storage or device-specific launch state across sweeps.
_packed_tile_bits = lru_cache(maxsize=1024)(pack_quad_bits)


def _order_wide_factors(
    bits: tuple[int, ...], matrices: tuple[torch.Tensor, ...]
) -> tuple[tuple[int, ...], tuple[torch.Tensor, ...]]:
    """Map low state bits to low lane bits without reversing a gate."""
    # The last qubit in the tuple supplies the least significant lane bit.
    # Keep both halves in place unless a low address bit can move down.
    if min(bits[:4]) >= 2 or min(bits[4:]) < 2:
        return bits, matrices
    if len(matrices) == 6:
        # Exchange whole AB, CD -> BC paths, including their connectors.
        order = (2, 3, 0, 1, 5, 4)
        return bits[4:] + bits[:4], tuple(matrices[i] for i in order)
    return (
        bits[6:] + bits[4:6] + bits[2:4] + bits[:2],
        matrices[::-1],
    )


def launch_tile(
    state: torch.Tensor,
    bits: tuple[int, ...],
    matrices: tuple[torch.Tensor, ...],
    cache: Functions | None = None,
    *,
    omitted: int = 0,
    controlled: bool = False,
    parent_mask: int | None = None,
) -> object:
    """Launch on whole tiles. Each program owns every lane it writes."""
    width = len(bits)
    count = state.numel()
    if not 2 <= width <= 8:
        raise ValueError("shard tiles require two to eight bits")
    # One two-qubit group per thread avoids cross-warp exchanges. Keep
    # the smaller JIT-only launch for a single 256-amplitude shard.
    if width == 2:
        block = 64 if count == 256 else SHARD_ABI["shard-tile2"][2]
    else:
        block = 1 << max(3, 10 - width)
    bridge = width == 8 and len(matrices) == 6
    if (
        (parent_mask is not None and not 0 <= parent_mask < len(ORIENTED_BRIDGES))
        or len(set(bits)) != width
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
    from .. import runtime_tile_aot
    from .aot import function, launch

    # Partial bridges have a positional omission mask. Keep their ABI intact.
    if width == 8 and not omitted and count >= 1 << 23:
        original = bits
        bits, matrices = _order_wide_factors(bits, matrices)
        if bridge and parent_mask is not None and bits != original:
            # Both parent pairs move with their connector.
            parent_mask = ((parent_mask & 3) << 2) | (parent_mask >> 2)
    if width == 6 and count >= 1 << 23 and min(bits[:2]) < 2 and min(bits[4:]) >= 2:
        # Keep the first two pairs in order when low bits span both.
        bits = bits[4:] + bits[:4]
        matrices = matrices[2:] + matrices[:2]
    kind = artifact_kind("factor-bridge" if bridge else f"shard-tile{width}")
    grid = count // (block << width)
    aot_grid = grid
    # Resolve the optional geometry before consuming the zero-start grid.
    # Keep the four-warp grid for older bundles and rejected AOT launches.
    if (
        width == 8
        and (not bridge or omitted in LOW_BRIDGE_MASKS)
        and 1 << 23 <= count <= 1 << 27
        and sum(bit < 4 for bit in bits) >= 3
        and runtime_tile_aot._device_arch(state.device) == 80
    ):
        low = artifact_kind(
            f"shard-bridge{omitted}-low" if bridge else "shard-tile8-low"
        )
        if function(state.device, low, cache) is not None:
            kind = low
            aot_grid = count // (SHARD_ABI[kind][2] << width)
    if (
        controlled
        and not omitted
        and count >= 1 << 23
        and width == 8
        and kind in ("factor-bridge", "shard-tile8")
        and runtime_tile_aot._device_arch(state.device) == 80
    ):
        candidate = artifact_kind(
            "shard-bridge-controlled" if bridge else "shard-tile8-controlled"
        )
        if (
            bridge
            and parent_mask is not None
            and function(state.device, ORIENTED_BRIDGES[parent_mask], cache) is not None
        ):
            kind = ORIENTED_BRIDGES[parent_mask]
        elif function(state.device, candidate, cache) is not None:
            kind = candidate
    if kind == "factor-bridge" and omitted:
        # Resolve before launch so the zero-state grid is consumed once.
        # The dense identity operands remain valid for older bundles.
        variant = (
            artifact_kind(f"shard-bridge{omitted}") if omitted in BRIDGE_MASKS else None
        )
        if variant is not None and function(state.device, variant, cache) is not None:
            kind = variant
    if kind == "shard-tile8-controlled" and count == 1 << 29:
        # The last pair maps to the two least significant lane bits. Keep
        # each control and target together when grouping nearby addresses.
        pairs = sorted(
            range(4), key=lambda i: min(bits[2 * i : 2 * i + 2]), reverse=True
        )
        bits = tuple(bit for i in pairs for bit in bits[2 * i : 2 * i + 2])
        matrices = tuple(matrices[i] for i in pairs)
    args = (state, *matrices, state) if bridge else (state, *matrices)
    scalars = _packed_tile_bits(bits)
    if launch(kind, args, scalars, aot_grid, cache):
        return None
    if bridge:
        from ..factors.bridge import _apply_factor_bridge

        packed = state.view(torch.uint64)
        return _apply_factor_bridge[(grid,)](
            packed,
            *(torch.view_as_real(m) for m in matrices),
            packed,
            *scalars,
            block,
            num_warps=4,
        )
    from .jit import _tile

    return _tile[(grid,)](
        state.view(torch.uint64),
        tuple(torch.view_as_real(m) for m in matrices),
        *scalars,
        width,
        block,
        num_warps=4,
    )
