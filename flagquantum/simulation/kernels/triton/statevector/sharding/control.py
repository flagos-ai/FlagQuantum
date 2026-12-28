"""Control subspace packing and local CX launches."""

from __future__ import annotations

from functools import lru_cache

import torch

from .._flat import _cdiv, _require_flat_local_address


@lru_cache(maxsize=256)
def _control_sectors(
    size: int, bit: int, start: int, count: int
) -> tuple[tuple[int, ...], int, int] | None:
    """Map an aligned control-one interval to packed joint-copy slots."""
    if (
        size.bit_count() != 1
        or not 0 <= bit < size.bit_length() - 1
        or count < 256
        or count.bit_count() != 1
        or start < 0
        or start % count
        or start + count > size // 2
    ):
        return None
    # The bundled kernel selects two or three bits. A full half-shard
    # uses two slots in increasing order of the highest free bit.
    width = max(2, size.bit_length() - count.bit_length())
    if width > 3 or size >> width < 256:
        return None
    top = size.bit_length() - 2
    fixed = [i for i in range(top, top - width, -1) if i != bit][: width - 1]
    positions = tuple(sorted([bit, *fixed], reverse=True))
    slots = count // (size >> width)
    patterns = 0
    for slot in range(slots):
        compressed = start + slot * (size >> width)
        mask = (1 << bit) - 1
        index = (compressed & mask) | ((compressed & ~mask) << 1) | (1 << bit)
        pattern = sum(((index >> pos) & 1) << i for i, pos in enumerate(positions))
        patterns |= pattern << (3 * slot)
    return positions, slots, patterns


def _copy_control(
    state: torch.Tensor, packed: torch.Tensor, bit: int, start: int, *, pack: bool
) -> bool:
    if state.shape[0] != 1:
        return False
    geometry = _control_sectors(state.numel(), bit, start, packed.numel())
    if geometry is None:
        return False
    from .aot import move_joint_sectors

    positions, count, patterns = geometry
    return move_joint_sectors(
        state, packed, count=count, patterns=patterns, positions=positions, pack=pack
    )


def pack_complex64_control_one(
    state: torch.Tensor,
    *,
    bit_position: int,
    compressed_start: int,
    compressed_end: int,
) -> torch.Tensor:
    """Pack the control-one subspace without materializing address indices."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton CX pack requires contiguous CUDA complex64 [B, N]")
    chunk_count = compressed_end - compressed_start
    if chunk_count <= 0 or not 0 <= bit_position < state.shape[1].bit_length() - 1:
        raise ValueError("invalid Triton CX pack range or bit position")
    packed = torch.empty(
        (state.shape[0], chunk_count), dtype=state.dtype, device=state.device
    )
    if _copy_control(state, packed, bit_position, compressed_start, pack=True):
        return packed
    block = 256
    from ..gate_jit import _complex64_control_one_pack_kernel

    _complex64_control_one_pack_kernel[(_cdiv(chunk_count * state.shape[0], block),)](
        torch.view_as_real(state),
        torch.view_as_real(packed),
        chunk_count,
        state.shape[0],
        state.stride(0),
        int(bit_position),
        int(compressed_start),
        BLOCK=block,
        num_warps=8,
        num_stages=2,
    )
    return packed


def unpack_complex64_control_one(
    packed: torch.Tensor,
    output: torch.Tensor,
    *,
    bit_position: int,
    compressed_start: int,
) -> None:
    """Scatter a packed control-one subspace without address-index tensors."""

    _require_flat_local_address(output)

    if (
        packed.device.type != "cuda"
        or packed.dtype != torch.complex64
        or packed.ndim != 2
        or not packed.is_contiguous()
        or output.device != packed.device
        or output.dtype != packed.dtype
        or output.ndim != 2
        or not output.is_contiguous()
        or output.shape[0] != packed.shape[0]
    ):
        raise ValueError("Triton CX unpack requires matching CUDA complex64 tensors")
    chunk_count = packed.shape[1]
    if _copy_control(output, packed, bit_position, compressed_start, pack=False):
        return
    block = 256
    from ..gate_jit import _complex64_control_one_unpack_kernel

    _complex64_control_one_unpack_kernel[
        (_cdiv(chunk_count * packed.shape[0], block),)
    ](
        torch.view_as_real(packed),
        torch.view_as_real(output),
        chunk_count,
        packed.shape[0],
        output.stride(0),
        int(bit_position),
        int(compressed_start),
        BLOCK=block,
        num_warps=8,
        num_stages=2,
    )


def apply_complex64_local_cx_inplace(
    state: torch.Tensor,
    *,
    control_bit_position: int,
    target_bit_position: int,
) -> torch.Tensor:
    """Apply a local CNOT as an in-place conditional amplitude permutation."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
    ):
        raise ValueError("Triton local CX requires contiguous CUDA complex64 [B, N]")
    local_bits = state.shape[1].bit_length() - 1
    if (
        not 0 <= control_bit_position < local_bits
        or not 0 <= target_bit_position < local_bits
        or control_bit_position == target_bit_position
    ):
        raise ValueError("control and target must be distinct local address bits")
    pair_count = state.shape[1] // 2
    block_pairs = 256
    grid = (_cdiv(pair_count * state.shape[0], block_pairs),)
    from .aot import launch

    if launch(
        "shard-cx",
        (state,),
        (state.numel(), int(control_bit_position), int(target_bit_position)),
        grid[0],
    ):
        return state
    from ..gate_jit import _complex64_local_cx_kernel

    _complex64_local_cx_kernel[grid](
        torch.view_as_real(state),
        pair_count,
        state.shape[0],
        state.stride(0),
        int(control_bit_position),
        int(target_bit_position),
        BLOCK_PAIRS=block_pairs,
        num_warps=8,
        num_stages=2,
    )
    return state


@lru_cache(maxsize=256)
def _local_cx_segment_positions(
    device_index: int,
    control_bit_positions: tuple[int, ...],
    target_bit_positions: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache immutable device metadata for a compiled CNOT sequence."""

    device = torch.device("cuda", device_index)
    return (
        torch.tensor(control_bit_positions, dtype=torch.int32, device=device),
        torch.tensor(target_bit_positions, dtype=torch.int32, device=device),
    )


def apply_complex64_local_cx_segment(
    state: torch.Tensor,
    *,
    control_bit_positions: tuple[int, ...],
    target_bit_positions: tuple[int, ...],
    output: torch.Tensor,
    rotations: tuple[tuple[int, torch.Tensor], ...] = (),
    inplace: bool = False,
) -> torch.Tensor:
    """Apply a CX sequence, optionally exchanging proven disjoint pairs."""

    _require_flat_local_address(state)

    if (
        state.device.type != "cuda"
        or state.dtype != torch.complex64
        or state.ndim != 2
        or not state.is_contiguous()
        or output.shape != state.shape
        or output.dtype != state.dtype
        or output.device != state.device
        or not output.is_contiguous()
        or (not inplace and output.data_ptr() == state.data_ptr())
    ):
        raise ValueError("compiled CX segment requires distinct complex64 CUDA buffers")
    if not control_bit_positions or len(control_bit_positions) != len(
        target_bit_positions
    ):
        raise ValueError("compiled CX segment requires paired control/target bits")
    local_bits = state.shape[1].bit_length() - 1
    if any(
        control == target
        or not 0 <= control < local_bits
        or not 0 <= target < local_bits
        for control, target in zip(
            control_bit_positions, target_bit_positions, strict=True
        )
    ):
        raise ValueError("compiled CX segment requires distinct local address bits")
    device_index = state.device.index
    if device_index is None:
        raise ValueError("compiled CX segment requires an indexed CUDA device")
    if inplace:
        from ..cx_linear import involution
        from .aot import launch

        proof = involution(control_bit_positions, target_bit_positions)
        if (
            proof is None
            or output is not state
            or rotations
            or state.shape[0] != 1
            or local_bits > 30
            or local_bits < 9
            or state.numel() != 1 << local_bits
        ):
            raise ValueError(
                "in-place CX requires a single power-of-two shard and an involution"
            )
        parity, flip = proof
        if flip:
            grid = state.numel() // 512
            if not launch("shard-parity", (state,), (parity, flip), grid):
                from .involution import _parity

                _parity[(grid,)](state.view(torch.uint64), parity, flip)
        else:
            controls, targets = _local_cx_segment_positions(
                device_index, control_bit_positions, target_bit_positions
            )
            grid = state.numel() // 256
            length = len(control_bit_positions)
            if not launch(
                "shard-involution", (state, controls, targets), (length,), grid
            ):
                from .involution import _involution

                _involution[(grid,)](
                    state.view(torch.uint64), controls, targets, length
                )
        return state
    controls, targets = _local_cx_segment_positions(
        device_index,
        control_bit_positions,
        target_bit_positions,
    )
    total_count = state.numel()
    block = 256
    if rotations:
        from .rotation import rotate_shard

        return rotate_shard(
            state,
            rotations,
            permutation=(
                controls,
                targets,
                control_bit_positions,
                target_bit_positions,
                output,
            ),
        )
    from .aot import launch

    if launch(
        "shard-network",
        (state, output, controls, targets),
        (len(control_bit_positions),),
        total_count // block,
    ):
        return output
    from ..gate_jit import _complex64_local_cx_segment_kernel

    _complex64_local_cx_segment_kernel[(_cdiv(total_count, block),)](
        torch.view_as_real(state),
        torch.view_as_real(output),
        controls,
        targets,
        state.shape[1],
        total_count,
        SEGMENT_LENGTH=len(control_bit_positions),
        BLOCK=block,
        num_warps=8,
        num_stages=2,
    )
    return output


__all__ = [
    "pack_complex64_control_one",
    "unpack_complex64_control_one",
    "apply_complex64_local_cx_inplace",
    "apply_complex64_local_cx_segment",
]
