"""Register-resident CUDA shard rotations and CX permutations."""

from __future__ import annotations

from functools import lru_cache

import torch


def rotate_shard(
    state: torch.Tensor,
    gates: tuple[tuple[int, torch.Tensor], ...],
    *,
    permutation: (
        tuple[
            torch.Tensor, torch.Tensor, tuple[int, ...], tuple[int, ...], torch.Tensor
        ]
        | None
    ) = None,
) -> torch.Tensor:
    """Apply disjoint matrices using local, least-significant-bit positions."""
    width = len(gates)
    count = state.numel()
    block = 128
    if (
        width not in (2, 4)
        or count.bit_count() != 1
        or count < block << width
        or count > 1 << 30
        or state.shape[0] != 1
        or state.data_ptr() % 8
    ):
        raise ValueError("invalid in-place rotation tile")
    ordered = sorted(gates, key=lambda item: item[0])
    bits = [bit for bit, _ in ordered]
    if len(set(bits)) != width or bits[0] < 0 or bits[-1] >= count.bit_length() - 1:
        raise ValueError("rotation bits must be distinct and local")
    if any(
        m.shape != (2, 2)
        or m.dtype != state.dtype
        or m.device != state.device
        or not m.is_contiguous()
        for _, m in ordered
    ):
        raise ValueError(
            "rotation matrices must be contiguous 2x2 tensors on the shard device"
        )
    matrices = [torch.view_as_real(m) for _, m in ordered]
    if width == 2:
        bits *= 2
        matrices *= 2
    columns = [0] * 4
    controls = targets = None
    output = state
    length = 0
    if permutation is not None:
        controls, targets, c, t, output = permutation
        columns = list(_inverse_columns(tuple(bits), c, t))
        length = len(c)
    from ..aot.catalog import artifact_kind
    from .aot import launch

    kind = artifact_kind(
        f"shard-gather{width}" if permutation is not None else f"shard-rotate{width}"
    )
    tensors = (
        state,
        *matrices,
        output,
        controls if controls is not None else state,
        targets if targets is not None else state,
    )
    if launch(kind, tensors, (*bits, length, *columns), count // (block << width)):
        return output
    from .jit import _rotate

    _rotate[(count // (block << width),)](
        torch.view_as_real(state),
        *matrices,
        *bits,
        width,
        block,
        torch.view_as_real(output),
        controls,
        targets,
        length,
        *columns,
        permutation is not None,
        num_warps=4,
    )
    return output


@lru_cache(maxsize=256)
def _inverse_columns(
    bits: tuple[int, ...], controls: tuple[int, ...], targets: tuple[int, ...]
) -> tuple[int, ...]:
    images = [1 << bit for bit in bits]
    for control, target in zip(reversed(controls), reversed(targets), strict=True):
        images = [i ^ (((i >> control) & 1) << target) for i in images]
    return tuple(images)


@lru_cache(maxsize=128)
def _routes(
    width: int, operands: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    """Map logical lanes to registers between successive matrix operations."""
    from ..tiles.amplitude import _lane_terms

    routes = []
    lanes = range(1 << width)
    registers = tuple(lanes)
    for wires in operands:
        if len(wires) == 2:
            registers = tuple(
                registers[_lane_terms(i, wires, "cx")[0][0]] for i in lanes
            )
        else:
            # Place both inputs of each butterfly in consecutive registers.
            # Swapping bit zero with its active bit is self-inverse.
            bit = wires[0]
            flip = (1 << bit) | 1
            pairs = tuple(i ^ (flip if (i ^ (i >> bit)) & 1 else 0) for i in lanes)
            routes.append(tuple(registers[i] for i in pairs))
            registers = pairs
    return (*routes, registers)


def apply_layer_word(
    state: torch.Tensor,
    word: tuple[tuple[int, ...], ...],
    matrices: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Operate on a closed set of two to four shard address bits."""
    bits = tuple(dict.fromkeys(b for gate in word for b in gate))
    width = len(bits)
    size = state.numel()
    if (
        not 2 <= width <= 4
        or not 2 <= len(word) <= 12
        or not matrices
        or len(matrices) != sum(len(g) == 1 for g in word)
        or any(len(g) not in (1, 2) or len(set(g)) != len(g) for g in word)
        or min(bits) < 0
        or max(bits) >= size.bit_length() - 1
        or state.shape[0] != 1
        or size.bit_count() != 1
        or size < 128 << width
        or state.data_ptr() % 8
        or any(
            m.shape != (2, 2)
            or not m.is_contiguous()
            or m.device != state.device
            or m.dtype != state.dtype
            for m in matrices
        )
    ):
        raise ValueError("invalid shard layer word")
    operands = tuple(tuple(bits.index(b) for b in gate) for gate in word)
    padded = bits + (0,) * (4 - width)
    ordered = tuple(sorted(bits)) + (0,) * (4 - width)
    from .jit import _layer_word

    _layer_word[(size >> (width + 7),)](
        torch.view_as_real(state),
        tuple(torch.view_as_real(m) for m in matrices),
        *padded,
        *ordered,
        width,
        _routes(width, operands),
        128,
        num_warps=4,
    )
    return state
