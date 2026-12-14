"""Bounded pure-state propagation for static phase and interference networks."""

from collections.abc import Sequence

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.gate_matrix import gate_matrix

_MIX = {"h", "u3", "rx", "ry"}
_DIAGONAL = {"z", "s", "sdg", "t", "tdg", "phase", "rz", "cz", "cphase", "rzz"}
_PERMUTE = {"x", "cx", "ccx"}
_CAP = 1 << 16


def support_bound(steps: Sequence[Instruction], width: int) -> int | None:
    """Upper bound for static branching. No truncation or allocation."""
    if not 1 <= width <= 50:
        return None
    mixes = 0
    for op in steps:
        if op.matrix is not None or op.metadata:
            return None
        if op.name in _MIX:
            mixes += 1
        elif op.name not in _DIAGONAL and op.name not in _PERMUTE:
            return None
        if any(type(v) not in (int, float) for v in op.params.values()):
            return None
    if not mixes:
        return None
    return 1 << min(mixes, width)


def _mix(
    indices: torch.Tensor,
    amplitudes: torch.Tensor,
    mask: int,
    matrix: torch.Tensor,
    limit: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Match the two input legs before applying the gate. Their contributions
    # must add as complex amplitudes, including when they cancel exactly.
    bases, inverse = torch.unique(indices & ~mask, return_inverse=True)
    pairs = amplitudes.new_zeros((bases.numel(), 2))
    pairs[inverse, ((indices & mask) != 0).long()] = amplitudes
    left, right = pairs.unbind(1)
    mixed = torch.stack(
        (
            matrix[0, 0] * left + matrix[0, 1] * right,
            matrix[1, 0] * left + matrix[1, 1] * right,
        ),
        dim=1,
    )
    rows, bits = torch.where(mixed != 0)
    if rows.numel() > limit:
        raise ValueError("intermediate sparse state exceeds max_support")
    return bases[rows] | (bits * mask), mixed[rows, bits]


def sparse_state(
    steps: Sequence[Instruction],
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    max_support: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return occupied labels and amplitudes for a checked zero-input program."""
    if support_bound(steps, width) is None:
        raise ValueError(
            "expected a uniform H prefix or supported static interference circuit on up to 50 wires"
        )
    limit = min(_CAP, max_support)
    indices = torch.zeros(1, dtype=torch.int64, device=device)
    amplitudes = torch.ones(1, dtype=dtype, device=device)
    for op in steps:
        masks = tuple(1 << (width - 1 - w) for w in op.wires)
        if op.name in _PERMUTE:
            controls = sum(masks[:-1])
            if controls:
                indices ^= ((indices & controls) == controls).long() * masks[-1]
            else:
                indices ^= masks[-1]
            continue
        matrix = gate_matrix(op, bsz=1, device=device, dtype=dtype).reshape(
            1 << len(masks), 1 << len(masks)
        )
        if op.name in _MIX:
            indices, amplitudes = _mix(indices, amplitudes, masks[0], matrix, limit)
        else:
            local = torch.zeros_like(indices)
            for mask in masks:
                local = (local << 1) | ((indices & mask) != 0).long()
            amplitudes *= matrix.diagonal()[local]
    return indices, amplitudes
