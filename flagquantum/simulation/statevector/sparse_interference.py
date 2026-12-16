"""Bounded pure-state propagation for static phase and interference networks."""

from collections.abc import Sequence

import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.gate_matrix import gate_matrix

from .reversible_support import apply_network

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
        elif op.name not in _DIAGONAL and op.name not in _PERMUTE and op.name != "swap":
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
    prefix: list[int] = []
    for op in steps:
        if op.name != "h" or op.wires[0] in prefix:
            break
        prefix.append(op.wires[0])
    if 1 << len(prefix) > limit:
        raise ValueError("intermediate sparse state exceeds max_support")
    labels = torch.arange(1 << len(prefix), dtype=torch.int64, device=device)
    indices = torch.zeros_like(labels)
    for bit, wire in enumerate(prefix):
        indices |= ((labels >> bit) & 1) << (width - 1 - wire)
    amplitudes = torch.full(
        indices.shape, 2.0 ** (-len(prefix) / 2), dtype=dtype, device=device
    )
    network: list[tuple[int, int]] = []
    for op in steps[len(prefix) :]:
        masks = tuple(1 << (width - 1 - w) for w in op.wires)
        if op.name in _PERMUTE:
            network.append((sum(masks[:-1]), masks[-1]))
            continue
        if op.name == "swap":
            a, b = masks
            network.extend(((a, b), (b, a), (a, b)))
            continue
        if network:
            indices = apply_network(indices, network)
            network.clear()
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
    return apply_network(indices, network), amplitudes


def marginal_rows(
    indices: torch.Tensor,
    amplitudes: torch.Tensor | None,
    groups: Sequence[Sequence[int]],
) -> list[list[float]]:
    """Aggregate before one host copy. Up to 50 index bits fit exactly in FP64."""
    shifts = [s for group in groups for s in group]
    keys = torch.zeros_like(indices)
    start = 0
    while start < len(shifts):
        end = start + 1
        while end < len(shifts) and shifts[end] == shifts[end - 1] - 1:
            end += 1
        size = end - start
        keys = (keys << size) | ((indices >> shifts[end - 1]) & ((1 << size) - 1))
        start = end
    if amplitudes is None:
        unique, counts = torch.unique(keys, return_counts=True)
        weights = counts.double() / indices.numel()
    else:
        unique, inverse = torch.unique(keys, return_inverse=True)
        weights = torch.zeros_like(unique, dtype=torch.float64)
        weights.scatter_add_(0, inverse, amplitudes.abs().square().double())
    return torch.stack((unique.double(), weights), dim=1).cpu().tolist()
