"""CPU reference for capped, balanced checkerboard trajectories.

Unlike the untruncated reference, this isolates numerical disagreement at
a fixed bond cap. It does not replace any accuracy or performance gate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from benchmarks.mps_forward_parity import Case, Gate, Sites


def balanced_sites(case: Case, gates: Sequence[Gate]) -> Sites:
    """Apply original gates in complex128 with independent NumPy SVDs."""
    if case.family != "brickwork" or min(case.wires, case.depth, case.cap) < 1:
        raise ValueError("Expected a positive-size brickwork case")
    zero = np.array([1, 0], dtype=np.complex128).reshape(1, 2, 1)
    sites = [zero] * case.wires
    cx = np.eye(4)[[0, 1, 3, 2]]
    sequence = iter(gates)
    for layer in range(case.depth):
        for i in range(case.wires):
            item = next(sequence, None)
            if item is None or item[0] != (i,) or item[1].shape != (2, 2):
                raise ValueError("Expected one rotation per site in order")
            rotation = item[1].detach().cpu().resolve_conj().numpy()
            if not np.isfinite(rotation).all():
                raise ValueError("Nonfinite rotation")
            sites[i] = rotation @ sites[i]
        for i in range(layer % 2, case.wires - 1, 2):
            item = next(sequence, None)
            if (
                item is None
                or item[0] != (i, i + 1)
                or not np.array_equal(item[1].detach().cpu().resolve_conj().numpy(), cx)
            ):
                raise ValueError("Expected a forward adjacent CX")
            x, y = sites[i : i + 2]
            a, b = x.shape[0], y.shape[-1]
            pair = x.reshape(a * 2, -1) @ y.reshape(-1, 2 * b)
            # Control-one rows interchange the two target blocks.
            pair[1::2] = pair[1::2].reshape(a, 2, b)[:, ::-1].reshape(a, 2 * b)
            u, s, vh = np.linalg.svd(pair, full_matrices=False)
            rank = min(len(s), case.cap, 2 * x.shape[-1])
            scale = np.sqrt(s[:rank])
            sites[i] = (u[:, :rank] * scale).reshape(a, 2, rank)
            sites[i + 1] = (scale[:, None] * vh[:rank]).reshape(rank, 2, b)
    if next(sequence, None) is not None:
        raise ValueError("Unexpected trailing gate")
    return [torch.from_numpy(site) for site in sites]


def balanced_norm2(case: Case, gates: Sequence[Gate]) -> float:
    """Contract the squared norm without materializing a dense state."""
    env = np.ones((1, 1), dtype=np.complex128)
    for site in balanced_sites(case, gates):
        a, b = site.numpy().transpose(1, 0, 2)
        env = a.conj().T @ env @ a + b.conj().T @ env @ b
    norm = float(env.item().real)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid capped reference norm")
    return norm
