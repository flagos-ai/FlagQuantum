"""Differentiable IQP and repeated data encodings for one or many feature rows."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, pairwise

import torch

from flagquantum.algorithms.quantum_ml.encoding import _resolve_qubits
from flagquantum.circuit import Circuit


def _prepare(
    features: torch.Tensor, qubits: Sequence[int] | None
) -> tuple[Circuit, list[int]]:
    if features.ndim not in (1, 2) or not features.numel():
        raise ValueError("expected a feature vector or nonempty batch of vectors")
    if features.dtype not in (torch.float32, torch.float64):
        raise ValueError("features must be finite float32 or float64 values")
    torch._assert_async(torch.isfinite(features).all(), "features must be finite")
    selected = _resolve_qubits(qubits, features.shape[-1], noun="features")
    circuit = Circuit(
        max(selected) + 1,
        bsz=1 if features.ndim == 1 else features.shape[0],
        device=features.device,
        dtype=torch.complex128 if features.dtype == torch.float64 else torch.complex64,
    )
    return circuit, selected


def iqp_embedding(
    features: torch.Tensor,
    *,
    qubits: Sequence[int] | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
    repeats: int = 1,
) -> Circuit:
    """Apply H then commuting RZ(x_i) and RZZ(x_i x_j) phases per repeat.

    Pairs name physical qubits from the selection, in any order. Omission
    selects all pairs, and an empty sequence disables interactions.
    """
    circuit, selected = _prepare(features, qubits)
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    edges = tuple(combinations(selected, 2)) if pairs is None else tuple(pairs)
    columns = {q: i for i, q in enumerate(selected)}
    seen = set()
    for a, b in edges:
        if (
            type(a) is not int
            or type(b) is not int
            or a not in columns
            or b not in columns
            or a == b
        ):
            raise ValueError("pairs must name two distinct selected qubits")
        edge = frozenset((a, b))
        if edge in seen:
            raise ValueError("duplicate interaction pair")
        seen.add(edge)
    for _ in range(repeats):
        for i, q in enumerate(selected):
            circuit.h(q).rz(q, features[..., i])
        for a, b in edges:
            circuit.rzz(a, b, features[..., columns[a]] * features[..., columns[b]])
    return circuit


def data_reuploading(
    features: torch.Tensor,
    weights: torch.Tensor,
    *,
    qubits: Sequence[int] | None = None,
) -> Circuit:
    """Alternate input RY, trainable RZ/RY and a nearest-neighbor CZ chain.

    Weights have shape (layers, features, 2) and are shared across the batch.
    Each layer reuses the same feature tensor, preserving its gradient.
    """
    circuit, selected = _prepare(features, qubits)
    if (
        weights.ndim != 3
        or weights.shape[0] < 1
        or weights.shape[1:] != (len(selected), 2)
    ):
        raise ValueError("expected weights of shape (layers, features, 2)")
    if weights.dtype != features.dtype or weights.device != features.device:
        raise ValueError("weights must be finite and match feature dtype and device")
    torch._assert_async(torch.isfinite(weights).all(), "weights must be finite")
    for layer in weights:
        for i, q in enumerate(selected):
            circuit.ry(q, features[..., i]).rz(q, layer[i, 0]).ry(q, layer[i, 1])
        for a, b in pairwise(selected):
            circuit.cz(a, b)
    return circuit
