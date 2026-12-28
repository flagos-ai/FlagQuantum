"""A binary quantum convolution tree with shared parameters at each scale."""

from __future__ import annotations

from typing import Literal

import torch

from flagquantum.circuit import Circuit
from flagquantum.dynamic import DynamicCircuit


def quantum_convolution(
    features: torch.Tensor,
    weights: torch.Tensor,
    *,
    pooling: Literal["unitary", "feedback"] = "unitary",
) -> Circuit:
    """Reduce a power-of-two feature vector to one active output on qubit zero.

    Each level shares its (RY, RY, RZZ) parameters across neighboring pairs.
    Pooling applies X on the left conditioned on the right. The unitary form
    leaves unused qubits idle. Feedback measures each discarded qubit into
    its own classical bit and is intended only for local trajectory sampling.
    """
    if (
        features.ndim != 1
        or features.numel() < 2
        or features.numel() & (features.numel() - 1)
    ):
        raise ValueError("feature count must be a power of two of at least two")
    width = features.numel()
    levels = width.bit_length() - 1
    if weights.shape != (levels, 3):
        raise ValueError(f"expected weights shaped ({levels}, 3)")
    if (
        features.dtype not in (torch.float32, torch.float64)
        or features.dtype != weights.dtype
        or features.device != weights.device
    ):
        raise ValueError("use finite weights and matching real precision and device")
    if pooling not in ("unitary", "feedback"):
        raise ValueError("pooling must be unitary or feedback")
    if pooling == "feedback" and (
        features.device.type != "cpu" or features.requires_grad or weights.requires_grad
    ):
        raise ValueError("feedback sampling requires detached CPU inputs")
    builder = DynamicCircuit if pooling == "feedback" else Circuit
    circuit = builder(
        width,
        device=features.device,
        dtype=torch.complex128 if features.dtype == torch.float64 else torch.complex64,
    )
    torch._assert_async(torch.isfinite(features).all(), "features must be finite")
    torch._assert_async(torch.isfinite(weights).all(), "weights must be finite")
    for i, angle in enumerate(features):
        circuit.ry(i, angle)
    active = list(range(width))
    for left_angle, right_angle, interaction in weights:
        for left, right in zip(active[::2], active[1::2], strict=True):
            circuit.ry(left, left_angle).ry(right, right_angle).rzz(
                left, right, interaction
            )
            if pooling == "unitary":
                circuit.cx(right, left)
            else:
                circuit.measure(right, classical_bit=right).conditional(
                    "x", left, classical_bit=right
                )
        active = active[::2]
    return circuit
