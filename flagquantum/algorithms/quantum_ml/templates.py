"""Composable encoders and differentiable entangling layers for ordered qubits."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch

from flagquantum.algorithms.primitives.ansatz import (
    hardware_efficient_ansatz,
    hardware_efficient_parameter_count,
)
from flagquantum.algorithms.quantum_ml.encoding import (
    _resolve_qubits,
    _rotation_gate,
    amplitude_encode,
    angular_encode,
    append_angular_encode,
)
from flagquantum.circuit import Circuit

__all__ = [
    "amplitude_encode",
    "angular_encode",
    "append_angular_encode",
    "append_entangling_layers",
    "entangling_shape",
    "hardware_efficient_ansatz",
    "hardware_efficient_parameter_count",
    "initial_weights",
]

Style = Literal["basic", "strong"]


def entangling_shape(
    layers: int, n_qubits: int, *, style: Style = "basic"
) -> tuple[int, ...]:
    """Return (layers, qubits) for one axis or (layers, qubits, 3) for Z-Y-Z."""
    if any(type(n) is not int or n < 1 for n in (layers, n_qubits)):
        raise ValueError("layers and n_qubits must be positive integers")
    if style not in ("basic", "strong"):
        raise ValueError("style must be 'basic' or 'strong'")
    return (layers, n_qubits) if style == "basic" else (layers, n_qubits, 3)


def initial_weights(
    layers: int,
    n_qubits: int,
    *,
    seed: int,
    style: Style = "basic",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Draw leaf weights uniformly in [-π, π) without changing global RNG state."""
    shape = entangling_shape(layers, n_qubits, style=style)
    if not dtype.is_floating_point:
        raise TypeError("weights require a floating point dtype")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    samples = torch.empty(shape, dtype=dtype, device="cpu")
    samples.uniform_(-torch.pi, torch.pi, generator=generator)
    return samples.to(device).requires_grad_()


def append_entangling_layers(
    circuit: Circuit,
    weights: torch.Tensor,
    qubits: Sequence[int],
    *,
    style: Style = "basic",
    axis: str | None = None,
    distances: Sequence[int] | None = None,
) -> None:
    """Append rotations followed by directed CX gates in the given qubit order.

    Basic layers rotate about X unless another axis is requested. Strong layers
    apply RZ, RY and RZ in order. On two qubits basic uses one CX and strong
    uses both directions. Single-qubit layers omit entanglers.

    Args:
        circuit: Destination, modified in place after input validation.
        weights: Real tensor with shape given by entangling_shape.
        qubits: Distinct positions in the destination circuit.
        style: Rotation and entanglement convention.
        axis: X, Y or Z for a basic layer only.
        distances: One forward ring offset per layer. Basic defaults to 1,
            strong cycles from 1 through the register width minus one.
            Omit for a single qubit.

    Examples:
        >>> from flagquantum.algorithms.quantum_ml.templates import initial_weights
        >>> circuit = Circuit(3)
        >>> append_entangling_layers(circuit, initial_weights(2, 2, seed=7), [2, 0])
    """
    if not isinstance(weights, torch.Tensor) or not weights.is_floating_point():
        raise TypeError("weights must be a floating point tensor")
    width = len(qubits)
    layers = weights.shape[0] if weights.ndim else 0
    expected = entangling_shape(layers, width, style=style)
    if weights.shape != expected:
        raise ValueError(f"expected weights with shape {expected}")
    torch._assert_async(torch.isfinite(weights).all(), "weights must be finite")
    ordered = _resolve_qubits(qubits, width, noun="weights")
    if max(ordered) >= circuit.n_qubits:
        raise ValueError("qubit outside the circuit")
    if style == "strong" and axis is not None:
        raise ValueError("axis is only supported for basic layers")
    if axis is not None and (
        not isinstance(axis, str) or axis.upper() not in ("X", "Y", "Z")
    ):
        raise ValueError("axis must be X, Y or Z")
    if distances is not None:
        if len(distances) != layers or any(
            type(d) is not int or not 0 < d < width for d in distances
        ):
            raise ValueError("distances require one offset in [1, n_qubits) per layer")

    for layer, angles in enumerate(weights):
        if style == "basic":
            gate = _rotation_gate(axis or "X")
            for qubit, angle in zip(ordered, angles, strict=True):
                circuit.gate(gate, qubit, theta=angle)
        else:
            for qubit, (first, middle, last) in zip(ordered, angles, strict=True):
                circuit.rz(qubit, first).ry(qubit, middle).rz(qubit, last)
        if width == 1:
            continue
        offset = 1 if style == "basic" else 1 + layer % (width - 1)
        if distances is not None:
            offset = distances[layer]
        controls = ordered[:1] if width == 2 and style == "basic" else ordered
        for position, control in enumerate(controls):
            circuit.cx(control, ordered[(position + offset) % width])
