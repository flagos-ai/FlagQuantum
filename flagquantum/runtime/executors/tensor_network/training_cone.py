"""Exact backward support for local Pauli expectations on product inputs."""

from dataclasses import dataclass, replace
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction, ensure_circuit_ir
from flagquantum.simulation.gate_matrix import _PARAMETER_BATCH_WINDOW
from flagquantum.simulation.tensor_network.local import _build_tensor_network_plan
from flagquantum.simulation.tensor_network.models import TensorNetworkContractionPlan

_Axes = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class TrainingCone:
    """A per-call program retaining the original live angle tensors."""

    program: CircuitIR
    axes: _Axes
    device: torch.device
    omitted: tuple[torch.Tensor, ...]

    def bind(self) -> TensorNetworkContractionPlan:
        # Nonfinite angles do not define unitary gates. Never silently discard
        # them, including after an update to a parameter shared with a live gate.
        with torch.no_grad():
            if self.omitted and not bool(
                torch.isfinite(torch.stack(self.omitted)).all()
            ):
                raise ValueError("nonfinite rotation outside the observable support")
        return _build_tensor_network_plan(
            self.program,
            bsz=1,
            device=self.device,
            dtype=torch.complex128,
            write_cache=False,
            training=True,
        )


def training_cone(source: Any, axes: _Axes, world_size: int) -> TrainingCone | None:
    """Cancel disjoint unitaries against their adjoints from output to input."""
    if (
        not hasattr(source, "to_ir")
        or getattr(source, "n_qubits", 0) < 32
        or source.bsz != 1
        or source.dtype != torch.complex128
        or getattr(source, "_inputs", None) is not None
        or getattr(source, "_parameter_bindings", None) is not None
        or _PARAMETER_BATCH_WINDOW.get() is not None
        or torch.compiler.is_compiling()
        or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    ir = ensure_circuit_ir(source)
    active = {wire for axis in axes for wire in axis}
    if not active or min(active) < 0 or max(active) >= ir.n_wires:
        return None
    kept: list[Instruction] = []
    omitted: list[torch.Tensor] = []
    device = torch.device(source.device)
    angle_device: torch.device | None = None
    rotations = 0
    for op in reversed(ir.instructions):
        if op.metadata or op.matrix is not None:
            return None
        if op.name == "cx" and not op.params and len(op.wires) == 2:
            if not active.isdisjoint(op.wires):
                active.update(op.wires)
                kept.append(op)
            continue
        if (
            op.name not in ("rx", "ry", "rz")
            or len(op.wires) != 1
            or set(op.params) != {"theta"}
        ):
            return None
        angle = op.params["theta"]
        if (
            type(angle) not in (torch.Tensor, torch.nn.Parameter)
            or angle.ndim != 0
            or angle.layout != torch.strided
            or angle.dtype != torch.float64
            or (angle_device is not None and angle.device != angle_device)
            or angle.device.type != device.type
            or (device.index is not None and angle.device != device)
            or not angle.is_leaf
            or not angle.requires_grad
        ):
            return None
        angle_device = angle.device
        if op.wires[0] in active:
            kept.append(op)
            rotations += 1
        else:
            omitted.append(angle)
    # Each retained rotation contributes a distinct binary output bond.
    # Avoid paying for a second program when little work would disappear.
    if (
        rotations < max(2, (world_size - 1).bit_length())
        or 2 * len(kept) > len(ir.instructions)
        or not omitted
        or len(active) == ir.n_wires
    ):
        return None
    index = {wire: i for i, wire in enumerate(sorted(active))}

    def remap(wires: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(index[w] for w in wires)

    program = CircuitIR(
        len(index),
        tuple(replace(op, wires=remap(op.wires)) for op in reversed(kept)),
        dtype="complex128",
    )
    x, y, z = axes
    return TrainingCone(program, (remap(x), remap(y), remap(z)), device, tuple(omitted))
