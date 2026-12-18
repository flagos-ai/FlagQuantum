"""Prepare a routed program for calibrated CZ prediction and export."""

from __future__ import annotations

from dataclasses import replace

from flagquantum.compiler.lowering.basis_translation import translate
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.errors import ValidationError

from .model import QPUDigitalTwin


def calibrated_cz_program(
    routed: CircuitIR, twin: QPUDigitalTwin, basis_gates: tuple[str, ...]
) -> CircuitIR:
    """Expand routing SWAPs and CX into the calibrated physical CZ basis.

    The Quafu adapter assigns a duration to CX but attaches the measured
    two-qubit depolarizing channel to CZ. Keep the routed placement intact
    and use the same expanded gates for prediction and deployment.
    """
    profile = twin.noise_model.device_profile
    if profile is None:
        raise ValidationError("Twin routing requires a device noise profile")
    basis = {name.lower() for name in basis_gates}

    def admitted(op: Instruction) -> bool:
        return (not basis or op.name in basis) and (
            len(op.wires) == 1 or op.name == "cz"
        )

    gates: list[Instruction] = []
    for op in routed.instructions:
        leaves: tuple[Instruction, ...]
        if admitted(op):
            leaves = (op,)
        elif op.name in {"swap", "cx"} and op.matrix is None:
            leaves = translate(op, can_run=admitted) or ()
        else:
            leaves = ()
        if not leaves or not all(admitted(item) for item in leaves):
            raise ValidationError(f"Cannot express {op.name} in the target CZ basis")
        for item in leaves:
            profile.duration_for(item.name, item.wires)
            gates.append(item)
    return replace(routed, instructions=tuple(gates))
