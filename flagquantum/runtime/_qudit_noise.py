"""Lower gate-attached noise into explicit mixed CircuitIR channel steps."""

from __future__ import annotations

from dataclasses import replace

from flagquantum.core.ir.mixed import MixedCircuitIR, MixedGate
from flagquantum.core.noise import NoiseModel
from flagquantum.errors import CapabilityError, ValidationError


def attach_noise(ir: MixedCircuitIR, model: NoiseModel) -> MixedCircuitIR:
    if not isinstance(model, NoiseModel):
        raise TypeError("Expected a NoiseModel")
    if model.readout_rules or model.device_profile is not None:
        raise CapabilityError("Mixed execution supports gate channels only")
    for rule in model.rules:
        if rule.wires is not None and (
            not rule.wires
            or len(set(rule.wires)) != len(rule.wires)
            or any(
                type(i) is not int or not 0 <= i < len(ir.dimensions)
                for i in rule.wires
            )
        ):
            raise ValidationError("Invalid noise rule targets")
    matched = set()
    steps = []
    for gate in ir.instructions:
        steps.append(gate)
        for index, rule in enumerate(model.rules):
            if gate.name.lower() not in rule.gate_names:
                continue
            ch = rule.channel
            dims = ch.dimensions or (2,) * ch.n_qubits
            selections: tuple[tuple[int, ...], ...]
            if rule.wires is not None:
                if not set(rule.wires).issubset(gate.targets):
                    continue
                selections = (rule.wires,)
            elif len(dims) == 1:
                selections = tuple(
                    (i,) for i in gate.targets if ir.dimensions[i] == dims[0]
                )
            else:
                selections = (gate.targets,)
            if not selections:
                raise ValidationError("No matching local dimension for noise rule")
            for axes in selections:
                if tuple(ir.dimensions[i] for i in axes) != dims:
                    raise ValidationError(
                        "Noise channel dimensions disagree with selected sites"
                    )
                matched.add(index)
                steps.append(MixedGate("kraus", axes, {"operators": tuple(ch.kraus)}))
    if len(matched) != len(model.rules):
        raise ValidationError("A noise rule matched no circuit instruction")
    return replace(ir, instructions=tuple(steps))
