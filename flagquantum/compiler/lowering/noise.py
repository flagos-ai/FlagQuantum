"""Lower noise-model rules into explicit channel instructions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from flagquantum.core.ir.circuit import CircuitIR, Instruction, ensure_circuit_ir
from flagquantum.core.noise import NoiseModel
from flagquantum.core.noise_profile import DeviceNoiseProfile
from flagquantum.core.operators.channels import KrausChannel, thermal_relaxation_channel


def _encode_channel_instruction(
    channel: KrausChannel,
    wires: Sequence[int],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Instruction:
    """Encode a native channel as a FlagQuantum IR instruction."""

    return Instruction(
        name=channel.name,
        wires=tuple(int(wire) for wire in wires),
        # A channel opcode declares its parameters, so the lowered instruction
        # states the probability it was built with instead of leaving a reader to
        # invert it out of the Kraus operators.
        params=dict(channel.parameters),
        matrix=channel.kraus,
        metadata={"is_channel": True, **dict(metadata or {})},
    )


def _profile_channel(
    profile: DeviceNoiseProfile,
    *,
    wire: int,
    duration: float,
    placement: str,
    source_gate_index: int | None,
    source_gate_name: str | None,
) -> Instruction | None:
    if duration <= 0:
        return None
    calibration = profile.calibration_for(wire)
    channel = thermal_relaxation_channel(
        calibration.t1,
        calibration.t2,
        duration,
        excited_population=calibration.excited_population,
    )
    return _encode_channel_instruction(
        channel,
        (wire,),
        metadata={
            "placement": placement,
            "duration": duration,
            "time_unit": profile.time_unit,
            "device_profile_identity": profile.identity,
            "source_gate_index": source_gate_index,
            "source_gate_name": source_gate_name,
        },
    )


def _validate_rule_wires(noise_model: NoiseModel, *, n_wires: int) -> None:
    """Refuse gate-noise rules addressing a qubit the program does not have.

    A rule held to a qubit outside the program width can never match any
    instruction, so it would be accepted and then contribute nothing. This
    mirrors the check ``NoiseModel.add_readout`` already applies to readout
    rules.
    """

    for rule in noise_model.rules:
        for wire in rule.wires or ():
            if wire < 0 or wire >= n_wires:
                raise ValueError(
                    f"noise rule for {rule.gate_names} names wire {wire}, "
                    f"which is outside the program width of {n_wires}"
                )


def _require_a_matched_rule(
    noise_model: NoiseModel, *, matched: bool, ir: CircuitIR
) -> None:
    """Refuse a model that applies no noise at all to this program.

    Partial application is legitimate: a composed device model carries a gate
    vocabulary wider than the circuit under study, and the ``twin`` region
    model relies on that. Total absence is not. The gate-name axis therefore
    cannot be checked per rule without breaking that caller, while the vacuous
    model a misspelled gate name produces is exactly what must not pass
    silently.
    """

    if matched or not noise_model.rules:
        return
    declared = sorted({name for rule in noise_model.rules for name in rule.gate_names})
    present = sorted({instruction.name for instruction in ir})
    raise ValueError(
        f"noise model has no effect on this program: its rules name {declared}, "
        f"and the program contains {present}"
    )


def lower_noise_model(circuit_or_ir: Any, noise_model: NoiseModel | None) -> CircuitIR:
    """Insert channel instructions after matching unitary instructions.

    A rule that cannot apply to the program is refused rather than ignored: the
    model must not leave a caller with a clean result produced without the noise
    they asked for.
    """

    ir = ensure_circuit_ir(circuit_or_ir)
    if noise_model is None:
        return ir
    _validate_rule_wires(noise_model, n_wires=ir.n_wires)
    instructions: list[Instruction] = []
    profile = noise_model.device_profile
    wire_clock = [0.0] * ir.n_wires
    matched = False
    for gate_index, instruction in enumerate(ir):
        if instruction.metadata.get("is_channel"):
            instructions.append(instruction)
            continue
        duration = (
            0.0
            if profile is None
            else profile.duration_for(instruction.name, instruction.wires)
        )
        start = max((wire_clock[wire] for wire in instruction.wires), default=0.0)
        if profile is not None:
            for wire in instruction.wires:
                idle = _profile_channel(
                    profile,
                    wire=wire,
                    duration=start - wire_clock[wire],
                    placement="idle_before_gate",
                    source_gate_index=gate_index,
                    source_gate_name=instruction.name,
                )
                if idle is not None:
                    instructions.append(idle)
        instructions.append(instruction)
        if profile is not None:
            for wire in instruction.wires:
                relaxation = _profile_channel(
                    profile,
                    wire=wire,
                    duration=duration,
                    placement="during_gate_approximation",
                    source_gate_index=gate_index,
                    source_gate_name=instruction.name,
                )
                if relaxation is not None:
                    instructions.append(relaxation)
                wire_clock[wire] = start + duration
        for channel, wires in noise_model.channels_for(instruction):
            matched = True
            instructions.append(_encode_channel_instruction(channel, wires))
    _require_a_matched_rule(noise_model, matched=matched, ir=ir)
    if profile is not None:
        makespan = max(wire_clock, default=0.0)
        for wire in range(ir.n_wires):
            idle = _profile_channel(
                profile,
                wire=wire,
                duration=makespan - wire_clock[wire],
                placement="terminal_idle",
                source_gate_index=None,
                source_gate_name=None,
            )
            if idle is not None:
                instructions.append(idle)
    return replace(ir, instructions=tuple(instructions))


__all__ = ("lower_noise_model",)
