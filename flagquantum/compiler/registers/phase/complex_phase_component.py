# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Root order follows locked Qualtran v0.7.0 ComplexPhaseOracle.

"""Compose encoder-owned work, bounded ArcTan and source-selected phase calls."""

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ....core.ir.program.register_bindings import RegisterBinding
from ..component_builder import BindingCollection, ComponentProgramBuilder
from ..component_control import positive_control_signature
from ..component_graph import _collections, _elements


def complex_phase_oracle_program(
    encoder: ProgramRecord,
    erase_encoder: ProgramRecord,
    arctan: ProgramRecord,
    erase_arctan: ProgramRecord,
    phases: tuple[ProgramRecord, ...],
    *,
    target_names: tuple[str, ...],
    controlled: bool = False,
    control_count: int | None = None,
) -> ProgramRecord:
    """Preserve exact child calls without reversing measurement primitives.

    Encoded words, phase outputs and each child's private work are distinct
    lifetimes. Encoder targets start zero; the supplied inverse must erase them
    after phase evaluation. All other ports remain caller-owned.
    """
    if type(controlled) is not bool:
        raise ValueError("Complex phase control mode must be boolean")
    count = int(controlled) if control_count is None else control_count
    if type(count) is not int or count < 0:
        raise ValueError("Complex phase control count must be nonnegative")
    modules = (encoder, erase_encoder, arctan, erase_arctan, *phases)
    if any(
        record.physical_context is not None or not record.functions
        for record in modules
    ):
        raise ValueError("Complex phase requires logical child Programs")
    ports = encoder.functions[0].registers
    angle_ports = arctan.functions[0].registers
    if (
        ports is None
        or angle_ports is None
        or not Signature(ports).thru_registers_only
        or not Signature(angle_ports).thru_registers_only
        or erase_encoder.functions[0].registers != ports
        or erase_arctan.functions[0].registers != angle_ports
        or len(set(target_names)) != len(target_names)
        or not set(target_names) <= {r.name for r in ports}
    ):
        raise ValueError("Complex phase requires exact THRU pairs and target ownership")
    control_ports = ports[:count]
    angle_controls = angle_ports[:count]
    if count and (
        len(control_ports) != count
        or len(angle_controls) != count
        or any(
            port.shape != ()
            or port.dtype != quantum_bit_type()
            or port.dtype.classical_bits
            for port in (*control_ports, *angle_controls)
        )
    ):
        raise ValueError("Complex phase positive owners require leading control bits")
    if any(port.name in target_names for port in control_ports):
        raise ValueError("Complex phase control cannot be an encoder target")
    data_ports = ports[count:]
    angle_data = angle_ports[count:]
    by_name = {register.name: register for register in data_ports}
    targets = tuple(by_name[name] for name in target_names)
    outer = tuple(r for r in ports if r.name not in target_names)
    angle = {r.name: r for r in angle_data}
    if set(angle) - {"select", "sign", "target"} or "sign" not in angle:
        raise ValueError("Complex phase requires the ArcTan select/sign/target layout")
    width = sum(int(r.total_bits()) for r in targets)
    precision = int(angle["target"].total_bits()) if "target" in angle else 0
    if (
        any(r.dtype.classical_bits for r in targets)
        or width != (int(angle["select"].total_bits()) if "select" in angle else 0)
        or angle["sign"].total_bits() != 1
        or len(phases) != 2 * precision
        or any(
            phase.functions[0].registers is None
            or not Signature(phase.functions[0].registers).thru_registers_only
            or sum(int(r.total_bits()) for r in phase.functions[0].registers)
            != 2 + count
            or any(r.bitsize != 1 for r in phase.functions[0].registers)
            for phase in phases
        )
    ):
        raise ValueError("Complex phase requires matching bit layouts and phase stages")
    signature = positive_control_signature(
        Signature(tuple(r for r in outer if r not in control_ports)), count
    )
    builder = ComponentProgramBuilder(signature)
    outer_controls = tuple(signature)[:count]
    controls: list[RegisterBinding] = []
    for port in outer_controls:
        value = builder.inputs[port.name]
        assert isinstance(value, RegisterBinding)
        controls.append(value)

    def take_controls(
        values: dict[str, BindingCollection], control_layout: tuple[Register, ...]
    ) -> None:
        controls.clear()
        for port in control_layout:
            value = values.pop(port.name)
            assert isinstance(value, RegisterBinding)
            controls.append(value)

    state = {r.name: builder.inputs[r.name] for r in outer if r not in control_ports}
    state.update(
        _collections(
            targets,
            (builder.allocate(dtype=r.dtype) for r in targets for _ in r.all_idxs()),
        )
    )
    sign = builder.allocate(dtype=angle["sign"].dtype)
    magnitude = builder.allocate(dtype=angle["target"].dtype) if precision else None
    state.update(zip((p.name for p in control_ports), controls, strict=True))
    state = builder.call_program(encoder, state, entry=encoder.functions[0].name)
    take_controls(state, control_ports)
    bits = [
        bit
        for word in _elements(state.pop(r.name) for r in targets)
        for bit in builder.split(word)
    ]
    operands = {"sign": sign}
    if width:
        operands["select"] = builder.join(bits, angle["select"].dtype)
    if magnitude is not None:
        operands["target"] = magnitude
    operands = {
        **dict(zip((p.name for p in angle_controls), controls, strict=True)),
        **operands,
    }
    values = builder.call_program(arctan, operands, entry=arctan.functions[0].name)
    take_controls(values, angle_controls)
    returned_sign = values["sign"]
    assert isinstance(returned_sign, RegisterBinding)
    sign = returned_sign
    returned_magnitude = values.pop("target", None)
    if returned_magnitude is not None:
        assert isinstance(returned_magnitude, RegisterBinding)
        digits = builder.split(returned_magnitude)
        for index, phase in enumerate(phases):
            stage_ports = phase.functions[0].registers
            assert stage_ports is not None
            result = builder.call_program(
                phase,
                _collections(
                    stage_ports,
                    ((*controls, sign, digits[index // 2])),
                ),
                entry=phase.functions[0].name,
            )
            elements = tuple(_elements(result.values()))
            controls[:] = elements[:count]
            sign, digits[index // 2] = elements[count:]
        values["target"] = builder.join(digits, angle["target"].dtype)
    values["sign"] = sign
    values = {
        **dict(zip((p.name for p in angle_controls), controls, strict=True)),
        **values,
    }
    values = builder.call_program(
        erase_arctan, values, entry=erase_arctan.functions[0].name
    )
    take_controls(values, angle_controls)
    restored = values.pop("select", None)
    if restored is not None:
        assert isinstance(restored, RegisterBinding)
        bits = list(builder.split(restored))
    else:
        bits = []
    words = []
    offset = 0
    for register in targets:
        for _ in register.all_idxs():
            size = int(register.bitsize)
            words.append(builder.join(bits[offset : offset + size], register.dtype))
            offset += size
    state.update(_collections(targets, words))
    state.update(zip((p.name for p in control_ports), controls, strict=True))
    state = builder.call_program(
        erase_encoder, state, entry=erase_encoder.functions[0].name
    )
    for binding in _elements(values.values()):
        builder.free(binding)
    take_controls(state, control_ports)
    for binding in _elements(state.pop(r.name) for r in targets):
        builder.free(binding)
    state = {
        **dict(zip((p.name for p in outer_controls), controls, strict=True)),
        **state,
    }
    return builder.finalize(state)
