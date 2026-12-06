# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Literal calls from Qualtran v0.7.0 cryptography/ecc/ec_add.py, ECAdd.

"""Thread the six source stages while retaining logical bystanders."""

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import RegisterSide
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ..component_builder import ComponentProgramBuilder
from ..component_control import quantum_control_signature


def elliptic_curve_addition_program(
    signature: Signature, stages: tuple[ProgramRecord, ...]
) -> ProgramRecord:
    """Compose six exact stages without weakening their one-sided promises."""
    if len(stages) != 6:
        raise ValueError("Elliptic-curve addition requires six source stages")
    builder = ComponentProgramBuilder(signature)
    state = dict(builder.inputs)
    for stage in stages:
        inputs = Signature(stage.functions[0].registers or ()).lefts()
        values = {register.name: state.pop(register.name) for register in inputs}
        state.update(builder.call_program(stage, values, entry=stage.functions[0].name))
    return builder.finalize(state)


def controlled_elliptic_curve_addition_program(
    signature: Signature, stages: tuple[ProgramRecord, ...], *, control_count: int = 1
) -> ProgramRecord:
    """Thread source-ordered scalar prefixes through all six exact stages."""
    if len(stages) != 6:
        raise ValueError("Elliptic-curve addition requires six source stages")
    if type(control_count) is not int or control_count < 1:
        raise ValueError("Curve control count must be a positive integer")
    controlled = signature
    for _ in range(control_count):
        controlled = quantum_control_signature(controlled, ((quantum_bit_type(), ()),))
    control_names = tuple(r.name for r in tuple(controlled)[:control_count])
    builder = ComponentProgramBuilder(controlled)
    state = dict(builder.inputs)
    controls = [state.pop(name) for name in control_names]
    for stage in stages:
        registers = stage.functions[0].registers
        if not registers or len(registers) < control_count:
            raise ValueError("Controlled curve stages require typed ports")
        prefixes, data_ports = registers[:control_count], registers[control_count:]
        if any(
            prefix.dtype != quantum_bit_type()
            or prefix.shape_symbolic
            or prefix.side is not RegisterSide.THRU
            for prefix in prefixes
        ):
            raise ValueError(
                "Controlled curve stage requires a scalar through QBit prefix"
            )
        arguments = {
            register.name: state.pop(register.name)
            for register in Signature(data_ports).lefts()
        }
        outputs = builder.call_program(
            stage,
            {
                **dict(zip((p.name for p in prefixes), controls, strict=True)),
                **arguments,
            },
            entry=stage.functions[0].name,
        )
        controls = [outputs.pop(prefix.name) for prefix in prefixes]
        state.update(outputs)
    return builder.finalize(
        {**dict(zip(control_names, controls, strict=True)), **state}
    )
