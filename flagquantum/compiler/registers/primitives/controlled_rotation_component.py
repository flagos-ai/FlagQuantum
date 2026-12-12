# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from locked Qualtran v0.7.0 rotation.py CZPowGate and CRz.

"""Retain exact controlled-rotation calls and shared measured And cleanup."""

from math import pi

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ....core.parameters import Parameter, ParameterExpression
from ..component_adjoint import adjoint_component_program
from ..component_builder import ComponentProgramBuilder
from ..component_control import positive_control_signature
from ..component_gate_function import bit_gate_function
from ..control.conjunction_program import and_component_program
from ..control.controlled_and_component import positive_controlled_and_program
from .global_phase import _finite_angle
from .pauli_rotation_component import RotationAngle, z_power_function


def controlled_z_power_program(exponent: RotationAngle) -> ProgramRecord:
    """Phase two positive controls through a produced and measured And target.

    The two q elements are MSB-first through ports. The And owners allocate
    and erase their temporary target. Binding supplies one clean work qubit.
    """
    compute = and_component_program((1, 1), name="compute")
    erase = and_component_program((1, 1), name="erase", uncompute=True)
    phase = z_power_function("z_power", exponent)
    builder = ComponentProgramBuilder(
        Signature((Register("q", quantum_bit_type(), (2,)),)),
        (*compute.functions, *erase.functions, phase),
    )
    result = builder.call_dict("compute", {"ctrl": builder.inputs["q"]})
    target = builder.call_dict("z_power", {"q": result["target"]})["q"]
    controls = builder.call_dict("erase", {"ctrl": result["ctrl"], "target": target})[
        "ctrl"
    ]
    return builder.finalize({"q": controls})


def positive_controlled_cz_power_program(
    exponent: RotationAngle, *, control_count: int = 1
) -> ProgramRecord:
    """Retain Controlled(CZPow)'s compute, controlled phase and erase calls.

    ctrl and the MSB-first q pair are through ports. Source Controlled(And)
    has no decomposition; its explicit native realization owns private prefix
    storage. No source primitive-stream or default-cost equivalence is implied.
    """
    import numpy as np

    if type(control_count) is not int or control_count < 1:
        raise ValueError("Controlled CZ requires positive control count")
    builder = ComponentProgramBuilder(
        positive_control_signature(
            Signature((Register("q", quantum_bit_type(), (2,)),)), control_count
        ),
        (),
    )
    names = tuple(builder.inputs)[:control_count]
    result = builder.call_program(
        positive_controlled_and_program(control_count=control_count), builder.inputs
    )
    middle = (
        controlled_z_power_program(exponent)
        if control_count == 1
        else positive_controlled_cz_power_program(
            exponent, control_count=control_count - 1
        )
    )
    middle_names = tuple(r.name for r in middle.functions[0].registers or ())[:-1]
    phase = builder.call_program(
        middle,
        {
            **dict(zip(middle_names, (result[n] for n in names[:-1]), strict=True)),
            "q": np.array([result[names[-1]], result["target"]], dtype=object),
        },
    )
    phased = np.asarray(phase["q"])
    result = builder.call_program(
        positive_controlled_and_program(uncompute=True, control_count=control_count),
        {
            **dict(zip(names[:-1], (phase[n] for n in middle_names), strict=True)),
            names[-1]: phased[0],
            "q": result["q"],
            "target": phased[1],
        },
    )
    return builder.finalize(result)


def controlled_rz_program(
    angle: RotationAngle, *, adjoint: bool = False
) -> ProgramRecord:
    """Retain the source's two phase powers and two CNOTs in radians.

    ctrl and q are one-bit through ports. The source division order is kept
    for numerical values and owned symbolic expressions. This uses no work.
    """
    if type(adjoint) is not bool:
        raise ValueError("Controlled Rz adjoint must be boolean")
    half: RotationAngle = (
        ParameterExpression("div", (ParameterExpression("div", (angle, pi)), 2))
        if isinstance(angle, (Parameter, ParameterExpression))
        else (_finite_angle(angle) / pi) / 2
    )
    cnot = bit_gate_function(
        "cnot",
        (Register("ctrl", quantum_bit_type()), Register("target", quantum_bit_type())),
        CircuitIR(2, (Instruction("cx", (0, 1)),)),
    )
    builder = ComponentProgramBuilder(
        Signature.build(ctrl=1, q=1),
        (
            z_power_function("positive", half),
            z_power_function("negative", -half),
            cnot,
        ),
    )
    ctrl, q = builder.inputs["ctrl"], builder.inputs["q"]
    for phase in ("positive", "negative"):
        q = builder.call_dict(phase, {"q": q})["q"]
        result = builder.call_dict("cnot", {"ctrl": ctrl, "target": q})
        ctrl, q = result["ctrl"], result["target"]
    record = builder.finalize({"ctrl": ctrl, "q": q})
    return (
        adjoint_component_program(
            record, {"positive": "negative", "negative": "positive", "cnot": "cnot"}
        )
        if adjoint
        else record
    )
