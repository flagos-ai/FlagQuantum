# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Control roles follow locked Qualtran v0.7.0 ECC phase constructors.

"""Thread source controls through named phase roles and exact window owners."""

from collections.abc import Mapping

import numpy as np

from ..algorithms.primitives.elliptic_curve_phase_estimation import (
    phase_addition_points,
)
from ..algorithms.primitives.elliptic_curve_point import ECPoint
from ..compiler.formats.legacy_component_arguments import (
    AffinePointArgument,
    ControlSpecification,
)
from ..compiler.formats.legacy_component_resolution import ResolvedArgument
from ..compiler.formats.legacy_modular_addition_factories import _integer
from ..compiler.registers.component_control import (
    ControlAdder,
    component_program_control_adder,
    control_component_program,
)
from ..compiler.registers.control.component_bookkeeping import (
    bookkeeping_scalar_control_adder,
)
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..core.ir.program.register_types import quantum_bit_type
from ..core.ir.program.signatures import Signature
from ..errors import SerializationError
from ._elliptic_curve_control_library import elliptic_curve_control_factories
from ._elliptic_curve_control_ports import _refused_control
from ._elliptic_curve_phase_adjoint import _program, _stored_child


def control_phase_constructor(
    record: ProgramRecord,
    arguments: Mapping[str, ResolvedArgument],
    *,
    double: bool,
) -> ProgramRecord:
    """Control this known forward constructor without inventing refused bodies."""
    root = record.functions[0]
    if not root.blocks:
        return _refused_control(root.name, Signature(root.registers or ()))
    calls = root.blocks[0].operations
    functions = {function.name: function for function in record.functions}
    adders: dict[str, ControlAdder] = {}

    def declared(child: FunctionRecord) -> None:
        # Original controlled states and measurement shims reject non-THRU
        # decomposition. Their signatures remain available, not physical bodies.
        adders[child.name] = component_program_control_adder(
            _refused_control(
                "controlled_" + child.name, Signature(child.registers or ())
            )
        )

    width = _integer(arguments, "n")
    window = _integer({"window": arguments.get("add_window_size", 1)}, "window")
    if double:
        if len(calls) != 6:
            raise SerializationError("Invalid original double-phase control roles")
        for call in calls[:2]:
            declared(functions[call.callee or ""])
        for index, field in enumerate(("base_point", "public_key")):
            child = functions[calls[index + 2].callee or ""]
            options = {
                "n": width,
                "point": arguments[field],
                "add_window_size": window,
                "mul_window_size": arguments.get("mul_window_size", 1),
            }
            adders[child.name] = component_program_control_adder(
                control_phase_constructor(
                    _stored_child(record, child.name), options, double=False
                )
            )
        for call in calls[4:]:
            child = functions[call.callee or ""]
            adders[child.name] = bookkeeping_scalar_control_adder(child)
    else:
        point = arguments["point"]
        assert (
            isinstance(point, AffinePointArgument)
            and type(width) is int
            and type(window) is int
        )
        points = phase_addition_points(
            width, window, ECPoint(point.x, point.y, point.mod, point.curve_a)
        )
        if len(calls) != width + len(points) + 1:
            raise SerializationError("Invalid original phase control roles")
        for call in (*calls[:width], calls[-1]):
            declared(functions[call.callee or ""])
        curves = elliptic_curve_control_factories()
        for index, current in enumerate(points):
            child = functions[calls[width + index].callee or ""]
            if window == 1:
                # Scalar ECAddR has no original decomposition in either direction.
                declared(child)
                continue
            fields: dict[str, ResolvedArgument] = {
                "n": width,
                "R": AffinePointArgument(
                    current.x, current.y, current.mod, current.curve_a
                ),
                "add_window_size": window,
                "mul_window_size": arguments.get("mul_window_size", 1),
            }
            reference = curves["qualtran.bloqs.cryptography.ecc.ec_add_r.ECWindowAddR"](
                f"{root.name}_window_{index}", None, fields
            )
            controlled = curves["qualtran._infra.controlled.Controlled"](
                f"{root.name}_controlled_window_{index}",
                None,
                {
                    "subbloq": _program(reference).functions[0],
                    "ctrl_spec": ControlSpecification(
                        ((quantum_bit_type(), np.array(1)),)
                    ),
                },
            )
            adders[child.name] = component_program_control_adder(_program(controlled))
    return control_component_program(record, adders, entry=root.name)
