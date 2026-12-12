# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructors adapted from locked Qualtran v0.7.0 rotations/*_via_phase_gradient.py.

"""Resolve register-angle and constant kickback through shared native graphs."""

from collections.abc import Mapping

import sympy

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.phase.rz_phase_gradient_component import (
    rz_via_phase_gradient_program,
)
from flagquantum.compiler.registers.phase.zpow_phase_gradient_component import (
    zpow_via_phase_gradient_program,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.fixed_point import fixed_point_register_type
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register, RegisterType
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.modular_addition_factories import _integer
from flagquantum.ecosystem.legacy.rotation_factories import _real_argument
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError


def _rz_factory(
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    if arguments.keys() != {"angle_dtype", "phasegrad_dtype"}:
        raise SerializationError("Gradient Rz requires angle and gradient descriptors")
    angle, gradient = arguments["angle_dtype"], arguments["phasegrad_dtype"]
    if not isinstance(angle, RegisterType) or not isinstance(gradient, RegisterType):
        raise SerializationError("Gradient Rz requires register descriptors")
    ports = tuple(
        Signature.build_from_dtypes(
            q=quantum_bit_type(), angle=angle, phase_grad=gradient
        )
    )
    if registers is not None and registers != ports:
        raise SerializationError("Invalid gradient Rz register signature")
    if angle.quantum_bits == 0 or gradient.quantum_bits == 0:
        return FunctionRecord(name, (), registers=ports)
    return _rename_program(rz_via_phase_gradient_program(angle, gradient), name)


def _zpow_factory(
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    if arguments.keys() != {"exponent", "phase_grad_bitsize"}:
        raise SerializationError(
            "Gradient Z power requires exponent and gradient width"
        )
    exponent = _real_argument(arguments, "exponent")
    width = _integer(arguments, "phase_grad_bitsize")
    ports = tuple(
        Signature.build_from_dtypes(
            q=quantum_bit_type(), phase_grad=fixed_point_register_type(width, width)
        )
    )
    if registers is not None and registers != ports:
        raise SerializationError("Invalid gradient Z power register signature")
    if isinstance(exponent, sympy.Expr) or width == 0:
        return FunctionRecord(name, (), registers=ports)
    return _rename_program(zpow_via_phase_gradient_program(exponent, width), name)


def phase_rotation_factories() -> dict[str, ComponentFactory]:
    """Supply both original constructors with complete existing helper closure."""
    prefix = "qualtran.bloqs.rotations."
    return {
        prefix + "rz_via_phase_gradient.RzViaPhaseGradient": _rz_factory,
        prefix + "zpow_via_phase_gradient.ZPowConstViaPhaseGradient": _zpow_factory,
    }
