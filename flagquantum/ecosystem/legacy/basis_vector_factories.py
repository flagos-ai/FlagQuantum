# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructors follow Qualtran v0.7.0 basic_gates/z_basis.py.

"""Resolve computational kets and checked covectors using shared word owners."""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Literal

import sympy

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.component_basis_vectors import (
    integer_basis_function,
    integer_basis_program,
)
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.register_types import opaque_register_type, quantum_bit_type
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.modular_addition_factories import _integer
from flagquantum.errors import SerializationError

_Kind = Literal[
    "ZeroState", "ZeroEffect", "OneState", "OneEffect", "IntState", "IntEffect"
]


def _basis_factory(
    kind: _Kind,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    state = kind.endswith("State")
    side = RegisterSide.RIGHT if state else RegisterSide.LEFT
    if kind.startswith("Int"):
        if set(arguments) != {"val", "bitsize"}:
            raise SerializationError(
                "Integer basis constructor requires val and bitsize"
            )
        value = arguments["val"]
        if type(value) not in (int, float) and not isinstance(value, sympy.Expr):
            raise SerializationError(
                "Integer basis value requires owned scalar metadata"
            )
        assert isinstance(value, (int, float, sympy.Expr))
        width = _integer(arguments, "bitsize")
        dtype = quantum_bit_type() if width == 1 else opaque_register_type(width)
        signature = (Register("val", dtype, side=side),)
        if type(value) is int and type(width) is int and not 0 <= value < 2**width:
            raise SerializationError("Integer basis value does not fit its width")
        if isinstance(width, sympy.Expr) or type(value) is not int or width == 0:
            result: FunctionRecord | ProgramRecord = integer_basis_function(
                name, dtype, value, state=state
            )
        else:
            result = integer_basis_program(name, dtype, value, state=state)
    else:
        if arguments.keys() - {"n"}:
            raise SerializationError("Bit basis constructor only accepts n")
        width = _integer({"n": arguments.get("n", 1)}, "n")
        if width != 1:
            raise NotImplementedError("Come back later.")
        dtype = quantum_bit_type()
        signature = (Register("q", dtype, side=side),)
        leaf = integer_basis_function(
            name, dtype, int(kind.startswith("One")), state=state
        )
        result = replace(leaf, registers=signature)
    if registers is not None and registers != signature:
        raise SerializationError("Invalid computational basis register signature")
    return result


def basis_vector_factories() -> dict[str, ComponentFactory]:
    """Provide six explicit constructor mappings without SDK or tensor execution.

    Effects use the existing checked clean-release promise and explicit input
    ownership. They never reset or discard an arbitrary unknown quantum input.
    Symbolic and empty integer declarations retain their source body boundaries.
    """
    kinds: tuple[_Kind, ...] = (
        "ZeroState",
        "ZeroEffect",
        "OneState",
        "OneEffect",
        "IntState",
        "IntEffect",
    )
    return {
        "qualtran.bloqs.basic_gates.z_basis." + kind: partial(_basis_factory, kind)
        for kind in kinds
    }


def _x_basis_factory(
    minus: bool,
    state: bool,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    if arguments.keys() - {"n"}:
        raise SerializationError("X basis constructor only accepts n")
    if _integer({"n": arguments.get("n", 1)}, "n") != 1:
        raise NotImplementedError("Come back later.")
    side = RegisterSide.RIGHT if state else RegisterSide.LEFT
    signature = (Register("q", quantum_bit_type(), side=side),)
    if registers is not None and registers != signature:
        raise SerializationError("Invalid X basis register signature")
    if not state:
        # Original as_cirq_op refuses covectors. Tensor contraction has its own
        # owner; a declaration must not invent a physical release or reset.
        return FunctionRecord(name, (), registers=signature)
    prepare = _basis_factory(
        "OneState" if minus else "ZeroState", name + "_prepare", None, {}
    )
    assert isinstance(prepare, FunctionRecord)
    hadamard = bit_gate_function(
        name + "_h",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("h", (0,)),)),
    )
    builder = ComponentProgramBuilder(
        Signature(signature), (prepare, hadamard), name=name
    )
    q = builder.call_dict(prepare.name, {})["q"]
    q = builder.call_dict(hadamard.name, {"q": q})["q"]
    return builder.finalize({"q": q})


def x_basis_vector_factories() -> dict[str, ComponentFactory]:
    """Resolve X kets in source X/H order and retain logical covectors.

    Physical effects retain the original conversion refusal. Their numerical
    covectors remain with the existing tensor owner, outside Compiler.
    """
    return {
        "qualtran.bloqs.basic_gates.x_basis."
        + sign
        + direction: partial(_x_basis_factory, sign == "Minus", direction == "State")
        for sign in ("Plus", "Minus")
        for direction in ("State", "Effect")
    }
