# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows Qualtran v0.7.0 for_testing/many_registers.py at
# bcb17bb25360ed68ce3bc084645db3e929799389.

"""Resolve shaped demonstration constructors and declaration-only companions."""

from collections.abc import Mapping
from functools import partial
from typing import Literal

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.layout.shaped_demonstration import (
    companion_signatures,
    multi_register_fixture,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.registers import Register
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError

_Kind = Literal[
    "TestMultiRegister", "TestBoundedQUInt", "TestQFxp", "TestMultiTypedRegister"
]


def _shaped_factory(
    kind: _Kind,
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    if arguments:
        raise SerializationError("Shaped fixtures have no constructor arguments")
    if kind == "TestMultiRegister":
        program = _rename_program(multi_register_fixture(), name)
        signature = next(fn.registers for fn in program.functions if fn.name == name)
        if registers is not None and registers != signature:
            raise SerializationError("Invalid shaped fixture register signature")
        return program
    index = ("TestBoundedQUInt", "TestQFxp", "TestMultiTypedRegister").index(kind)
    signature = tuple(companion_signatures()[index])
    if registers is not None and registers != signature:
        raise SerializationError("Invalid shaped fixture register signature")
    return FunctionRecord(name, (), registers=signature)


def shaped_fixture_factories() -> dict[str, ComponentFactory]:
    """Provide all four source keys with original physical refusal boundaries."""
    kinds: tuple[_Kind, ...] = (
        "TestMultiRegister",
        "TestBoundedQUInt",
        "TestQFxp",
        "TestMultiTypedRegister",
    )
    return {
        "qualtran.bloqs.for_testing.many_registers."
        + kind: partial(_shaped_factory, kind)
        for kind in kinds
    }
