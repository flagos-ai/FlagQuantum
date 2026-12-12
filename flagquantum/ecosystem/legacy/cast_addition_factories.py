# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows Qualtran v0.7.0 for_testing/casting.py.

"""Resolve the cast/add/cast teaching source through shared register owners."""

from collections.abc import Mapping

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.layout.cast_addition import cast_add_fixture
from flagquantum.core.ir.program import ProgramRecord
from flagquantum.core.types.registers import Register
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError


def _cast_add_factory(
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> ProgramRecord:
    if arguments.keys() - {"bitsize"}:
        raise SerializationError("Cast addition accepts only bitsize")
    width = arguments.get("bitsize", 4)
    if type(width) is not int:
        raise SerializationError("Cast addition requires a concrete integer width")
    program = _rename_program(cast_add_fixture(width), name)
    entry = next(fn for fn in program.functions if fn.name == name)
    if registers is not None and registers != entry.registers:
        raise SerializationError("Invalid cast addition register signature")
    return program


def cast_addition_factories() -> dict[str, ComponentFactory]:
    """Provide the complete original cast addition constructor."""
    return {"qualtran.bloqs.for_testing.casting.TestCastToFrom": _cast_add_factory}
