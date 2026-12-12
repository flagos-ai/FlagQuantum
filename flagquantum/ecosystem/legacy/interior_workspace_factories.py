# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows Qualtran v0.7.0 for_testing/interior_alloc.py.

"""Resolve interior allocation through its authoritative register graph."""

from collections.abc import Mapping

import sympy

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.interior_workspace import (
    interior_workspace_fixture,
    interior_workspace_signature,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.registers import Register
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError


def _interior_factory(
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord | ProgramRecord:
    if set(arguments) != {"n"}:
        raise SerializationError("Interior allocation requires only n")
    width = arguments["n"]
    if type(width) is not int and not isinstance(width, sympy.Expr):
        raise SerializationError(
            "Interior allocation requires an integer or symbolic width"
        )
    signature = tuple(interior_workspace_signature(width))
    if registers is not None and registers != signature:
        raise SerializationError("Invalid interior allocation register signature")
    if type(width) is int and width <= 0:
        return FunctionRecord(name, (), registers=signature)
    return _rename_program(interior_workspace_fixture(width), name)


def interior_workspace_factories() -> dict[str, ComponentFactory]:
    """Provide the interior allocation constructor without example imports."""
    return {
        "qualtran.bloqs.for_testing.interior_alloc.InteriorAlloc": _interior_factory
    }
