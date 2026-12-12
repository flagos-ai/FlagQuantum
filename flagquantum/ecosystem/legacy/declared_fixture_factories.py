# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows Qualtran v0.7.0 for_testing/with_call_graph.py at
# bcb17bb25360ed68ce3bc084645db3e929799389.

"""Resolve the declaration-only fixture without inventing an executable body."""

from collections.abc import Mapping

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.core.ir.program import FunctionRecord
from flagquantum.core.types.registers import Register
from flagquantum.errors import SerializationError


def _declared_factory(
    name: str,
    registers: tuple[Register, ...] | None,
    arguments: Mapping[str, ResolvedArgument],
) -> FunctionRecord:
    if arguments:
        raise SerializationError("Declared fixture has no constructor arguments")
    if registers is not None and registers != ():
        raise SerializationError("Declared fixture has an empty register signature")
    return FunctionRecord(name, (), registers=())


def declared_fixture_factories() -> dict[str, ComponentFactory]:
    """Provide the source constructor with its original empty signature."""
    return {
        "qualtran.bloqs.for_testing.with_call_graph.TestBloqWithCallGraph": (
            _declared_factory
        )
    }
