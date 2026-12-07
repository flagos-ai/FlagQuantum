# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Follows locked Qualtran v0.7.0 bookkeeping/auto_partition.py.

"""Resolve source-serializable empty partition layouts with explicit child bodies."""

from collections.abc import Callable, Mapping
from dataclasses import replace

from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.layout.auto_partition import AutoPartition
from flagquantum.compiler.registers.layout.component_auto_partition import (
    auto_partition_component_program,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.registers import Register
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError


def auto_partition_factories(
    child_owner: Callable[[FunctionRecord], ProgramRecord],
) -> dict[str, ComponentFactory]:
    """Retain child semantics through an explicit complete Program provider.

    Empty partitions have a valid original qubit representation. Nonempty
    heterogeneous tuples fail the original array encoder and remain outside
    this constructor intake. Direct typed layouts use the existing owner.
    """

    def factory(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        child = arguments.get("bloq")
        if (
            not {"bloq", "partitions"} <= arguments.keys()
            or arguments.keys() - {"bloq", "partitions", "left_only"}
            or not isinstance(child, FunctionRecord)
        ):
            raise SerializationError(
                "Auto partition requires a resolved child and partitions"
            )
        partitions = arguments["partitions"]
        if not isinstance(partitions, tuple) or partitions:
            raise SerializationError(
                "Original partition tuple wire intake requires an empty layout"
            )
        left_only = arguments.get("left_only", False)
        if type(left_only) not in (int, bool) or left_only not in (0, 1):
            raise SerializationError("Auto partition left_only must be binary")
        record = child_owner(child)
        if child not in record.functions:
            raise SerializationError(
                "Auto partition context must retain the resolved child"
            )
        packed = auto_partition_component_program(
            record,
            AutoPartition((), left_only=bool(left_only)),
            entry=child.name,
            name=name + ".packed",
        )
        entry = next(fn for fn in packed.functions if fn.name == name + ".packed")
        if registers is not None and registers != entry.registers:
            raise SerializationError("Invalid auto partition register signature")
        ordered = replace(
            packed, functions=(entry, *(fn for fn in packed.functions if fn != entry))
        )
        return _rename_program(ordered, name)

    return {"qualtran.bloqs.bookkeeping.auto_partition.AutoPartition": factory}
