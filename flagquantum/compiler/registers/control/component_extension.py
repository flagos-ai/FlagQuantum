# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 ControlledViaAnd.get_ctrl_system.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/mcmt/controlled_via_and.py

"""Extend stored controlled components by merging clauses at their original body."""

from collections.abc import Callable, Mapping

from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature

from ....core.ir.program import ProgramRecord
from ..component_builder import BindingCollection, ComponentProgramBuilder
from ..component_control import (
    ControlAdder,
    control_component_via_predicate,
    quantum_control_signature,
)
from ..component_graph import _call_entry
from .component_predicate import validate_control_ports
from .control_predicate import ControlRegister

StructuredControlAdder = Callable[
    [
        ComponentProgramBuilder,
        tuple[BindingCollection, ...],
        dict[str, BindingCollection],
    ],
    tuple[tuple[BindingCollection, ...], tuple[BindingCollection, ...]],
]


def extend_component_control_system(
    record: ProgramRecord,
    controlled: Mapping[str, ControlAdder],
    existing_controls: tuple[Register, ...],
    existing_patterns: tuple[ControlRegister, ...] | None,
    additional_controls: tuple[Register, ...],
    additional_patterns: tuple[ControlRegister, ...] | None,
    entry: str = "main",
) -> tuple[ProgramRecord, StructuredControlAdder]:
    """Return a combined wrapper and the source's control-extracting adder.

    The record is the original forward body. Existing names identify the controls
    popped from the adder's mutable input dictionary. Additional descriptor names
    label tuple positions. Generated control names depend only on forward data
    names. New clauses precede old ones. The builder must contain the returned
    module's definitions. The adder returns new controls, then old controls and
    data in declaration order. Predicate and child cleanup use existing owners.

    Invalid descriptors and name collisions raise ValueError. Missing old inputs
    raise KeyError after earlier successful pops, as in the original callback.
    Builder failures retain the existing binding-consumption behavior. None
    marks unknown activation. If either group is unknown the combined predicate
    follows the source's whole-spec HasLength rule, including known groups.
    """
    function = _call_entry(record, entry)
    assert function.registers is not None
    validate_control_ports(existing_controls, existing_patterns)
    validate_control_ports(additional_controls, additional_patterns)
    if {r.name for r in existing_controls} & {r.name for r in function.registers}:
        raise ValueError("existing control names conflict with forward data ports")
    descriptors = (*additional_controls, *existing_controls)
    signature = quantum_control_signature(
        Signature(function.registers),
        tuple((register.dtype, register.shape_symbolic) for register in descriptors),
    )
    combined = tuple(signature)[: len(descriptors)]
    names = tuple(register.name for register in combined)
    patterns = (
        None
        if additional_patterns is None or existing_patterns is None
        else (*additional_patterns, *existing_patterns)
    )
    module = control_component_via_predicate(
        record, controlled, combined, patterns, entry
    )
    new_count = len(additional_controls)

    def add(
        builder: ComponentProgramBuilder,
        controls: tuple[BindingCollection, ...],
        values: dict[str, BindingCollection],
    ) -> tuple[tuple[BindingCollection, ...], tuple[BindingCollection, ...]]:
        old = tuple(values.pop(register.name) for register in existing_controls)
        arguments = dict(zip(names, (*controls, *old), strict=False)) | values
        outputs = builder.call_tuple(entry, arguments)
        return outputs[:new_count], outputs[new_count:]

    return module, add
