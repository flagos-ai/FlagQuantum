# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Dependency ownership follows locked source controlled and adjoint protocols.

"""Own exact native children of the source phase constructor protocols."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.controlled_factories import (
    controlled_via_and_factories,
)
from flagquantum.ecosystem.legacy.word_factories import _rename_program

from ...compiler.formats.component_library.arguments import ControlSpecification
from ...compiler.formats.component_library.control_specs import (
    control_registers_from_spec,
)
from ...compiler.registers.component_adjoint import adjoint_component_calls
from ...compiler.registers.component_builder import (
    BindingCollection,
    ComponentProgramBuilder,
)
from ...compiler.registers.component_control import (
    ControlAdder,
    control_component_calls,
)
from ...compiler.registers.component_gate_function import bit_gate_function
from ...compiler.registers.component_graph import _collections, _elements
from ...compiler.registers.control.component_predicate import control_predicate_program
from ...compiler.registers.control.control_predicate import ControlRegister
from ...compiler.registers.control.controlled_predicate_component import (
    positive_controlled_predicate_program,
)
from ...compiler.registers.control.multi_control_component import (
    merged_pauli_control_program,
)
from ...core.ir.program import FunctionRecord, ProgramRecord
from ...errors import SerializationError

Pair = tuple[ProgramRecord, ProgramRecord]


@dataclass(frozen=True)
class PhaseOwner:
    """Exact directions and explicitly selected source control protocols.

    ``total`` distributes a literal Controlled constructor through stored calls;
    ``select`` implements the child's get-control choice, including merged
    predicates. Neither is inferred from the pair's signature.
    """

    pair: Pair
    positive: Callable[[], PhaseOwner] | None
    components: tuple[Pair, ...] | None = None
    total: Callable[[ControlSpecification], PhaseOwner] | None = None
    select: Callable[[ControlSpecification], PhaseOwner] | None = None


def reverse_owner(owner: PhaseOwner) -> PhaseOwner:
    """Rebuild the current stored inverse, preserving explicit control owners."""
    backward = (
        adjoint_component_calls(owner.pair[0], owner.components)
        if owner.components is not None
        else owner.pair[1]
    )
    positive, total, select = owner.positive, owner.total, owner.select
    return PhaseOwner(
        (backward, owner.pair[0]),
        ((lambda: reverse_owner(positive())) if positive is not None else None),
        owner.components,
        ((lambda spec: reverse_owner(total(spec))) if total is not None else None),
        ((lambda spec: reverse_owner(select(spec))) if select is not None else None),
    )


def predicate_owner(child: PhaseOwner, spec: ControlSpecification) -> PhaseOwner:
    """Select the original predicate wrapper around an explicitly owned child.

    Only callers that know the source selects ControlledViaAnd use this owner.
    Further source controls merge clauses, retaining the original positive child.
    """
    if child.positive is None:
        raise SerializationError("Missing predicate positive-control owner")
    positive = child.positive()

    def build(direction: int) -> ProgramRecord:
        original = child.pair[direction]
        selected = _rename_program(positive.pair[direction], "__fq_phase_positive")
        root = original.functions[0]
        assert root.registers is not None
        data_ports = Signature(root.registers)
        selected_root = selected.functions[0]
        assert selected_root.registers is not None
        ports = Signature(selected_root.registers)

        def provider(atom: FunctionRecord) -> tuple[ProgramRecord, ControlAdder]:
            if atom != root:
                raise SerializationError("Unknown predicate child definition")

            def add(
                builder: ComponentProgramBuilder,
                control: BindingCollection,
                values: dict[str, BindingCollection],
            ) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
                inputs = _collections(
                    ports.lefts(), (*_elements((control,)), *_elements(values.values()))
                )
                outputs = builder.call_program(
                    selected, inputs, entry=selected_root.name
                )
                returned = tuple(_elements(outputs.values()))
                data = _collections(data_ports.rights(), returned[1:])
                return returned[0], tuple(data.values())

            return selected, add

        factory = controlled_via_and_factories(control_system=provider)[
            "qualtran.bloqs.mcmt.controlled_via_and.ControlledViaAnd"
        ]
        result = factory("phase_predicate", None, {"subbloq": root, "ctrl_spec": spec})
        assert isinstance(result, ProgramRecord)
        return result

    pair = build(0), build(1)
    children = predicate_children(spec, positive)
    components = exact_pairs(children)
    result = PhaseOwner(
        pair,
        lambda: predicate_owner(
            child,
            ControlSpecification(((quantum_bit_type(), np.array(1)), *spec.clauses)),
        ),
        components,
        lambda extra: controlled_owner(result, children, extra),
        lambda extra: predicate_owner(
            child, ControlSpecification((*extra.clauses, *spec.clauses))
        ),
    )
    return result


def exact_pairs(children: tuple[PhaseOwner, ...]) -> tuple[Pair, ...]:
    pairs = tuple(child.pair for child in children)
    return (*pairs, *((backward, forward) for forward, backward in pairs))


def controlled_owner(
    parent: PhaseOwner,
    children: tuple[PhaseOwner, ...],
    spec: ControlSpecification | None = None,
) -> PhaseOwner:
    """Apply each explicitly owned child control to the actual stored parent."""
    if any(child.positive is None for child in children):
        raise SerializationError("Missing exact controlled phase dependency")
    if spec is None:
        positive = tuple(
            child.positive() for child in children if child.positive is not None
        )
    else:
        positive = tuple(
            (
                child.select(spec)
                if child.select is not None
                else predicate_owner(child, spec)
            )
            for child in children
        )
    recipes = tuple(
        item
        for child, selected in zip(children, positive, strict=True)
        for item in (
            (child.pair[0], selected.pair[0]),
            (child.pair[1], selected.pair[1]),
        )
    )
    layout = (
        None
        if spec is None
        else tuple((dtype, values.shape) for dtype, values in spec.clauses)
    )
    forward = control_component_calls(parent.pair[0], recipes, control_layout=layout)
    components = exact_pairs(positive)
    backward = adjoint_component_calls(forward, components)
    result = PhaseOwner(
        (forward, backward),
        lambda: controlled_owner(result, positive),
        components,
        lambda extra: controlled_owner(result, positive, extra),
    )
    return result


def _predicate_owner(
    controls: tuple[Register, ...],
    patterns: tuple[ControlRegister, ...],
    count: int = 0,
) -> PhaseOwner:
    if count:
        pair = tuple(
            positive_controlled_predicate_program(
                controls, patterns, control_count=count, uncompute=direction
            )
            for direction in (False, True)
        )
    else:
        pair = tuple(
            control_predicate_program(
                controls,
                patterns,
                name="predicate_erase" if direction else "predicate_compute",
                uncompute=direction,
            )
            for direction in (False, True)
        )
    return PhaseOwner(
        (pair[0], pair[1]), lambda: _predicate_owner(controls, patterns, count + 1)
    )


def _x_owner(count: int = 0) -> PhaseOwner:
    if count <= 2:
        signature = (
            Signature.build(q=1),
            Signature.build(ctrl=1, target=1),
            Signature(
                (
                    Register("ctrl", quantum_bit_type(), (2,)),
                    Register("target", quantum_bit_type()),
                )
            ),
        )[count]
        module = ProgramRecord(
            (
                bit_gate_function(
                    "predicate_x",
                    tuple(signature),
                    CircuitIR(
                        count + 1,
                        (
                            Instruction(
                                ("x", "cx", "ccx")[count], tuple(range(count + 1))
                            ),
                        ),
                    ),
                ),
            )
        )
    else:
        module = merged_pauli_control_program((1, 1), "x", scalar_controls=count - 2)
    select: Callable[[ControlSpecification], PhaseOwner] | None = None
    if count >= 2:
        # Toffoli.get_ctrl_system appends its existing two-bit control clause.
        # Later ControlledViaAnd selections prepend to that same merged spec.
        previous = (
            *((quantum_bit_type(), np.array(1)) for _ in range(count - 2)),
            (quantum_bit_type(), np.array([1, 1])),
        )

        def merged(spec: ControlSpecification) -> PhaseOwner:
            return predicate_owner(
                _x_owner(), ControlSpecification((*spec.clauses, *previous))
            )

        select = merged
    return PhaseOwner((module, module), lambda: _x_owner(count + 1), select=select)


def predicate_children(
    spec: ControlSpecification, phase: PhaseOwner
) -> tuple[PhaseOwner, ...]:
    """Reuse the exact predicate owners selected by ControlledViaAnd."""
    patterns = control_registers_from_spec(spec.clauses)
    count = sum(pattern.width * len(pattern.values) for pattern in patterns)
    if count == 1:
        return (_x_owner(), phase) if patterns[0].bits() == (0,) else (phase,)
    controls = tuple(
        Register(f"ctrl_{i}", dtype, values.shape)
        for i, (dtype, values) in enumerate(spec.clauses)
    )
    return _predicate_owner(controls, patterns), phase
