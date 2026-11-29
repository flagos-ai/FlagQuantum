# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Dependency ownership follows locked source controlled and adjoint protocols.

# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Ownership follows the locked source adjoint and controlled protocols.

"""Own exact native children of the source phase constructor protocols."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ...compiler.formats.legacy_component_arguments import ControlSpecification
from ...compiler.formats.legacy_control_specs import control_registers_from_spec
from ...compiler.registers.component_adjoint import adjoint_component_calls
from ...compiler.registers.component_control import (
    control_component_calls,
)
from ...compiler.registers.component_gate_function import bit_gate_function
from ...compiler.registers.control.component_predicate import control_predicate_program
from ...compiler.registers.control.control_predicate import ControlRegister
from ...compiler.registers.control.controlled_predicate_component import (
    positive_controlled_predicate_program,
)
from ...compiler.registers.control.multi_control_component import (
    merged_pauli_control_program,
)
from ...core.ir import CircuitIR, Instruction
from ...core.ir.program import ProgramRecord
from ...core.ir.program.register_types import quantum_bit_type
from ...core.ir.program.registers import Register
from ...core.ir.program.signatures import Signature
from ...errors import SerializationError

Pair = tuple[ProgramRecord, ProgramRecord]


@dataclass(frozen=True)
class PhaseOwner:
    pair: Pair
    positive: Callable[[], PhaseOwner] | None
    components: tuple[Pair, ...] | None = None


def exact_pairs(children: tuple[PhaseOwner, ...]) -> tuple[Pair, ...]:
    pairs = tuple(child.pair for child in children)
    return (*pairs, *((backward, forward) for forward, backward in pairs))


def controlled_owner(
    parent: PhaseOwner, children: tuple[PhaseOwner, ...]
) -> PhaseOwner:
    """Apply each explicitly owned child control to the actual stored parent."""
    if any(child.positive is None for child in children):
        raise SerializationError("Missing exact controlled phase dependency")
    positive = tuple(
        child.positive() for child in children if child.positive is not None
    )
    recipes = tuple(
        item
        for child, selected in zip(children, positive, strict=True)
        for item in (
            (child.pair[0], selected.pair[0]),
            (child.pair[1], selected.pair[1]),
        )
    )
    forward = control_component_calls(parent.pair[0], recipes)
    components = exact_pairs(positive)
    backward = adjoint_component_calls(forward, components)
    result = PhaseOwner(
        (forward, backward), lambda: controlled_owner(result, positive), components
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
    return PhaseOwner((module, module), lambda: _x_owner(count + 1))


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
