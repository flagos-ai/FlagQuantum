# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructor protocols follow locked Qualtran v0.7.0 ComplexPhaseOracle.

"""Retain exact phase ownership while resolving original constructor wrappers."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from ...compiler.formats.legacy_complex_phase_factories import ComplexPhaseContext
from ...compiler.formats.legacy_component_arguments import ControlSpecification
from ...compiler.formats.legacy_component_resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from ...compiler.formats.legacy_controlled_factories import controlled_via_and_factories
from ...compiler.formats.legacy_unitary_block_factories import UnitaryPairOwner
from ...compiler.formats.legacy_word_factories import _rename_program
from ...compiler.registers.component_adjoint import adjoint_component_calls
from ...compiler.registers.component_control import (
    ControlAdder,
    component_program_control_adder,
)
from ...core.ir.program import FunctionRecord, ProgramRecord
from ...core.ir.program.register_types import quantum_bit_type
from ...core.ir.program.registers import Register
from ...errors import SerializationError
from ._complex_phase_library import (
    positive_complex_phase_pair,
)
from ._complex_phase_ownership import (
    PhaseOwner as _PhaseOwner,
)
from ._complex_phase_ownership import (
    controlled_owner,
    exact_pairs,
    predicate_children,
)
from ._complex_phase_stages import typed_complex_phase_library_factories

_Pair = tuple[ProgramRecord, ProgramRecord]
_PHASE = "qualtran.bloqs.mean_estimation.complex_phase_oracle.ComplexPhaseOracle"
_ADJOINT = "qualtran._infra.adjoint.Adjoint"
_CONTROLLED = "qualtran._infra.controlled.Controlled"
_PREDICATE = "qualtran.bloqs.mcmt.controlled_via_and.ControlledViaAnd"


def _context_pairs(context: ComplexPhaseContext) -> tuple[_Pair, ...]:
    if context.inverse_phases is None:
        raise SerializationError("Phase constructors require exact inverse leaves")
    direct = (
        context.encoder_pair,
        context.arctan_pair,
        *tuple(zip(context.phases, context.inverse_phases, strict=True)),
    )
    return (*direct, *((backward, forward) for forward, backward in direct))


def complex_phase_constructor_factories(
    *,
    encoder_owner: UnitaryPairOwner,
    positive_encoder_owner: UnitaryPairOwner,
    target_names: Callable[[FunctionRecord], tuple[str, ...]],
) -> dict[str, ComponentFactory]:
    """Bind known encoder pairs; never infer an inverse from a signature.

    The positive encoder owner supplies the actual upstream-selected control
    specialization. Exact pairs stay private to this catalogue resolution;
    source objects and wrapper metadata never become canonical IR.
    """
    pairs: dict[FunctionRecord, _Pair] = {}
    owners: dict[FunctionRecord, _PhaseOwner] = {}
    contexts: list[ComplexPhaseContext] = []

    def remember(child: FunctionRecord, pair: _Pair) -> None:
        pairs[child] = pair

    base = typed_complex_phase_library_factories(
        encoder_owner=encoder_owner,
        target_names=target_names,
        on_pair=remember,
        on_context=contexts.append,
    )[_PHASE]

    def reverse(provider: Callable[[], _PhaseOwner]) -> Callable[[], _PhaseOwner]:
        def build() -> _PhaseOwner:
            result = provider()
            forward, backward = result.pair
            if result.components is not None:
                backward = adjoint_component_calls(forward, result.components)
            return _PhaseOwner(
                (backward, forward),
                reverse(result.positive) if result.positive is not None else None,
                result.components,
            )

        return build

    def store(
        name: str,
        registers: tuple[Register, ...] | None,
        pair: _Pair,
        positive: Callable[[], _PhaseOwner] | None,
        components: tuple[_Pair, ...] | None = None,
    ) -> ProgramRecord:
        forward, backward = (
            _rename_program(pair[0], name),
            _rename_program(pair[1], name + "_inverse"),
        )
        if registers is not None and forward.functions[0].registers != registers:
            raise SerializationError("Transformed complex phase signature differs")
        owners[forward.functions[0]] = _PhaseOwner(
            (forward, backward), positive, components
        )
        owners[backward.functions[0]] = _PhaseOwner(
            (backward, forward),
            reverse(positive) if positive is not None else None,
            components,
        )
        return forward

    def owner(value: ResolvedArgument) -> _PhaseOwner:
        if not isinstance(value, FunctionRecord) or value not in owners:
            raise SerializationError("Missing exact complex phase constructor context")
        return owners[value]

    def phase(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        result = base(name, registers, arguments)
        root = result.functions[0] if isinstance(result, ProgramRecord) else result
        encoder = arguments["encoder"]
        precision = arguments.get("arctan_bitsize", 32)
        assert isinstance(encoder, FunctionRecord) and type(precision) is int
        targets = target_names(encoder)
        context = contexts.pop()

        def build_positive(current_encoder: FunctionRecord, count: int) -> _PhaseOwner:
            received: list[ComplexPhaseContext] = []
            encoder_pair = positive_encoder_owner(current_encoder)
            pair = positive_complex_phase_pair(
                encoder_pair,
                targets,
                precision,
                on_context=received.append,
                control_count=count,
            )
            return _PhaseOwner(
                pair,
                lambda: build_positive(encoder_pair[0].functions[0], count + 1),
                _context_pairs(received.pop()),
            )

        return store(
            name,
            registers,
            pairs[root],
            lambda: build_positive(encoder, 1),
            _context_pairs(context),
        )

    def adjoint(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        if set(arguments) != {"subbloq"}:
            raise SerializationError("Phase adjoint requires its original subbloq")
        child = owner(arguments["subbloq"])
        backward = (
            adjoint_component_calls(child.pair[0], child.components)
            if child.components is not None
            else child.pair[1]
        )
        return store(
            name,
            registers,
            (backward, child.pair[0]),
            reverse(child.positive) if child.positive is not None else None,
            child.components,
        )

    def positive_pair(child: FunctionRecord) -> _PhaseOwner:
        provider = owner(child).positive
        if provider is None:
            raise SerializationError("Missing nested complex phase control context")
        return provider()

    def positive_adder(child: FunctionRecord) -> tuple[ProgramRecord, ControlAdder]:
        program = _rename_program(
            positive_pair(child).pair[0], child.name + "_positive"
        )
        return program, component_program_control_adder(program)

    predicate_owner = controlled_via_and_factories(control_system=positive_adder)[
        _PREDICATE
    ]

    def controlled(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        spec = arguments.get("ctrl_spec")
        if (
            set(arguments) != {"subbloq", "ctrl_spec"}
            or not isinstance(spec, ControlSpecification)
            or len(spec.clauses) != 1
            or spec.clauses[0][0] != quantum_bit_type()
            or spec.clauses[0][1].shape != ()
            or spec.clauses[0][1].item() != 1
        ):
            raise SerializationError("Total phase control requires one positive QBit")
        child = arguments["subbloq"]
        assert isinstance(child, FunctionRecord)
        result = positive_pair(child)
        return store(name, registers, result.pair, result.positive, result.components)

    def predicate(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        if set(arguments) != {"subbloq", "ctrl_spec"}:
            raise SerializationError("Phase predicate requires child and control spec")
        child = owner(arguments["subbloq"])
        forward = predicate_owner(name, registers, arguments)
        backward = predicate_owner(
            name + "_inverse",
            registers,
            {**arguments, "subbloq": child.pair[1].functions[0]},
        )
        assert isinstance(forward, ProgramRecord) and isinstance(
            backward, ProgramRecord
        )
        spec = arguments["ctrl_spec"]
        assert isinstance(spec, ControlSpecification)
        source_child = arguments["subbloq"]
        assert isinstance(source_child, FunctionRecord)
        selected = positive_pair(source_child)
        children = predicate_children(spec, selected)
        components = exact_pairs(children)
        parent = _PhaseOwner((forward, backward), None, components)
        return store(
            name,
            registers,
            (forward, backward),
            lambda: controlled_owner(parent, children),
            components,
        )

    return {
        _PHASE: phase,
        _ADJOINT: adjoint,
        _CONTROLLED: controlled,
        _PREDICATE: predicate,
    }
