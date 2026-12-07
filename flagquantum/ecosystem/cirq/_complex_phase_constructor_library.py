# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructor protocols follow locked Qualtran v0.7.0 ComplexPhaseOracle.

"""Retain exact phase ownership while resolving original constructor wrappers."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.ecosystem.legacy.complex_phase_factories import ComplexPhaseContext
from flagquantum.ecosystem.legacy.controlled_factories import (
    controlled_via_and_factories,
)
from flagquantum.ecosystem.legacy.unitary_block_factories import UnitaryPairOwner
from flagquantum.ecosystem.legacy.word_factories import _rename_program

from ...compiler.formats.component_library.arguments import ControlSpecification
from ...compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from ...compiler.registers.component_adjoint import adjoint_component_calls
from ...compiler.registers.component_control import (
    ControlAdder,
    component_program_control_adder,
)
from ...core.ir.program import FunctionRecord, ProgramRecord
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
    reverse_owner,
)
from ._complex_phase_stages import (
    typed_complex_phase_library_factories,
    typed_phase_children,
)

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
    control_encoder_owner: (
        Callable[[FunctionRecord, ControlSpecification], _PhaseOwner] | None
    ) = None,
) -> dict[str, ComponentFactory]:
    """Bind known encoder pairs; never infer an inverse from a signature.

    The positive encoder owner supplies the actual upstream-selected control
    specialization. Nondefault total controls require control_encoder_owner,
    including its actual child control choices; they are never guessed from
    ports. Child contexts are built only when those controls are requested.
    Exact pairs stay private to this catalogue resolution;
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
            return reverse_owner(provider())

        return build

    def store(
        name: str,
        registers: tuple[Register, ...] | None,
        pair: _Pair,
        positive: Callable[[], _PhaseOwner] | None,
        components: tuple[_Pair, ...] | None = None,
        total: Callable[[ControlSpecification], _PhaseOwner] | None = None,
    ) -> ProgramRecord:
        forward, backward = (
            _rename_program(pair[0], name),
            _rename_program(pair[1], name + "_inverse"),
        )
        if registers is not None and forward.functions[0].registers != registers:
            raise SerializationError("Transformed complex phase signature differs")
        owners[forward.functions[0]] = _PhaseOwner(
            (forward, backward), positive, components, total
        )
        owners[backward.functions[0]] = _PhaseOwner(
            (backward, forward),
            reverse(positive) if positive is not None else None,
            components,
            (lambda spec: reverse_owner(total(spec))) if total is not None else None,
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

        def encoder_dependencies(pair: _Pair) -> _PhaseOwner:
            def selected(spec: ControlSpecification) -> _PhaseOwner:
                if control_encoder_owner is None:
                    raise SerializationError(
                        "Missing exact nondefault encoder control owner"
                    )
                return control_encoder_owner(pair[0].functions[0], spec)

            return _PhaseOwner(
                pair,
                lambda: encoder_dependencies(
                    positive_encoder_owner(pair[0].functions[0])
                ),
                select=selected,
            )

        def with_total(
            pair: _Pair, current: ComplexPhaseContext, count: int
        ) -> _PhaseOwner:
            def total(spec: ControlSpecification) -> _PhaseOwner:
                children = typed_phase_children(
                    current,
                    encoder_dependencies(current.encoder_pair),
                    precision,
                    count,
                )
                return controlled_owner(result, children, spec)

            result = _PhaseOwner(
                pair,
                lambda: build_positive(current.encoder_pair[0].functions[0], count + 1),
                _context_pairs(current),
                total,
            )
            return result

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
            return with_total(pair, received.pop(), count)

        complete = with_total(pairs[root], context, 0)
        return store(
            name,
            registers,
            pairs[root],
            complete.positive,
            complete.components,
            complete.total,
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
        total = child.total
        return store(
            name,
            registers,
            (backward, child.pair[0]),
            reverse(child.positive) if child.positive is not None else None,
            child.components,
            ((lambda spec: reverse_owner(total(spec))) if total is not None else None),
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
        if set(arguments) != {"subbloq", "ctrl_spec"} or not isinstance(
            spec, ControlSpecification
        ):
            raise SerializationError(
                "Total phase control requires its child and control specification"
            )
        child = arguments["subbloq"]
        assert isinstance(child, FunctionRecord)
        if (
            len(spec.clauses) == 1
            and spec.clauses[0][0] == quantum_bit_type()
            and spec.clauses[0][1].shape == ()
            and spec.clauses[0][1].item() == 1
        ):
            result = positive_pair(child)
        else:
            total = owner(child).total
            if total is None:
                raise SerializationError("Missing exact total phase control context")
            result = total(spec)
        return store(
            name,
            registers,
            result.pair,
            result.positive,
            result.components,
            result.total,
        )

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
            lambda spec: controlled_owner(parent, children, spec),
        )

    return {
        _PHASE: phase,
        _ADJOINT: adjoint,
        _CONTROLLED: controlled,
        _PREDICATE: predicate,
    }
