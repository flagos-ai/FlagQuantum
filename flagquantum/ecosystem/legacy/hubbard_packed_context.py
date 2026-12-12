# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Constructors adapted from locked Qualtran v0.7.0 Hubbard/packed oracles.

"""Supply packed source examples through existing native Hubbard graph owners."""

from collections.abc import Mapping
from typing import Literal

from flagquantum.compiler.formats.component_library.arguments import (
    ControlSpecification,
)
from flagquantum.compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from flagquantum.compiler.registers.component_builder import (
    BindingCollection,
    ComponentProgramBuilder,
)
from flagquantum.compiler.registers.component_control import ControlAdder
from flagquantum.compiler.registers.control.hubbard_select_component import (
    hubbard_select_program,
)
from flagquantum.compiler.registers.layout.hubbard_signatures import (
    hubbard_preparation_signature,
)
from flagquantum.core.ir.program import FunctionRecord, ProgramRecord
from flagquantum.core.types.register_types import opaque_register_type, quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.core.value_math import ssum
from flagquantum.ecosystem.legacy.block_encoding_factories import ControlledSelect
from flagquantum.ecosystem.legacy.controlled_factories import (
    PositiveControlProvider,
    controlled_via_and_factories,
)
from flagquantum.ecosystem.legacy.hubbard_prepare_factories import (
    PreparationAngles,
    hubbard_prepare_factories,
)
from flagquantum.ecosystem.legacy.modular_addition_factories import _integer
from flagquantum.ecosystem.legacy.packed_oracle_factories import (
    OracleContext,
    packed_oracle_factories,
)
from flagquantum.ecosystem.legacy.word_factories import _rename_program
from flagquantum.errors import SerializationError

_Context = tuple[
    tuple[Register, ...], tuple[Register, ...], tuple[ProgramRecord, ProgramRecord]
]
_SELECT = (
    "qualtran.bloqs.chemistry.hubbard_model.qubitization.select_hubbard.SelectHubbard"
)


def hubbard_packed_oracle_context(
    *,
    angles: PreparationAngles,
    prepare_context: OracleContext | None = None,
    select_context: OracleContext | None = None,
) -> tuple[dict[str, ComponentFactory], OracleContext, OracleContext, ControlledSelect]:
    """Track complete example metadata, with explicit native owners for other oracles.

    Uncontrolled Hubbard SELECT uses the existing exact private scalar carrier.
    Source coefficient conversion is injected; Compiler receives owned angles.
    """
    preparations: dict[FunctionRecord, _Context] = {}
    selections: dict[FunctionRecord, _Context] = {}
    select_recipes: dict[FunctionRecord, tuple[int, int | None]] = {}
    pending: dict[
        FunctionRecord, tuple[Literal["prepare", "select"], _Context, ProgramRecord]
    ] = {}

    def dimension(arguments: Mapping[str, ResolvedArgument]) -> int:
        x, y = _integer(arguments, "x_dim"), _integer(arguments, "y_dim")
        if type(x) is not int or type(y) is not int or x < 1 or x != y:
            raise SerializationError(
                "Hubbard example requires a positive concrete square"
            )
        return x

    def checked(
        name: str, registers: tuple[Register, ...] | None, record: ProgramRecord
    ) -> ProgramRecord:
        if registers is not None and registers != record.functions[0].registers:
            raise SerializationError("Invalid Hubbard oracle register signature")
        return _rename_program(record, name)

    def prepare_pair(
        child: FunctionRecord, pair: tuple[ProgramRecord, ProgramRecord]
    ) -> None:
        ports = child.registers or ()
        preparations[child] = ports[:-1], ports[-1:], pair

    def select(
        name: str,
        registers: tuple[Register, ...] | None,
        arguments: Mapping[str, ResolvedArgument],
    ) -> ProgramRecord:
        if not {"x_dim", "y_dim"} <= arguments.keys() or arguments.keys() - {
            "x_dim",
            "y_dim",
            "control_val",
        }:
            raise SerializationError(
                "Hubbard SELECT requires dimensions and optional control"
            )
        size = dimension(arguments)
        control = arguments.get("control_val")
        if control is not None and (type(control) is not int or control != 1):
            raise SerializationError(
                "Original Hubbard SELECT refuses this control value"
            )
        # Selection descriptors depend on the square geometry, not weights.
        selection = tuple(hubbard_preparation_signature(size))[:-1]
        target = (Register("target", opaque_register_type(2 * size**2)),)
        ports = (
            *(
                (Register("control", quantum_bit_type()),)
                if control is not None
                else ()
            ),
            *selection,
            *target,
        )
        if size == 1:
            forward = ProgramRecord((FunctionRecord("main", (), registers=ports),))
            inverse = forward
        else:
            forward, inverse = (
                hubbard_select_program(
                    size, controlled=control is not None, adjoint=direction
                )
                for direction in (False, True)
            )
        result = checked(name, registers, forward)
        selections[result.functions[0]] = (selection, target, (result, inverse))
        select_recipes[result.functions[0]] = size, control
        return result

    def prepare_owner(child: FunctionRecord) -> _Context:
        if child in pending:
            materialize(child)
        if child in preparations:
            return preparations[child]
        if prepare_context is not None:
            return prepare_context(child)
        raise SerializationError("Missing native PREPARE role context")

    def select_owner(child: FunctionRecord) -> _Context:
        if child in pending:
            materialize(child)
        if child in selections:
            return selections[child]
        if select_context is not None:
            return select_context(child)
        raise SerializationError("Missing native SELECT role context")

    raw = packed_oracle_factories(
        prepare_context=prepare_owner, select_context=select_owner
    )

    def track(
        kind: Literal["prepare", "select"], factory: ComponentFactory
    ) -> ComponentFactory:
        def construct(
            name: str,
            registers: tuple[Register, ...] | None,
            arguments: Mapping[str, ResolvedArgument],
        ) -> FunctionRecord | ProgramRecord:
            result = factory(name, registers, arguments)
            assert isinstance(result, ProgramRecord)
            original = arguments[kind]
            assert isinstance(original, FunctionRecord)
            roles = (
                prepare_owner(original) if kind == "prepare" else select_owner(original)
            )
            # Source wrapper properties use QAny, even when its one-bit signature
            # uses QBit or omits a zero-width port. Keep those roles explicitly.
            selection = (
                Register(
                    "selection",
                    opaque_register_type(ssum(r.total_bits() for r in roles[0])),
                ),
            )
            auxiliary = (
                Register(
                    "junk" if kind == "prepare" else "system",
                    opaque_register_type(ssum(r.total_bits() for r in roles[1])),
                ),
            )
            pending[result.functions[0]] = (
                kind,
                (selection, auxiliary, roles[2]),
                result,
            )
            return result

        return construct

    def materialize(child: FunctionRecord) -> None:
        kind, roles, record = pending.pop(child)
        inverse = raw["qualtran._infra.adjoint.Adjoint"](
            child.name + "_paired_inverse", None, {"subbloq": child}
        )
        assert isinstance(inverse, ProgramRecord)
        context = roles[0], roles[1], (record, inverse)
        (preparations if kind == "prepare" else selections)[child] = context

    def control_owner(
        child: FunctionRecord, value: int
    ) -> tuple[ControlAdder, tuple[tuple[ProgramRecord, ProgramRecord], ...]]:
        if child not in select_recipes or value not in (0, 1):
            raise SerializationError("Missing source SELECT specialized-control owner")
        size, previous = select_recipes[child]
        if previous is not None:
            raise SerializationError(
                "LCU source signature omits the original SELECT control"
            )
        selection, targets, _ = selections[child]
        ports = (Register("control", quantum_bit_type()), *selection, *targets)
        pair = tuple(
            (
                ProgramRecord((FunctionRecord("main", (), registers=ports),))
                if size == 1
                else hubbard_select_program(size, controlled=True, adjoint=direction)
            )
            for direction in (False, True)
        )

        def positive(record: ProgramRecord) -> ControlAdder:
            def add(
                owner: ComponentProgramBuilder,
                control: BindingCollection,
                inputs: dict[str, BindingCollection],
            ) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
                output = owner.call_program(record, {"control": control, **inputs})
                control = output.pop("control")
                return control, tuple(output[reg.name] for reg in child.registers or ())

            return add

        if value == 1:
            return positive(pair[0]), ((pair[0], pair[1]),)
        # Original zero-control fallback is ControlledViaAnd, whose X flips
        # stay inside that child, not directly in the LCU root.
        try:
            import numpy as np
        except ModuleNotFoundError as error:
            raise SerializationError(
                "Controlled oracle metadata requires NumPy"
            ) from error

        def provider_for(module: ProgramRecord) -> PositiveControlProvider:
            def provider(
                original: FunctionRecord,
            ) -> tuple[ProgramRecord, ControlAdder]:
                assert original == child
                return module, positive(module)

            return provider

        controlled = []
        for direction, module in enumerate(pair):
            factory = controlled_via_and_factories(control_system=provider_for(module))[
                "qualtran.bloqs.mcmt.controlled_via_and.ControlledViaAnd"
            ]
            result = factory(
                child.name + f"_zero_control_{direction}",
                None,
                {
                    "subbloq": child,
                    "ctrl_spec": ControlSpecification(
                        ((quantum_bit_type(), np.array(0)),)
                    ),
                },
            )
            assert isinstance(result, ProgramRecord)
            controlled.append(result)

        def add_zero(
            owner: ComponentProgramBuilder,
            control: BindingCollection,
            inputs: dict[str, BindingCollection],
        ) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
            module = controlled[0]
            output = owner.call_program(
                module, {"ctrl": control, **inputs}, entry=module.functions[0].name
            )
            control = output.pop("ctrl")
            return control, tuple(output[reg.name] for reg in child.registers or ())

        return add_zero, ((controlled[0], controlled[1]),)

    factories = dict(raw)
    wrappers: tuple[tuple[Literal["prepare", "select"], str], ...] = (
        (
            "prepare",
            "qualtran.bloqs.state_preparation.black_box_prepare.BlackBoxPrepare",
        ),
        ("select", "qualtran.bloqs.multiplexers.black_box_select.BlackBoxSelect"),
    )
    for kind, identifier in wrappers:
        factories[identifier] = track(kind, raw[identifier])
    factories.update(
        hubbard_prepare_factories(
            angles=angles,
            adjoint_factory=raw["qualtran._infra.adjoint.Adjoint"],
            on_pair=prepare_pair,
        )
    )
    factories[_SELECT] = select
    return factories, prepare_owner, select_owner, control_owner
