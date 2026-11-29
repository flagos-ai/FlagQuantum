# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Typed child selection follows locked Qualtran v0.7.0 ComplexPhaseOracle.

"""Own the named Bloq phase protocol separately from literal SDK gate streams."""

from collections.abc import Callable

import numpy as np

from ...compiler.formats.legacy_complex_phase_factories import (
    ComplexPhaseContext,
    complex_phase_factories,
)
from ...compiler.formats.legacy_component_arguments import ControlSpecification
from ...compiler.formats.legacy_component_resolution import ComponentFactory
from ...compiler.formats.legacy_controlled_factories import (
    PositiveControlProvider,
    _fixed_positive_control,
    controlled_via_and_factories,
)
from ...compiler.formats.legacy_fixed_gate_factories import fixed_gate_factories
from ...compiler.formats.legacy_unitary_block_factories import UnitaryPairOwner
from ...compiler.registers.component_builder import (
    BindingCollection,
    ComponentProgramBuilder,
)
from ...compiler.registers.component_control import ControlAdder
from ...compiler.registers.primitives.controlled_rotation_component import (
    controlled_z_power_program,
    positive_controlled_cz_power_program,
)
from ...compiler.registers.primitives.pauli_rotation_component import z_power_function
from ...core.ir.program import FunctionRecord, ProgramRecord
from ...core.ir.program.register_types import quantum_bit_type
from ...errors import SerializationError


def typed_signed_phase(
    index: int, sign: int, inverse: bool, control_count: int = 0
) -> ProgramRecord:
    """Retain S/T specializations, named CZ decomposition and merged predicates."""
    exponent = (-1 if inverse else 1) / 2 ** (1 + index)
    if sign == 1:
        return (
            controlled_z_power_program(-exponent)
            if control_count == 0
            else positive_controlled_cz_power_program(
                -exponent, control_count=control_count
            )
        )
    provider: PositiveControlProvider
    if index < 2:
        key = "qualtran.bloqs.basic_gates." + (
            "s_gate.SGate" if index == 0 else "t_gate.TGate"
        )
        child = fixed_gate_factories()[key](
            "phase_atom", None, {"is_adjoint": int(inverse)}
        )
        assert isinstance(child, FunctionRecord)
        provider = _fixed_positive_control
    else:
        child = z_power_function("phase_atom", exponent)
        positive = controlled_z_power_program(exponent)

        def zpow_provider(atom: FunctionRecord) -> tuple[ProgramRecord, ControlAdder]:
            if atom != child:
                raise SerializationError("Missing exact signed Z-power control owner")

            def add(
                builder: ComponentProgramBuilder,
                control: BindingCollection,
                values: dict[str, BindingCollection],
            ) -> tuple[BindingCollection, tuple[BindingCollection, ...]]:
                outputs = builder.call_program(
                    positive, {"q": np.array([control, values["q"]], dtype=object)}
                )
                pair = np.asarray(outputs["q"])
                return pair[0], (pair[1],)

            return positive, add

        provider = zpow_provider

    factory = controlled_via_and_factories(control_system=provider)[
        "qualtran.bloqs.mcmt.controlled_via_and.ControlledViaAnd"
    ]
    record = factory(
        "signed_phase",
        None,
        {
            "subbloq": child,
            "ctrl_spec": ControlSpecification(
                tuple(
                    (quantum_bit_type(), np.array(bit))
                    for bit in (1,) * control_count + (0,)
                )
            ),
        },
    )
    return record if isinstance(record, ProgramRecord) else ProgramRecord((record,))


def typed_phase_context(
    encoder_pair: tuple[ProgramRecord, ProgramRecord],
    targets: tuple[str, ...],
    precision: int,
    *,
    control_count: int = 0,
) -> ComplexPhaseContext:
    from ._complex_phase_library import _arctan_program

    if type(precision) is not int or precision < 0:
        raise SerializationError("Typed complex phase requires concrete precision")
    ports = encoder_pair[0].functions[0].registers
    if ports is None or not set(targets) <= {r.name for r in ports}:
        raise SerializationError("Unknown typed phase encoder target ports")
    if any(r.shape_symbolic for r in ports if r.name in targets):
        raise SerializationError(
            "Source complex phase allocation requires scalar target words"
        )
    width = sum(int(r.total_bits()) for r in ports if r.name in targets)
    lookup = _arctan_program(width, precision, control_count=control_count)
    phases = tuple(
        typed_signed_phase(i, sign, False, control_count)
        for i in range(precision)
        for sign in (0, 1)
    )
    inverses = tuple(
        typed_signed_phase(i, sign, True, control_count)
        for i in range(precision)
        for sign in (0, 1)
    )
    return ComplexPhaseContext(
        encoder_pair, (lookup, lookup), phases, targets, inverses
    )


def typed_complex_phase_library_factories(
    *,
    encoder_owner: UnitaryPairOwner,
    target_names: Callable[[FunctionRecord], tuple[str, ...]],
    on_pair: Callable[[FunctionRecord, tuple[ProgramRecord, ProgramRecord]], None],
    on_context: Callable[[ComplexPhaseContext], None],
) -> dict[str, ComponentFactory]:
    def context(encoder: FunctionRecord, precision: int) -> ComplexPhaseContext:
        result = typed_phase_context(
            encoder_owner(encoder), target_names(encoder), precision
        )
        on_context(result)
        return result

    return complex_phase_factories(context, on_pair=on_pair)
