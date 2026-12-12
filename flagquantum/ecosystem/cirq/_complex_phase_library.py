# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Literal phase gates follow locked Qualtran v0.7.0 ComplexPhaseOracle.

"""Translate literal signed phase gates and reuse the bounded native ArcTan owner."""

from collections.abc import Callable

from flagquantum.ecosystem.legacy.complex_phase_factories import (
    ComplexPhaseContext,
    complex_phase_factories,
)
from flagquantum.ecosystem.legacy.unitary_block_factories import UnitaryPairOwner

from ...compiler.formats.component_library.resolution import ComponentFactory
from ...compiler.registers.component_control import positive_control_signature
from ...compiler.registers.lookup.arctan_lookup_component import arctan_lookup_program
from ...compiler.registers.lookup.arctangent_declaration import ArctangentDeclaration
from ...core.ir.program import FunctionRecord, ProgramRecord
from ...errors import SerializationError
from ._component_library import _gate_program
from ._gate_metadata import cirq_gate_signature
from .conversion import _cirq


def _arctan_program(
    width: int,
    precision: int,
    *,
    controlled: bool = False,
    control_count: int | None = None,
) -> ProgramRecord:
    count = int(controlled) if control_count is None else control_count
    if precision <= 62:
        return arctan_lookup_program(width, precision, control_count=count)
    # Original parents still expose these calls, even when the original scalar
    # codec overflows. Retain the opaque self-inverse leaf and refuse binding.
    signature = ArctangentDeclaration(width, precision).signature
    signature = positive_control_signature(signature, count)
    return ProgramRecord(
        (FunctionRecord("source_arctan", (), registers=tuple(signature)),)
    )


def complex_phase_library_factories(
    *,
    encoder_owner: UnitaryPairOwner,
    target_names: Callable[[FunctionRecord], tuple[str, ...]],
    on_pair: (
        Callable[[FunctionRecord, tuple[ProgramRecord, ProgramRecord]], None] | None
    ) = None,
    on_context: Callable[[ComplexPhaseContext], None] | None = None,
) -> dict[str, ComponentFactory]:
    """Select native lookup explicitly; preserve source SDK phase constructors."""

    def context(encoder: FunctionRecord, precision: int) -> ComplexPhaseContext:
        names = target_names(encoder)
        if encoder.registers is None or not set(names) <= {
            r.name for r in encoder.registers
        }:
            raise SerializationError("Unknown complex phase encoder target ports")
        if any(r.shape_symbolic for r in encoder.registers if r.name in names):
            raise SerializationError(
                "Source complex phase allocation requires scalar target words"
            )
        width = sum(int(r.total_bits()) for r in encoder.registers if r.name in names)
        lookup = _arctan_program(width, precision)
        cirq = _cirq()
        phases = []
        inverses = []
        for index in range(precision):
            for sign, value in ((0, 1), (1, -1)):
                gate = (cirq.Z ** (value / 2 ** (1 + index))).controlled(
                    control_values=[sign]
                )
                record = _gate_program(
                    gate, cirq_gate_signature(gate), f"signed_phase_{index}_{sign}"
                )
                phases.append(
                    record
                    if isinstance(record, ProgramRecord)
                    else ProgramRecord((record,))
                )
                if on_pair is not None:
                    inverse_gate = cirq.inverse(gate)
                    inverse = _gate_program(
                        inverse_gate,
                        cirq_gate_signature(inverse_gate),
                        f"signed_phase_inverse_{index}_{sign}",
                    )
                    inverses.append(
                        inverse
                        if isinstance(inverse, ProgramRecord)
                        else ProgramRecord((inverse,))
                    )
        result = ComplexPhaseContext(
            encoder_owner(encoder),
            (lookup, lookup),
            tuple(phases),
            names,
            tuple(inverses) if on_pair is not None else None,
        )
        if on_context is not None:
            on_context(result)
        return result

    return complex_phase_factories(context, on_pair=on_pair)


def positive_complex_phase_pair(
    encoder_pair: tuple[ProgramRecord, ProgramRecord],
    target_names: tuple[str, ...],
    precision: int,
    *,
    on_context: Callable[[ComplexPhaseContext], None] | None = None,
    control_count: int = 1,
) -> tuple[ProgramRecord, ProgramRecord]:
    """Compose source-positive child calls from an explicit controlled encoder.

    The native controlled ArcTan is an explicit bounded lookup replacement for
    the source's opaque arithmetic leaf. Signed phase controls retain the source
    merged S/T controls and the three-call controlled-CZPow decomposition.
    """
    from ...compiler.registers.component_adjoint import adjoint_component_calls
    from ...compiler.registers.phase.complex_phase_component import (
        complex_phase_oracle_program,
    )
    from ._complex_phase_stages import typed_phase_context

    if type(control_count) is not int or control_count < 1:
        raise SerializationError("Positive phase requires positive control count")
    context = typed_phase_context(
        encoder_pair, target_names, precision, control_count=control_count
    )
    if on_context is not None:
        on_context(context)
    forward = complex_phase_oracle_program(
        *context.encoder_pair,
        *context.arctan_pair,
        context.phases,
        target_names=context.target_names,
        control_count=control_count,
    )
    assert context.inverse_phases is not None
    inverse = adjoint_component_calls(
        forward,
        (
            encoder_pair,
            (encoder_pair[1], encoder_pair[0]),
            (context.arctan_pair[0], context.arctan_pair[1]),
            *tuple(zip(context.phases, context.inverse_phases, strict=True)),
        ),
    )
    return forward, inverse
