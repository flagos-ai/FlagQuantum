# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Known source pairs follow locked Qualtran v0.7.0 ECC phase dependencies.

"""Bind exact state, window and dirty-lifetime providers for phase constructors."""

from collections.abc import Mapping

import numpy as np

from flagquantum.algorithms.cryptography.elliptic_curve_phase_estimation import (
    phase_addition_points,
)
from flagquantum.algorithms.cryptography.elliptic_curve_point import ECPoint
from flagquantum.core.types.register_types import (
    quantum_bit_type,
    unsigned_register_type,
)
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature
from flagquantum.ecosystem.legacy.basis_vector_factories import (
    basis_vector_factories,
    x_basis_vector_factories,
)
from flagquantum.ecosystem.legacy.word_factories import _rename_program

from ..compiler.formats.component_library.arguments import ControlSpecification
from ..compiler.formats.component_library.resolution import (
    ComponentFactory,
    ResolvedArgument,
)
from ..compiler.registers.component_graph import _reachable_component_program
from ..compiler.registers.layout.component_workspace import (
    allocate_word_function,
    free_word_function,
)
from ..core.ir.program import FunctionRecord, ProgramRecord
from ..core.value_math import SymbolicInt
from ._elliptic_curve_adjoint_library import _window_constructor_inverse
from ._elliptic_curve_phase_context import PhaseContext


def source_phase_points(width: int, window: int, point: ECPoint) -> tuple[ECPoint, ...]:
    """Keep the available empty scalar parent separate from physical admission."""
    if window == 1:
        if width == 0:
            return ()
        window = 1
    return phase_addition_points(width, window, point)


def as_program(value: FunctionRecord | ProgramRecord) -> ProgramRecord:
    return value if isinstance(value, ProgramRecord) else ProgramRecord((value,))


def basis_context(
    program: ProgramRecord, *, plus: bool, fields: Mapping[str, ResolvedArgument]
) -> PhaseContext:
    owners = x_basis_vector_factories() if plus else basis_vector_factories()
    prefix = "qualtran.bloqs.basic_gates." + ("x_basis.Plus" if plus else "z_basis.Int")

    def direction(name: str, effect: bool) -> PhaseContext:
        child = as_program(
            owners[prefix + ("Effect" if effect else "State")](name, None, fields)
        )
        return PhaseContext(
            child,
            inverse_owner=lambda target: direction(target, not effect),
            control_owner=lambda target: PhaseContext(
                ProgramRecord(
                    (
                        FunctionRecord(
                            target,
                            (),
                            registers=tuple(_controlled_signature(child)),
                        ),
                    )
                )
            ),
        )

    context = direction(program.functions[0].name, False)
    return PhaseContext(
        program,
        inverse_owner=context.inverse_owner,
        control_owner=context.control_owner,
    )


def _controlled_signature(program: ProgramRecord) -> Signature:
    from ..compiler.registers.component_control import quantum_control_signature

    return quantum_control_signature(
        Signature(program.functions[0].registers or ()), ((quantum_bit_type(), ()),)
    )


def dirty_lifetime_context(
    program: ProgramRecord, width: SymbolicInt, *, allocate: bool = False
) -> PhaseContext:
    def inverse(name: str) -> PhaseContext:
        owner = free_word_function if allocate else allocate_word_function
        child = ProgramRecord((owner(name, unsigned_register_type(width), True),))
        return dirty_lifetime_context(child, width, allocate=not allocate)

    return PhaseContext(program, inverse_owner=inverse, bookkeeping=True)


def window_context(
    program: ProgramRecord,
    fields: Mapping[str, ResolvedArgument],
    curves: Mapping[str, ComponentFactory],
    *,
    reference_name: str,
) -> PhaseContext:
    key = "qualtran.bloqs.cryptography.ecc.ec_add_r.ECWindowAddR"
    reference = as_program(curves[key](reference_name, None, fields)).functions[0]

    def derived(child: ProgramRecord) -> PhaseContext:
        origin = child.functions[0]
        child = _reachable_component_program(child, origin.name)

        def inverse(name: str) -> PhaseContext:
            result = as_program(
                curves["qualtran._infra.adjoint.Adjoint"](
                    name, None, {"subbloq": origin}
                )
            )
            return derived(result)

        def control(name: str) -> PhaseContext:
            result = as_program(
                curves["qualtran._infra.controlled.Controlled"](
                    name,
                    None,
                    {
                        "subbloq": origin,
                        "ctrl_spec": ControlSpecification(
                            ((quantum_bit_type(), np.array(1)),)
                        ),
                    },
                )
            )
            return derived(result)

        return PhaseContext(child, inverse_owner=inverse, control_owner=control)

    def controlled(reference: FunctionRecord, name: str) -> PhaseContext:
        child = as_program(
            curves["qualtran._infra.controlled.Controlled"](
                name,
                None,
                {
                    "subbloq": reference,
                    "ctrl_spec": ControlSpecification(
                        ((quantum_bit_type(), np.array(1)),)
                    ),
                },
            )
        )
        return derived(child)

    def inverse(name: str) -> PhaseContext:
        def owned(
            child_name: str,
            registers: tuple[Register, ...] | None,
            arguments: Mapping[str, ResolvedArgument],
        ) -> ProgramRecord:
            return _rename_program(program, child_name)

        child = as_program(_window_constructor_inverse(owned, name, None, fields))
        child = _reachable_component_program(child, child.functions[0].name)
        backward = as_program(
            curves["qualtran._infra.adjoint.Adjoint"](
                name + "_reference", None, {"subbloq": reference}
            )
        ).functions[0]
        return PhaseContext(
            child,
            inverse_owner=lambda target: forward.renamed(target),
            control_owner=lambda target: controlled(backward, target),
        )

    forward = PhaseContext(
        program,
        inverse_owner=inverse,
        control_owner=lambda name: controlled(reference, name),
    )
    return forward
