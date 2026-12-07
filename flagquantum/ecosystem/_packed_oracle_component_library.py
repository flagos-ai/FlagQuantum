# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Coefficient adaptation follows locked Qualtran v0.7.0 prepare_hubbard.py.

"""Convert Hubbard coefficient payloads and delegate packed Program parsing."""

from math import isfinite

from flagquantum.ecosystem.legacy.block_encoding_factories import ControlledSelect
from flagquantum.ecosystem.legacy.hubbard_packed_context import (
    hubbard_packed_oracle_context,
)
from flagquantum.ecosystem.legacy.packed_oracle_factories import OracleContext

from ..compiler.formats.component_library.resolution import ComponentFactory
from ..compiler.formats.symbolic_parameters import symbolic_parameter_value
from ..core.parameters import Parameter, ParameterExpression
from ..core.value_math import SymbolicReal
from ..errors import SerializationError
from ..simulation.numerics.hubbard_coefficients import (
    hubbard_conditional_preparation_angle,
    hubbard_normalization,
    hubbard_preparation_angles,
)


def _prepare_angles(
    size: int, t: SymbolicReal, u: SymbolicReal
) -> tuple[float | Parameter | ParameterExpression, float] | None:
    if not isinstance(t, (int, float)) or not isinstance(u, (int, float)):
        import sympy

        modes = 2 * size**2
        normalization = hubbard_normalization(size, t, u)
        first = 2 * sympy.acos(sympy.sqrt(t * modes / normalization))
        return symbolic_parameter_value(first), hubbard_conditional_preparation_angle()
    values = hubbard_preparation_angles(size, t, u)
    if not all(isfinite(value) for value in values):
        raise SerializationError("Hubbard preparation requires finite source angles")
    return values


def _packed_oracle_library_context(
    *,
    prepare_context: OracleContext | None = None,
    select_context: OracleContext | None = None,
) -> tuple[dict[str, ComponentFactory], OracleContext, OracleContext, ControlledSelect]:
    """Inject coefficient conversion into the shared scoped Program owner."""
    return hubbard_packed_oracle_context(
        angles=_prepare_angles,
        prepare_context=prepare_context,
        select_context=select_context,
    )


def packed_oracle_library_factories(
    *,
    prepare_context: OracleContext | None = None,
    select_context: OracleContext | None = None,
) -> dict[str, ComponentFactory]:
    """Supply the original packed constructors through native oracle owners."""
    return _packed_oracle_library_context(
        prepare_context=prepare_context, select_context=select_context
    )[0]
