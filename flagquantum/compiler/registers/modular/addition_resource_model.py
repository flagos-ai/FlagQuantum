# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Resource recipes follow locked Qualtran v0.7.0 mod_addition.py.

"""Default modular addition category models built from shared arithmetic."""

from __future__ import annotations

from ....core.value_math import SymbolicInt
from ...resource_analysis.qec_gate_cost import QECGateCost, query_qec_gate_cost
from ...resource_analysis.resource_generalization import ConjunctionCall
from ..arithmetic.constant_add_resource_model import (
    source_constant_add_resource_formula,
    source_controlled_constant_add_resource_formula,
)
from ..arithmetic.controlled_add_resource_model import (
    source_controlled_add_resource_formula,
)
from ..comparison.linear_resource_model import (
    source_controlled_linear_comparison_qec_cost,
    source_linear_comparison_qec_cost,
)
from ..resources.symbolic_resource_model import source_add_resource_formula


def source_modular_addition_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt, *, control_value: int | None = None
) -> QECGateCost:
    """Keep the five original width/correction/comparison calls per owner."""
    if control_value is None:
        addition = source_add_resource_formula(width + 1, width + 1)
        comparison = source_linear_comparison_qec_cost(width)
    else:
        if type(control_value) is not int or control_value not in (0, 1):
            raise ValueError("Modular addition activation must be zero or one")
        addition = source_controlled_add_resource_formula(
            width, width + 1, control_value=control_value
        )
        comparison = source_controlled_linear_comparison_qec_cost(
            width, control_value=control_value
        )
    return (
        QECGateCost(clifford=1)
        .plus(addition, 1)
        .plus(source_constant_add_resource_formula(width + 1, -modulus), 1)
        .plus(source_controlled_constant_add_resource_formula(width, modulus), 1)
        + comparison
    )


def source_constant_modular_addition_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt, *, controlled: bool = False
) -> QECGateCost:
    """Retain the source five-Add estimate or its one-CModAdd declaration."""
    if type(controlled) is not bool:
        raise ValueError("Constant modular addition control mode must be boolean")
    if controlled:
        return source_modular_addition_qec_cost(width, modulus, control_value=1)
    return QECGateCost().plus(source_add_resource_formula(width, width), 5)


def source_scaled_modular_addition_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt
) -> QECGateCost:
    """Price each symbolic-constant child through its source CModAdd default."""
    pair = query_qec_gate_cost(ConjunctionCall((1, 1))) + query_qec_gate_cost(
        ConjunctionCall((1, 1), adjoint=True)
    )
    return (
        source_constant_modular_addition_qec_cost(width, modulus, controlled=True)
        + pair
    ) * width
