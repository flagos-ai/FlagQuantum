# Copyright 2023 Google LLC
# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Default declarations follow Qualtran v0.7.0 comparison.py.

"""Independent default categories for linear and controlled comparisons."""

from ....core.value_math import SymbolicInt
from ...resource_analysis.qec_gate_cost import QECGateCost, query_qec_gate_cost
from ...resource_analysis.resource_generalization import ConjunctionCall
from ..arithmetic.out_of_place_add_resource_model import (
    source_out_of_place_add_resource_formula,
)
from ..control.multi_control import source_multi_control_x_resource_formula


def source_linear_comparison_qec_cost(
    width: SymbolicInt, *, signed: bool = False
) -> QECGateCost:
    """Keep the one-bit predicate and the two original linear declarations."""
    if type(signed) is not bool:
        raise ValueError("Linear comparison signed mode must be boolean")
    if width == 1:
        return QECGateCost().plus(source_multi_control_x_resource_formula((1, 0)), 1)
    count = width - 1 if signed else width
    clifford = 8 * width - 5 if signed else 8 * width + 3
    pair = query_qec_gate_cost(ConjunctionCall((1, 1))) + query_qec_gate_cost(
        ConjunctionCall((1, 1), adjoint=True)
    )
    return QECGateCost(clifford=clifford) + pair * count


def source_controlled_linear_comparison_qec_cost(
    width: SymbolicInt, *, control_value: int = 1, signed: bool = False
) -> QECGateCost:
    """Price complements, both widened adders and the original binary predicate.

    Four signed extension calls each copy one bit. This query returns category
    estimates only; symbolic signed physical widths can still be unbound.
    """
    if type(control_value) is not int or control_value not in (0, 1):
        raise ValueError("Comparison activation must be zero or one")
    if type(signed) is not bool:
        raise ValueError("Controlled comparison signed mode must be boolean")
    result = QECGateCost(clifford=4 * width + 6 + 4 * signed)
    for direction in (True, False):
        result = result.plus(
            source_out_of_place_add_resource_formula(width + 1, adjoint=direction), 1
        )
    return result.plus(source_multi_control_x_resource_formula((control_value, 1)), 1)
