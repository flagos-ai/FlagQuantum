# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Resource declarations follow locked Qualtran v0.7.0 mod_subtraction.py.

"""Compose modular negation/subtraction default models independently of gates."""

from __future__ import annotations

from ....core.value_math import SymbolicInt
from ...resource_analysis.arithmetic_call import ArithmeticCall
from ...resource_analysis.qec_gate_cost import QECGateCost, query_qec_gate_cost
from ...resource_analysis.resource_generalization import (
    ConjunctionCall,
    ControlPattern,
    FanoutCall,
)
from ..arithmetic.arithmetic_declarations import arithmetic_call_graph
from ..arithmetic.constant_add_resource_model import (
    source_constant_add_resource_formula,
    source_controlled_constant_add_resource_formula,
)
from ..control.multi_control import source_multi_control_x_resource_formula
from .addition_resource_model import source_modular_addition_qec_cost


def source_modular_negation_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt, *, control_value: int | None = None
) -> QECGateCost:
    """Retain zero-word predicates, shared fanout and the controlled correction."""
    if control_value is not None and (
        type(control_value) is not int or control_value not in (0, 1)
    ):
        raise ValueError("Modular negation activation must be zero or one")
    zeros: ControlPattern = (0,) * width if isinstance(width, int) else width
    result = QECGateCost(clifford=2).plus(
        source_multi_control_x_resource_formula(zeros), 2
    )
    result += query_qec_gate_cost(FanoutCall(width))
    result = result.plus(
        source_controlled_constant_add_resource_formula(width, modulus + 1), 1
    )
    if control_value is not None:
        result += query_qec_gate_cost(ConjunctionCall((control_value, 1)))
        result += query_qec_gate_cost(ConjunctionCall((control_value, 1), adjoint=True))
    return result


def source_modular_subtraction_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt, *, control_value: int | None = None
) -> QECGateCost:
    """Keep uncontrolled complement/load/unload calls around the modular adder."""
    root = ArithmeticCall("bitwise_not", (width,), ("montgomery",))
    result = query_qec_gate_cost(root, declared_calls=arithmetic_call_graph(root)) * 2
    for inverse in (False, True):
        result = result.plus(
            source_constant_add_resource_formula(
                width, modulus + 1, encoding="montgomery", adjoint=inverse
            ),
            1,
        )
    return result + source_modular_addition_qec_cost(
        width, modulus, control_value=control_value
    )
