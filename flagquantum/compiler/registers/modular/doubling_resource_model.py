# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Default categories follow Qualtran v0.7.0 ModDbl.build_call_graph.

"""Price the original doubling declarations independently of emitted gates."""

from ....core.value_math import SymbolicInt
from ....core.value_parameters import is_symbolic_value
from ...resource_analysis.qec_gate_cost import QECGateCost
from ..arithmetic.constant_add_resource_model import (
    source_constant_add_resource_formula,
    source_controlled_constant_add_resource_formula,
)


def source_modular_doubling_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt
) -> QECGateCost:
    """Retain signed subtraction, controlled correction and three Cliffords."""
    assert isinstance(modulus, int) or is_symbolic_value(modulus)
    if isinstance(modulus, int):
        assert modulus % 2 == 1
    subtract = source_constant_add_resource_formula(
        width + 2, -modulus, encoding="twos_complement"
    )
    correct = source_controlled_constant_add_resource_formula(width + 1, modulus)
    return QECGateCost(clifford=3).plus(subtract, 1).plus(correct, 1)
