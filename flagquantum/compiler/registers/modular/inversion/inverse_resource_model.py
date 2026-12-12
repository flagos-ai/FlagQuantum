# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Resource recipes follow locked Qualtran v0.7.0 mod_division.py.

"""Compose all six Kaliski iteration models and the default wrapper model."""

from __future__ import annotations

from .....core.value_math import SymbolicInt
from .....core.value_parameters import is_symbolic_value
from ....resource_analysis.arithmetic_call import ArithmeticCall, ArithmeticOperation
from ....resource_analysis.qec_gate_cost import QECGateCost, query_qec_gate_cost
from ....resource_analysis.resource_generalization import (
    ConjunctionCall,
    ControlPattern,
)
from ...arithmetic.arithmetic_declarations import arithmetic_call_graph
from ...arithmetic.constant_add_resource_model import (
    source_constant_add_resource_formula,
)
from ...arithmetic.controlled_add_resource_model import (
    source_controlled_add_resource_formula,
)
from ...comparison.half_ordering import source_half_comparison_gate_cost
from ..doubling_resource_model import source_modular_doubling_qec_cost


def _conjunction_pair(controls: ControlPattern) -> QECGateCost:
    return query_qec_gate_cost(ConjunctionCall(controls)) + query_qec_gate_cost(
        ConjunctionCall(controls, adjoint=True)
    )


def _word_cost(
    operation: ArithmeticOperation,
    width: SymbolicInt,
    constant: SymbolicInt | None = None,
) -> QECGateCost:
    root = ArithmeticCall(operation, (width,), ("montgomery",), constant=constant)
    return query_qec_gate_cost(root, declared_calls=arithmetic_call_graph(root))


def source_kaliski_iteration_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt, *, stage: int | None = None
) -> QECGateCost:
    """Price every original stage through native arithmetic/control owners.

    Stage None composes the six declared stages in source order. Unknown width
    retains HasLength's unknown polarity; concrete zero controls retain their
    explicit X costs. Category estimates do not imply a physical width or a
    successful numerical inverse outside the source arithmetic domain.
    """
    if stage is None:
        result = QECGateCost()
        for index in range(1, 7):
            result += source_kaliski_iteration_qec_cost(width, modulus, stage=index)
        return result
    if type(stage) is not int or not 1 <= stage <= 6:
        raise ValueError("Kaliski resource stage must be an integer from 1 to 6")
    if stage == 1:
        controls: ControlPattern
        if is_symbolic_value(width):
            controls = width + 1
        else:
            assert isinstance(width, int)
            if width < 2:
                raise ValueError("MultiAnd must have at least 3 control values `cvs`.")
            controls = (0,) * width + (1,)
        return _conjunction_pair(controls) + QECGateCost(clifford=3)
    if stage == 2:
        return (
            _conjunction_pair((1, 0))
            + _conjunction_pair((1, 0, 0))
            + QECGateCost(clifford=4)
        )
    if stage == 3:
        return (
            source_half_comparison_gate_cost(width)
            + source_half_comparison_gate_cost(width, adjoint=True)
            + _conjunction_pair((1, 1, 0))
            + QECGateCost(clifford=2)
        )
    if stage == 4:
        return QECGateCost(cswap=2 * width)
    if stage == 5:
        addition = source_controlled_add_resource_formula(width, width)
        return (
            _conjunction_pair((1, 0)).plus(addition, 2)
            + _word_cost("bitwise_not", width) * 2
        )
    return QECGateCost(
        clifford=5, cswap=3 * width - 1
    ) + source_modular_doubling_qec_cost(width, modulus)


def source_modular_inverse_qec_cost(
    width: SymbolicInt, modulus: SymbolicInt, *, adjoint: bool = False
) -> QECGateCost:
    """Keep the wrapper's unchanged forward/uncompute default call declaration.

    The root and implementation expose the same eight direct children. All
    costs are native; no reference price table or SDK callback is consulted.
    """
    if type(adjoint) is not bool:
        raise ValueError("Modular inverse resource direction must be boolean")
    result = source_kaliski_iteration_qec_cost(width, modulus) * (2 * width)
    result += _word_cost("bitwise_not", width)
    result = result.plus(
        source_constant_add_resource_formula(width, modulus + 1, encoding="montgomery"),
        1,
    )
    return (
        result
        + QECGateCost(clifford=1)
        + _word_cost("xor_constant", width, modulus) * 2
        + _word_cost("xor_constant", width, 1) * 2
        + _word_cost("controlled_xor_constant", width, modulus)
        + _word_cost("controlled_xor_constant", width, modulus - 1) * 2
    )
