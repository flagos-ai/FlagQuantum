# Copyright 2023 Google LLC
# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from Qualtran v0.7.0 Add, CAdd, AddIntoPhaseGrad, SumOfSquares, and Product.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/arithmetic/addition.py
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/arithmetic/controlled_addition.py
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/rotations/phase_gradient.py

# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/bloqs/arithmetic/multiplication.py

"""Declared arithmetic costs before selecting an IR implementation."""

from dataclasses import fields
from typing import cast

from ...resource_analysis.arithmetic_call import ArithmeticCall
from ...resource_analysis.qec_gate_cost import QECGateCost, query_qec_gate_cost
from ...resource_analysis.resource_model import ComponentCost, CostCall, GateCost
from ...resource_analysis.symbolic_math import SymbolicInt
from ..control.control_predicate_resource_model import control_predicate_cost
from .arithmetic_declarations import arithmetic_callees


def source_add_cost(
    left_width: int, right_width: int, *, legacy_shims: bool = False
) -> ComponentCost:
    """Preserve the source Add formula, including its one-bit Clifford anomaly."""
    if (
        type(left_width) is not int
        or type(right_width) is not int
        or not 1 <= left_width <= right_width
    ):
        raise ValueError("Add widths must satisfy 1 <= left <= right")
    root = ArithmeticCall("add", (left_width, right_width))
    gates = query_qec_gate_cost(
        root,
        declared_calls={root: arithmetic_callees(root)},
        legacy_shims=legacy_shims,
    )
    return ComponentCost(
        "Add",
        left_width + right_width + right_width - 1,
        GateCost(
            **{
                field.name: cast(int, getattr(gates, field.name))
                for field in fields(gates)
            }
        ),
        family="arithmetic",
    )


def source_controlled_add_cost(
    left_width: int,
    right_width: int,
    *,
    control_value: int = 1,
    legacy_shims: bool = False,
) -> ComponentCost:
    """Compose the original CAdd declaration and loaded-word lifetimes.

    Logical widths cover unsigned or Montgomery words. The shared Add and
    predicate models retain their source profile rules, including the one-bit
    Add Clifford anomaly. This query does not count emitted primitives.
    """
    if type(control_value) is not int or control_value not in (0, 1):
        raise ValueError("Controlled addition model requires control value zero or one")
    if type(legacy_shims) is not bool:
        raise ValueError("Controlled addition cost profile must be a boolean")
    addition = source_add_cost(left_width, right_width, legacy_shims=legacy_shims)
    compute = control_predicate_cost((control_value, 1), legacy_shims=legacy_shims)
    cleanup = control_predicate_cost(
        (control_value, 1), uncompute=True, legacy_shims=legacy_shims
    )
    # At the last predicate call, all prior loaded bits remain live.
    predicate_bystanders = 2 * left_width + right_width - 2
    return ComponentCost(
        "CAdd",
        1 + left_width + right_width,
        calls=(
            CostCall(compute, left_width, predicate_bystanders),
            CostCall(addition, bystander_qubits=left_width + 1),
            CostCall(cleanup, left_width, predicate_bystanders),
        ),
        family="arithmetic",
    )


def source_phase_add_cost(
    input_width: int, gradient_width: int, *, controlled: bool = False
) -> ComponentCost:
    """Use the source abstract Toffoli model for either sign and any shift."""
    if (
        type(input_width) is not int
        or input_width < 1
        or type(gradient_width) is not int
        or gradient_width < 1
        or type(controlled) is not bool
    ):
        raise ValueError(
            "Phase addition requires positive widths and a boolean control mode"
        )
    return ComponentCost(
        "AddIntoPhaseGrad",
        max(3, input_width + gradient_width + controlled),
        GateCost(toffoli=(gradient_width - 2) * (1 + controlled)),
        family="arithmetic",
    )


def source_sum_of_squares_cost(width: int, count: int) -> ComponentCost:
    """Count the source unsigned input words and right-only result."""
    if any(type(n) is not int or n < 1 for n in (width, count)):
        raise ValueError("Sum of squares requires a positive width and count")
    result_width = 2 * width + (count - 1).bit_length()
    gates = source_sum_of_squares_gate_cost(width, count)
    assert isinstance(gates.toffoli, int)
    return ComponentCost(
        "SumOfSquares",
        count * width + result_width,
        GateCost(toffoli=gates.toffoli),
        family="arithmetic",
    )


def source_product_cost(left: int, right: int) -> ComponentCost:
    """Count the source unsigned product with a twice-maximum-width result."""
    if any(type(n) is not int or n < 1 for n in (left, right)):
        raise ValueError("Product requires positive input widths")
    longest = max(left, right)
    gates = source_product_gate_cost(left, right)
    assert isinstance(gates.toffoli, int)
    return ComponentCost(
        "Product",
        left + right + 2 * longest,
        GateCost(toffoli=gates.toffoli),
        family="arithmetic",
    )


def source_sum_of_squares_gate_cost(width: SymbolicInt, count: int) -> QECGateCost:
    """Retain the original formula independently of physical width admission."""
    return QECGateCost(toffoli=count * width**2 - width - int(count % 3 == 0))


def source_product_gate_cost(left: SymbolicInt, right: SymbolicInt) -> QECGateCost:
    """Keep the source Python maximum, including unresolved comparison failures."""
    return QECGateCost(toffoli=2 * left * right - max(left, right))
