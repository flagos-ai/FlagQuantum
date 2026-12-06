# Copyright 2024 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Resource declarations from locked Qualtran v0.7.0 mod_multiplication.py.

"""Compose default Montgomery category estimates without emitting circuits."""

from dataclasses import fields
from math import gcd

from ....core.value_math import SymbolicInt
from ....core.value_parameters import is_symbolic_value
from ...resource_analysis.qec_gate_cost import QECGateCost
from ...resource_analysis.resource_model import estimate_component_resources
from ..arithmetic.constant_add_resource_model import (
    source_controlled_constant_add_resource_formula,
)
from ..arithmetic.controlled_add_resource_model import (
    source_controlled_add_resource_formula,
)
from ..bits.xor_resource_model import source_xor_resource_formula
from ..comparison.comparison_resource_model import source_less_than_constant_qec_cost
from ..lookup.qroam_resource_model import (
    source_qroam_clean_cost,
    source_qroam_measurement_erase_cost,
)
from ..lookup.symbolic_qroam_resource_model import (
    source_blocked_lookup_resource_formula,
    source_shape_erasure_resource_formula,
)
from ..resources.symbolic_resource_model import (
    SymbolicResourceFormula,
    source_add_resource_formula,
)
from .addition_resource_model import source_scaled_modular_addition_qec_cost
from .montgomery_signature import validate_dirty_montgomery_constructor
from .single_window_mod_mul import single_window_qroam_table


def _categories(formula: SymbolicResourceFormula) -> QECGateCost:
    return QECGateCost(
        **{field.name: getattr(formula, field.name) for field in fields(QECGateCost)}
    )


def _lookup_costs(
    width: SymbolicInt, window: SymbolicInt, modulus: SymbolicInt
) -> tuple[QECGateCost, QECGateCost]:
    target = width + window
    if is_symbolic_value(width, window, modulus):
        # This is the source's explicit n >> w choice, not an optimization of
        # the concrete table. Symbolic window selection keeps its own default.
        logs = (
            (0,) if is_symbolic_value(width) and not is_symbolic_value(window) else None
        )
        if logs is None:
            # The frozen QROAM constructor attempts to iterate this omitted
            # log tuple. Keep that source failure instead of supplying a new
            # successful default for symbolic modulus/window contexts.
            raise TypeError("'NoneType' object is not iterable")
        shape = (2**window,)
        forward_formula = source_blocked_lookup_resource_formula(
            shape, (target,), logs, selection_widths=(window,)
        )
        erase_formula = source_shape_erasure_resource_formula(
            shape, (target,), logs
        ).wrapper
        return _categories(forward_formula), _categories(erase_formula)
    assert (
        isinstance(width, int) and isinstance(window, int) and isinstance(modulus, int)
    )
    table = single_window_qroam_table(width, window, modulus)
    forward = source_qroam_clean_cost(table, 0, (window,), (target,))
    erase = source_qroam_measurement_erase_cost(table, 0, (target,)).wrapper
    return (
        QECGateCost().plus(estimate_component_resources(forward).gates, 1),
        QECGateCost().plus(erase.gates, 1),
    )


def source_single_window_multiplication_qec_cost(
    width: SymbolicInt, window: SymbolicInt, modulus: SymbolicInt
) -> QECGateCost:
    """Price the five original window children with independent native models.

    This is an analytical default QEC profile, not a measured primitive count
    or a physical peak-width claim. The erase child retains its model-only
    wrapper cost, independently of native measurement-assisted execution.
    """
    if not is_symbolic_value(width, window):
        assert width % window == 0
    forward, erase = _lookup_costs(width, window, modulus)
    addition = _categories(source_add_resource_formula(width + window, width + window))
    controlled = _categories(source_controlled_add_resource_formula(width, width + 1))
    xor = _categories(source_xor_resource_formula(window, encoding="montgomery"))
    return controlled * window + xor + addition + forward + erase


def source_montgomery_multiplication_qec_cost(
    width: SymbolicInt,
    window: SymbolicInt,
    modulus: SymbolicInt,
    *,
    adjoint: bool = False,
) -> QECGateCost:
    """Retain the source wrapper's identical forward/uncompute declarations.

    The original build_call_graph delegates to its forward implementation even
    for uncompute. This model preserves that choice rather than estimating an
    independently optimized inverse. Concrete constructor assertions remain.
    """
    if type(adjoint) is not bool:
        raise ValueError("Montgomery resource direction must be boolean")
    validate_dirty_montgomery_constructor(width, window, modulus)
    windows = (width + window - 1) // window
    constant = _categories(
        source_controlled_constant_add_resource_formula(width, modulus)
    )
    comparison = source_less_than_constant_qec_cost(width, modulus)
    return (
        constant
        + comparison
        + QECGateCost(clifford=1)
        + source_single_window_multiplication_qec_cost(width, window, modulus) * windows
    )


def source_controlled_modular_multiplication_qec_cost(
    width: SymbolicInt, constant: SymbolicInt, modulus: SymbolicInt
) -> QECGateCost:
    """Price the two generalized scale-add children and the width-wide swap.

    The source replaces both coefficients with its allocated symbolic constant
    in build_call_graph. Its concrete positive coprime admission remains a
    separate constructor condition, retained before category composition.
    """
    if not is_symbolic_value(constant, modulus):
        assert isinstance(constant, int) and isinstance(modulus, int)
        assert 0 < constant < modulus
        assert gcd(constant, modulus) == 1
    return source_scaled_modular_addition_qec_cost(width, modulus) * 2 + QECGateCost(
        cswap=width
    )
