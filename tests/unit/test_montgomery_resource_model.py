"""Default Montgomery estimates use native dependencies and the frozen source."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import sys
from dataclasses import fields
from unittest.mock import patch

import pytest
import sympy

from flagquantum.compiler.registers.modular.montgomery_resource_model import (
    source_controlled_modular_multiplication_qec_cost,
    source_montgomery_multiplication_qec_cost,
    source_single_window_multiplication_qec_cost,
)
from tests.unit.test_modular_multiplication_file import source as source

pytestmark = [
    pytest.mark.unit,
    pytest.mark.ftqc_reference,
    pytest.mark.usefixtures("source"),
]


@pytest.mark.parametrize(
    "profile", ("small", "medium", "wide_window", "symbolic", "integer_object")
)
@pytest.mark.parametrize("adjoint", (False, True))
def test_native_default_categories_match_all_original_fields(
    profile: str, adjoint: bool
) -> None:
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import (
        DirtyOutOfPlaceMontgomeryModMul,
        SingleWindowModMul,
    )
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", integer=True, positive=True)
    width, window, modulus = {
        "small": (3, 1, 3),
        "medium": (6, 2, 7),
        "wide_window": (5, 5, 7),
        "symbolic": (4 * n, 4, p),
        "integer_object": (sympy.Integer(6), 2, 7),
    }[profile]
    source = DirtyOutOfPlaceMontgomeryModMul(width, window, modulus, adjoint)
    expected = get_cost_value(source, QECGatesCost())
    expected_window = get_cost_value(
        SingleWindowModMul(window, width, modulus), QECGatesCost()
    )
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = source_montgomery_multiplication_qec_cost(
            width, window, modulus, adjoint=adjoint
        )
        actual_window = source_single_window_multiplication_qec_cost(
            width, window, modulus
        )
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name
        assert (
            sympy.simplify(
                getattr(actual_window, field.name)
                - getattr(expected_window, field.name)
            )
            == 0
        ), field.name


@pytest.mark.parametrize("symbolic_window", (False, True))
def test_original_omitted_qroam_logs_are_not_replaced_by_an_estimate(
    symbolic_window: bool,
) -> None:
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import (
        DirtyOutOfPlaceMontgomeryModMul,
    )
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, w, p = sympy.symbols("n w p", positive=True, integer=True)
    width, window = (n, w) if symbolic_window else (6, 2)
    with pytest.raises(TypeError, match="NoneType.*not iterable"):
        get_cost_value(
            DirtyOutOfPlaceMontgomeryModMul(width, window, p), QECGatesCost()
        )
    with pytest.raises(TypeError, match="NoneType.*not iterable"):
        source_montgomery_multiplication_qec_cost(width, window, p)


@pytest.mark.parametrize("profile", ("small", "original", "symbolic", "integer_object"))
def test_controlled_modular_product_uses_native_generalized_scale_models(
    profile: str,
) -> None:
    from qualtran import QMontgomeryUInt
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import CModMulK
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, k, p = sympy.symbols("n k p", positive=True, integer=True)
    width, constant, modulus = {
        "small": (3, 1, 3),
        "original": (8, 123, 221),
        "symbolic": (n, k, p),
        "integer_object": (sympy.Integer(3), 1, 3),
    }[profile]
    expected = get_cost_value(
        CModMulK(QMontgomeryUInt(width), constant, modulus), QECGatesCost()
    )
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = source_controlled_modular_multiplication_qec_cost(
            width, constant, modulus
        )
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name


@pytest.mark.parametrize("constant,modulus", ((0, 3), (2, 4)))
def test_controlled_modular_product_retains_constructor_refusals(
    constant: int, modulus: int
) -> None:
    from qualtran import QMontgomeryUInt
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import CModMulK

    with pytest.raises(AssertionError):
        CModMulK(QMontgomeryUInt(3), constant, modulus)
    with pytest.raises(AssertionError):
        source_controlled_modular_multiplication_qec_cost(3, constant, modulus)
