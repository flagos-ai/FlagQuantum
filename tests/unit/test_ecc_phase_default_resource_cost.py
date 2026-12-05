"""Phase defaults compose native owners without source-provided leaf prices."""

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

from flagquantum.algorithms.cryptography.elliptic_curve_point import (
    ECPoint as NativePoint,
)
from flagquantum.algorithms.cryptography.elliptic_curve_resource_cost import (
    elliptic_curve_double_phase_qec_cost,
    elliptic_curve_phase_qec_cost,
)
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_elliptic_curve_phase_components import (
    frozen_phase_files as frozen_phase_files,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize(
    "profile",
    (
        "small",
        "five",
        "symbolic_width",
        "integer_object",
        "full_symbolic",
        "original_scale",
        "nondividing_model",
    ),
)
def test_default_phase_all_categories_without_sdks(profile: str) -> None:
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, window, modulus, x, y, a = {
        "small": (3, 3, 3, 0, 1, 0),
        "five": (4, 2, 5, 0, 1, 0),
        "symbolic_width": (n, 2, 3, 0, 1, 0),
        "symbolic_modulus": (n, 2, p, 0, 1, 0),
        "integer_object": (sympy.Integer(3), 3, 3, 0, 1, 0),
        "full_symbolic": (4 * n, 4, 3, 0, 1, 0),
        "original_scale": (16, 4, 7, 2, 2, 3),
        "nondividing_model": (3, 2, 3, 0, 1, 0),
    }[profile]
    source = ECPhaseEstimateR(width, ECPoint(x, y, modulus, a), window, 1)
    expected = get_cost_value(source, QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = elliptic_curve_phase_qec_cost(
            width, NativePoint(x, y, modulus, a), window, 1
        )
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name


def test_symbolic_double_phase_uses_original_generic_point_model() -> None:
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n = sympy.Symbol("n", positive=True, integer=True)
    p = 3
    source = FindECCPrivateKey(n, ECPoint(0, 1, p), ECPoint(0, 2, p), 2, 1)
    expected = get_cost_value(source, QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = elliptic_curve_double_phase_qec_cost(
            n, NativePoint(0, 1, p), NativePoint(0, 2, p), 2, 1
        )
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name


def test_concrete_double_generic_point_failure_is_not_substituted_with_given_points() -> (
    None
):
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    with pytest.raises(TypeError, match="Cannot convert"):
        get_cost_value(
            FindECCPrivateKey(3, ECPoint(0, 1, 3), ECPoint(0, 2, 3), 3, 1),
            QECGatesCost(),
        )
    with pytest.raises(TypeError, match="Cannot convert"):
        elliptic_curve_double_phase_qec_cost(
            3, NativePoint(0, 1, 3), NativePoint(0, 2, 3), 3, 1
        )


def test_scalar_phase_default_is_not_silently_zero() -> None:
    from qualtran import DecomposeNotImplementedError
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    with pytest.raises(DecomposeNotImplementedError):
        get_cost_value(ECPhaseEstimateR(3, ECPoint(0, 1, 3)), QECGatesCost())
    with pytest.raises(NotImplementedError, match="scalar ECAddR"):
        elliptic_curve_phase_qec_cost(3, NativePoint(0, 1, 3))


def test_symbolic_modulus_preserves_original_integer_conversion_failure() -> None:
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    with pytest.raises(TypeError, match="Cannot convert"):
        get_cost_value(ECPhaseEstimateR(n, ECPoint(0, 1, p), 2, 1), QECGatesCost())
    with pytest.raises(TypeError, match="Cannot convert"):
        elliptic_curve_phase_qec_cost(n, NativePoint(0, 1, p), 2, 1)


@pytest.mark.parametrize("mismatch", ("modulus", "curve"))
def test_double_phase_model_preserves_original_consistency_properties(
    mismatch: str,
) -> None:
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.bloqs.cryptography.ecc.find_ecc_private_key import FindECCPrivateKey
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    modulus, curve = (5, 0) if mismatch == "modulus" else (3, 1)
    with pytest.raises(ValueError, match="Inconsistent"):
        get_cost_value(
            FindECCPrivateKey(3, ECPoint(0, 1, 3), ECPoint(0, 2, modulus, curve), 3),
            QECGatesCost(),
        )
    with pytest.raises(ValueError, match="Inconsistent"):
        elliptic_curve_double_phase_qec_cost(
            3, NativePoint(0, 1, 3), NativePoint(0, 2, modulus, curve), 3
        )


def test_symbolic_window_preserves_original_default_constructor_failure() -> None:
    from qualtran.bloqs.cryptography.ecc.ec_phase_estimate_r import ECPhaseEstimateR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, w = sympy.symbols("n w", positive=True, integer=True)
    with pytest.raises(TypeError, match="NoneType"):
        get_cost_value(ECPhaseEstimateR(n, ECPoint(0, 1, 3), w), QECGatesCost())
    with pytest.raises(TypeError, match="NoneType"):
        elliptic_curve_phase_qec_cost(n, NativePoint(0, 1, 3), w)
