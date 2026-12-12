"""Native ECC default estimates do not consume any original leaf prices."""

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

from flagquantum.algorithms.cryptography.elliptic_curve_resource_cost import (
    elliptic_curve_addition_qec_cost,
    elliptic_curve_terminal_qec_cost,
    elliptic_curve_window_addition_qec_cost,
)
from tests.unit.test_ecc_addition_model import frozen_source as frozen_source
from tests.unit.test_ecc_addition_model import original, source_key
from tests.unit.test_ecc_window_controlled import (
    frozen_window_source as frozen_window_source,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("stage", (None, 1, 2, 3, 4, 5, 6))
@pytest.mark.parametrize(
    "profile",
    ("small", "five", "window", "symbolic", "symbolic_window_four", "integer_object"),
)
def test_default_native_root_and_six_stage_categories(
    stage: int | None, profile: str
) -> None:
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, modulus, window = {
        "small": (3, 3, 1),
        "five": (4, 5, 1),
        "window": (5, 7, 5),
        "symbolic": (n, p, 1),
        "symbolic_window_four": (4 * n, p, 4),
        "integer_object": (sympy.Integer(3), 3, 1),
    }[profile]
    expected = get_cost_value(original(width, modulus, window, stage), QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = elliptic_curve_addition_qec_cost(width, modulus, window, stage=stage)
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name


def test_unknown_terminal_is_not_silently_free() -> None:
    with pytest.raises(NotImplementedError, match="Missing ECC terminal"):
        elliptic_curve_terminal_qec_cost(("UnknownArithmetic", 3))


@pytest.mark.parametrize("symbolic", (False, True))
def test_every_terminal_is_independently_priced_without_original_rates(
    symbolic: bool,
) -> None:
    from qualtran.resource_counting import (
        QECGatesCost,
        SympySymbolAllocator,
        get_cost_value,
    )

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, modulus = (n, p) if symbolic else (3, 3)
    root = original(width, modulus, 1, None)
    terminals = {
        source_key(leaf): leaf
        for stage in root.build_call_graph(SympySymbolAllocator())
        for leaf in stage.build_call_graph(SympySymbolAllocator())
    }
    for key, leaf in terminals.items():
        expected = get_cost_value(leaf, QECGatesCost())
        denied = {
            name: None
            for name in sys.modules
            if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
        }
        with patch.dict(sys.modules, denied):
            actual = elliptic_curve_terminal_qec_cost(key)
        for field in fields(actual):
            assert (
                sympy.simplify(
                    getattr(actual, field.name) - getattr(expected, field.name)
                )
                == 0
            ), (key, field.name)


@pytest.mark.parametrize(
    "profile",
    (
        "small",
        "blocked",
        "modulus_five",
        "symbolic",
        "original_example",
        "integer_object",
    ),
)
def test_window_default_uses_native_lookup_and_curve_models(profile: str) -> None:
    from qualtran.bloqs.cryptography.ecc.ec_add_r import ECWindowAddR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    from flagquantum.algorithms.cryptography.elliptic_curve_point import (
        ECPoint as NativePoint,
    )

    n = sympy.Symbol("n", positive=True, integer=True)
    width, address, window, modulus, x, y, a = {
        "small": (3, 1, 1, 3, 0, 1, 0),
        "blocked": (3, 5, 1, 3, 0, 1, 0),
        "modulus_five": (4, 2, 2, 5, 0, 1, 0),
        "symbolic": (n, 2, 1, 3, 0, 1, 0),
        "original_example": (16, 4, 1, 7, 2, 2, 3),
        "integer_object": (sympy.Integer(3), 1, 1, 3, 0, 1, 0),
    }[profile]
    expected = get_cost_value(
        ECWindowAddR(width, ECPoint(x, y, modulus, a), address, window), QECGatesCost()
    )
    point = NativePoint(x, y, modulus, a)
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = elliptic_curve_window_addition_qec_cost(width, point, address, window)
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name


@pytest.mark.parametrize("symbolic_window", (False, True))
def test_original_failed_default_queries_are_retained(symbolic_window: bool) -> None:
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    p, w = sympy.symbols("p w", positive=True, integer=True)
    modulus, window = (3, w) if symbolic_window else (p, 1)
    with pytest.raises(TypeError, match="NoneType.*not iterable"):
        get_cost_value(original(3, modulus, window, None), QECGatesCost())
    with pytest.raises(TypeError, match="NoneType.*not iterable"):
        elliptic_curve_addition_qec_cost(3, modulus, window)


def test_original_symbolic_address_window_failure_is_retained() -> None:
    from qualtran.bloqs.cryptography.ecc.ec_add_r import ECWindowAddR
    from qualtran.bloqs.cryptography.ecc.ec_point import ECPoint
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    from flagquantum.algorithms.cryptography.elliptic_curve_point import (
        ECPoint as NativePoint,
    )

    window = sympy.Symbol("w", positive=True, integer=True)
    with pytest.raises(TypeError, match="NoneType.*not iterable"):
        get_cost_value(ECWindowAddR(3, ECPoint(0, 1, 3, 0), window), QECGatesCost())
    with pytest.raises(TypeError, match="NoneType.*not iterable"):
        elliptic_curve_window_addition_qec_cost(3, NativePoint(0, 1, 3, 0), window)
