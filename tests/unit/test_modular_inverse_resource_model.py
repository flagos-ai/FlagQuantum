"""Native Kaliski stage and wrapper default categories match the frozen source."""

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

from flagquantum.compiler.registers.modular.inversion.inverse_resource_model import (
    source_kaliski_iteration_qec_cost,
    source_modular_inverse_qec_cost,
)
from tests.unit.test_modular_inverse_file import source_module as source_module
from tests.unit.test_modular_multiplication_file import source as source

pytestmark = [
    pytest.mark.unit,
    pytest.mark.ftqc_reference,
    pytest.mark.usefixtures("source", "source_module"),
]


@pytest.mark.parametrize("stage", (None, 1, 2, 3, 4, 5, 6))
@pytest.mark.parametrize("profile", ("three", "five", "integer_object", "symbolic"))
def test_complete_iteration_and_every_stage_use_native_default_categories(
    stage: int | None, profile: str
) -> None:
    from qualtran.bloqs.mod_arithmetic import mod_division
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, modulus = {
        "three": (3, 3),
        "five": (5, 7),
        "integer_object": (sympy.Integer(3), 3),
        "symbolic": (n, p),
    }[profile]
    owner = (
        mod_division._KaliskiIteration
        if stage is None
        else getattr(mod_division, f"_KaliskiIterationStep{stage}")
    )
    original = owner(width, modulus) if stage in (None, 6) else owner(width)
    expected = get_cost_value(original, QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = source_kaliski_iteration_qec_cost(width, modulus, stage=stage)
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name


@pytest.mark.parametrize("adjoint", (False, True))
@pytest.mark.parametrize("symbolic", (False, True))
def test_full_inverse_and_doubling_defaults_are_independent_of_physical_counts(
    adjoint: bool, symbolic: bool
) -> None:
    from qualtran.bloqs.mod_arithmetic import mod_division
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, modulus = (n, p) if symbolic else (3, 3)
    expected = get_cost_value(
        mod_division.KaliskiModInverse(width, modulus, adjoint), QECGatesCost()
    )
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = source_modular_inverse_qec_cost(width, modulus, adjoint=adjoint)
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name


@pytest.mark.parametrize("width", (0, 1))
def test_original_short_concrete_multiand_refusal_is_preserved(width: int) -> None:
    from qualtran.bloqs.mod_arithmetic.mod_division import _KaliskiIterationStep1
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    with pytest.raises(ValueError, match="at least 3 control values"):
        get_cost_value(_KaliskiIterationStep1(width), QECGatesCost())
    with pytest.raises(ValueError, match="at least 3 control values"):
        source_kaliski_iteration_qec_cost(width, 3, stage=1)
