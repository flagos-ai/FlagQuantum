"""Negation/subtraction category models retain every source correction call."""

import sys
from dataclasses import fields
from unittest.mock import patch

import pytest
import sympy

from flagquantum.compiler.registers.modular.subtraction_resource_model import (
    source_modular_negation_qec_cost,
    source_modular_subtraction_qec_cost,
)
from tests.unit.test_modular_subtraction_file import source as source

pytestmark = [
    pytest.mark.unit,
    pytest.mark.ftqc_reference,
    pytest.mark.usefixtures("source"),
]


@pytest.mark.parametrize("negate", (False, True))
@pytest.mark.parametrize("control_value", (None, 0, 1))
@pytest.mark.parametrize("profile", ("two", "three", "integer_object", "symbolic"))
def test_default_modular_negation_subtraction_categories(
    negate: bool, control_value: int | None, profile: str
) -> None:
    from qualtran import QMontgomeryUInt
    from qualtran.bloqs.mod_arithmetic import mod_subtraction
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, modulus = {
        "two": (2, 1),
        "three": (3, 3),
        "integer_object": (sympy.Integer(3), 3),
        "symbolic": (n, p),
    }[profile]
    name = ("C" if control_value is not None else "") + (
        "ModNeg" if negate else "ModSub"
    )
    args = (
        (QMontgomeryUInt(width), modulus)
        if control_value is None
        else (QMontgomeryUInt(width), modulus, control_value)
    )
    expected = get_cost_value(getattr(mod_subtraction, name)(*args), QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = (
            source_modular_negation_qec_cost
            if negate
            else source_modular_subtraction_qec_cost
        )(width, modulus, control_value=control_value)
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name
