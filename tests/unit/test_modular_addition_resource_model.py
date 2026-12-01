"""Whole modular-addition default models use native leaf prices only."""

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

from flagquantum.compiler.registers.modular.addition_resource_model import (
    source_constant_modular_addition_qec_cost,
    source_modular_addition_qec_cost,
    source_scaled_modular_addition_qec_cost,
)
from tests.unit.test_modular_addition_file import source_module as source_module

pytestmark = [
    pytest.mark.unit,
    pytest.mark.ftqc_reference,
    pytest.mark.usefixtures("source_module"),
]


@pytest.mark.parametrize(
    "kind", ("ModAdd", "CModAdd0", "CModAdd1", "ModAddK", "CModAddK", "CtrlScaleModAdd")
)
@pytest.mark.parametrize("profile", ("two", "three", "integer_object", "symbolic"))
def test_all_original_addition_owners_default_categories(
    kind: str, profile: str
) -> None:
    from qualtran import QUInt
    from qualtran.bloqs.mod_arithmetic import mod_addition
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, modulus = {
        "two": (2, 3),
        "three": (3, 3),
        "integer_object": (sympy.Integer(3), 3),
        "symbolic": (n, p),
    }[profile]
    if kind == "ModAdd":
        original = mod_addition.ModAdd(width, modulus)
    elif kind.startswith("CModAdd") and kind[-1] in "01":
        original = mod_addition.CModAdd(QUInt(width), modulus, int(kind[-1]))
    elif kind == "ModAddK":
        original = mod_addition.ModAddK(bitsize=width, mod=modulus, add_val=1)
    elif kind == "CModAddK":
        original = mod_addition.CModAddK(bitsize=width, k=1, mod=modulus)
    else:
        original = mod_addition.CtrlScaleModAdd(bitsize=width, k=1, mod=modulus)
    expected = get_cost_value(original, QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        if kind == "ModAdd":
            actual = source_modular_addition_qec_cost(width, modulus)
        elif kind.startswith("CModAdd") and kind[-1] in "01":
            actual = source_modular_addition_qec_cost(
                width, modulus, control_value=int(kind[-1])
            )
        elif kind == "CtrlScaleModAdd":
            actual = source_scaled_modular_addition_qec_cost(width, modulus)
        else:
            actual = source_constant_modular_addition_qec_cost(
                width, modulus, controlled=kind == "CModAddK"
            )
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name
