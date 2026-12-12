"""Native signed/corrective doubling costs match the unmodified source."""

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

from flagquantum.compiler.registers.modular.doubling_resource_model import (
    source_modular_doubling_qec_cost,
)
from tests.unit.test_modular_multiplication_file import source as source

pytestmark = [
    pytest.mark.unit,
    pytest.mark.ftqc_reference,
    pytest.mark.usefixtures("source"),
]


@pytest.mark.parametrize("profile", ("three", "five", "symbolic", "integer_object"))
def test_doubling_default_categories_preserve_original_signed_correction(
    profile: str,
) -> None:
    from qualtran import QMontgomeryUInt
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import ModDbl
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    n, p = sympy.symbols("n p", positive=True, integer=True)
    width, modulus = {
        "three": (3, 3),
        "five": (5, 7),
        "symbolic": (n, p),
        "integer_object": (sympy.Integer(3), 3),
    }[profile]
    expected = get_cost_value(ModDbl(QMontgomeryUInt(width), modulus), QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = source_modular_doubling_qec_cost(width, modulus)
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name
