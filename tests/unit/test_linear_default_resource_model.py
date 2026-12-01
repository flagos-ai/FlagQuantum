"""Every default linear comparison field follows the frozen declarations."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import sys
from dataclasses import fields
from hashlib import sha1
from pathlib import Path
from unittest.mock import patch

import pytest
import sympy

from flagquantum.compiler.registers.comparison.linear_resource_model import (
    source_controlled_linear_comparison_qec_cost,
    source_linear_comparison_qec_cost,
)
from tests.unit.test_modular_multiplication_file import source as source

pytestmark = [
    pytest.mark.unit,
    pytest.mark.ftqc_reference,
    pytest.mark.usefixtures("source"),
]


@pytest.fixture(scope="module", autouse=True)
def frozen_comparison() -> None:
    from qualtran.bloqs.arithmetic import comparison

    raw = Path(comparison.__file__).read_bytes()
    assert (
        sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        == "ae1f0275d081eae99fcf7786659dd33873083f18"
    )


@pytest.mark.parametrize(
    "width", (1, 2, 3, sympy.Integer(3), sympy.Symbol("n", positive=True, integer=True))
)
@pytest.mark.parametrize("signed", (False, True))
@pytest.mark.parametrize("control_value", (None, 0, 1))
def test_linear_and_controlled_default_categories(
    width: int | sympy.Expr, signed: bool, control_value: int | None
) -> None:
    from qualtran import QInt, QUInt
    from qualtran.bloqs.arithmetic.comparison import (
        CLinearDepthGreaterThan,
        LinearDepthGreaterThan,
    )
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    original = (
        LinearDepthGreaterThan(width, signed=signed)
        if control_value is None
        else CLinearDepthGreaterThan(
            (QInt if signed else QUInt)(width), cv=control_value
        )
    )
    expected = get_cost_value(original, QECGatesCost())
    denied = {
        name: None
        for name in sys.modules
        if name.split(".", 1)[0] in {"qualtran", "cirq", "kickmix"}
    }
    with patch.dict(sys.modules, denied):
        actual = (
            source_linear_comparison_qec_cost(width, signed=signed)
            if control_value is None
            else source_controlled_linear_comparison_qec_cost(
                width, control_value=control_value, signed=signed
            )
        )
    for field in fields(actual):
        assert (
            sympy.simplify(getattr(actual, field.name) - getattr(expected, field.name))
            == 0
        ), field.name
