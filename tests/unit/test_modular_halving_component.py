"""Exact stored ModDbl adjoint preserves source gates and changed word ownership."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from flagquantum.compiler.registers.modular.modular_halving_component import (
    modular_halving_program,
)
from flagquantum.core.ir.program.register_types import montgomery_register_type
from tests.unit.inverse_component_checks import check_inverse_source

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("n,p", [(1, 1), (2, 3), (3, 5), (5, 31), (8, 251)])
def test_source_adjoint_stream_aliases_and_resources(n: int, p: int) -> None:
    from qualtran import QMontgomeryUInt
    from qualtran.bloqs.mod_arithmetic.mod_multiplication import ModDbl

    check_inverse_source(
        modular_halving_program(montgomery_register_type(n), p),
        ModDbl(QMontgomeryUInt(n), p).adjoint(),
    )
