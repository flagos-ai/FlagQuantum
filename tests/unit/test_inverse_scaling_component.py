"""Complete stored inverse scaling retains frozen connections, feedback and resources."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from flagquantum.compiler.registers.modular.inversion.inverse_scaling_component import (
    inverse_scaling_program,
)
from tests.unit.inverse_component_checks import check_inverse_source

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("n,p", [(2, 3), (3, 5), (5, 31), (8, 251)])
@pytest.mark.parametrize("adjoint", [False, True])
def test_complete_source_stream_aliases_and_models(
    n: int, p: int, adjoint: bool
) -> None:
    from qualtran.bloqs.mod_arithmetic.mod_division import _KaliskiIterationStep6

    source = _KaliskiIterationStep6(n, p)
    if adjoint:
        source = source.adjoint()
    check_inverse_source(inverse_scaling_program(n, p, adjoint=adjoint), source)
