"""Complete source make status and native declared component class checks."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from types import SimpleNamespace
from typing import Any

import pytest
from flagquantum_validation._example_make import check_component_example_make
from flagquantum_validation.component_examples import ComponentExample
from flagquantum_validation.example_checks import CheckStatus

from flagquantum.compiler.formats.component_library.library import ComponentLibrary

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("case", ("valid", "wrong", "factory"))
def test_original_make_outcomes(case: str) -> None:
    from qualtran.bloqs.basic_gates import Hadamard, XGate
    from qualtran.testing import check_bloq_example_make

    def source_factory() -> Any:
        if case == "factory":
            raise ValueError("factory fixture")
        return XGate() if case == "wrong" else Hadamard()

    expected, message = check_bloq_example_make(
        SimpleNamespace(make=source_factory, name="fixture", bloq_cls=Hadamard)
    )

    def native_factory() -> object:
        if case == "factory":
            raise ValueError("factory fixture")
        return object() if case == "wrong" else ComponentLibrary()

    result = check_component_example_make(
        ComponentExample[object](native_factory, "fixture", ComponentLibrary)
    )
    assert result.status.name == expected.name
    if case == "factory":
        assert result.message == message == "fixture: factory fixture"
    elif case == "valid":
        assert result.status is CheckStatus.PASS and not result.message
    else:
        assert "is not an instance of" in result.message


def test_factory_cancellation_propagates() -> None:
    def cancel() -> ComponentLibrary:
        raise KeyboardInterrupt("cancel fixture")

    with pytest.raises(KeyboardInterrupt, match="cancel fixture"):
        check_component_example_make(
            ComponentExample(cancel, "fixture", ComponentLibrary)
        )
