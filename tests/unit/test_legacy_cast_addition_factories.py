"""Serialized cast addition uses the same verified executable Program."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from flagquantum.compiler.formats.legacy_cast_addition_factories import (
    cast_addition_factories,
)
from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_word_factories import _rename_program
from flagquantum.compiler.registers.layout.cast_addition import cast_add_fixture
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import verify_program_record
from flagquantum.errors import SerializationError
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("width", (1, 2, 4))
def test_cast_addition_constructor_reuses_exact_program(width: int) -> None:
    from qualtran.bloqs.for_testing.casting import TestCastToFrom

    program = resolve_component_program(
        _library(TestCastToFrom(width), 0), 0, cast_addition_factories()
    )
    expected = _rename_program(cast_add_fixture(width), program.functions[0].name)
    assert program == expected
    assert verify_program_record(program) == ()
    ports = (tuple(reversed(range(width))), tuple(range(width, 2 * width)))
    work = tuple(range(2 * width, 3 * width - 1))
    assert bind_register_program(program, ports, clean=work) == bind_register_program(
        expected, ports, clean=work
    )


def test_cast_addition_constructor_validates_metadata() -> None:
    factory = next(iter(cast_addition_factories().values()))
    assert factory("main", None, {}) == _rename_program(cast_add_fixture(4), "main")
    for args in ({"bitsize": True}, {"extra": 1}):
        with pytest.raises(SerializationError):
            factory("main", None, args)
    with pytest.raises(SerializationError, match="signature"):
        factory("main", (), {"bitsize": 2})
