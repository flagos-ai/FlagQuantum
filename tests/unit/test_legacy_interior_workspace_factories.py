"""Interior constructor resolution retains the accepted physical owner."""

import pytest
import sympy

from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_interior_workspace_factories import (
    interior_workspace_factories,
)
from flagquantum.compiler.formats.legacy_word_factories import _rename_program
from flagquantum.compiler.registers.interior_workspace import interior_workspace_fixture
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import verify_program_record
from flagquantum.errors import SerializationError
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("width", (1, 2, 3, sympy.Symbol("n")))
def test_interior_constructor_uses_exact_existing_graph(
    width: int | sympy.Expr,
) -> None:
    from qualtran.bloqs.for_testing.interior_alloc import InteriorAlloc

    program = resolve_component_program(
        _library(InteriorAlloc(width), 0), 0, interior_workspace_factories()
    )
    expected = _rename_program(
        interior_workspace_fixture(width), program.functions[0].name
    )
    assert program == expected
    assert verify_program_record(program) == ()
    if isinstance(width, int):
        ports = (tuple(reversed(range(width))), tuple(range(width, 2 * width)))
        work = tuple(range(2 * width, 3 * width))
        assert bind_register_program(
            program, ports, clean=work
        ) == bind_register_program(expected, ports, clean=work)
    else:
        with pytest.raises(ValueError, match="bodies"):
            bind_register_program(program, ())


def test_interior_constructor_validates_metadata() -> None:
    factory = next(iter(interior_workspace_factories().values()))
    for arguments in ({}, {"n": True}, {"n": 1, "extra": 1}):
        with pytest.raises(SerializationError):
            factory("main", None, arguments)
    with pytest.raises(SerializationError, match="signature"):
        factory("main", (), {"n": 2})
