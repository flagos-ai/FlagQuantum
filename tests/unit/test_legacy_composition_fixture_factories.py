"""Serialized composition roots reuse the accepted source graph consumers."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace

import pytest

from flagquantum.compiler.formats.legacy_atomic_fixture_factories import (
    atomic_fixture_factories,
)
from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_composition_fixture_factories import (
    composition_fixture_factories,
)
from flagquantum.compiler.formats.legacy_word_factories import _rename_program
from flagquantum.core.ir.program import verify_program_record
from flagquantum.errors import SerializationError
from tests.unit.composition_fixtures import Mode
from tests.unit.test_composition_fixtures import (
    assert_composition_port_actions_and_projection,
)
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("mode", ("serial", "parallel", "independent"))
def test_complete_composition_constructor_source_consumers(mode: Mode) -> None:
    from qualtran.bloqs.for_testing import with_decomposition as source

    kind = {
        "serial": "TestSerialCombo",
        "parallel": "TestParallelCombo",
        "independent": "TestIndependentParallelCombo",
    }[mode]
    original = getattr(source, kind)()
    program = resolve_component_program(
        _library(original, 0),
        0,
        {**atomic_fixture_factories(), **composition_fixture_factories()},
    )
    assert verify_program_record(program) == ()
    renamed = _rename_program(program, "main")
    names = {
        function.name: function.name.rsplit(".", 1)[-1]
        for function in renamed.functions[1:]
    }
    renamed = replace(
        renamed,
        functions=tuple(
            replace(
                function,
                name=names.get(function.name, function.name),
                blocks=tuple(
                    replace(
                        block,
                        operations=tuple(
                            (
                                replace(op, callee=names.get(op.callee, op.callee))
                                if op.callee
                                else op
                            )
                            for op in block.operations
                        ),
                    )
                    for block in function.blocks
                ),
            )
            for function in renamed.functions
        ),
    )
    assert_composition_port_actions_and_projection(mode, renamed)


def test_composition_constructor_rejects_metadata_and_signatures() -> None:
    for factory in composition_fixture_factories().values():
        with pytest.raises(SerializationError, match="arguments"):
            factory("root", None, {"unexpected": 1})
    serial = composition_fixture_factories()[
        "qualtran.bloqs.for_testing.with_decomposition.TestSerialCombo"
    ]
    with pytest.raises(SerializationError, match="signature"):
        serial("root", (), {})
