"""Source declaration resolution shares the accepted model and refuses execution."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from examples.algorithms.resource_call_graphs import declared_example as example_model
from flagquantum.compiler._component_trace.declared_fixture import declared_example
from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_declared_fixture_factories import (
    declared_fixture_factories,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import verify_program_record
from flagquantum.core.ir.program.signatures import Signature
from flagquantum.errors import SerializationError
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def test_declared_constructor_retains_bodyless_source() -> None:
    from qualtran.bloqs.for_testing.with_call_graph import TestBloqWithCallGraph

    source = TestBloqWithCallGraph()
    program = resolve_component_program(
        _library(source, 0), 0, declared_fixture_factories()
    )
    assert verify_program_record(program) == ()
    assert len(program.functions) == 1
    entry = program.functions[0]
    assert entry.registers == tuple(source.signature) == ()
    assert entry.blocks == ()
    assert example_model is declared_example
    assert declared_example()[0].qubits == len(source.signature)
    with pytest.raises(ValueError, match="bodies"):
        bind_register_program(program, ())
    with pytest.raises(
        NotImplementedError, match="does not support classical simulation"
    ):
        source.call_classically()


def test_declared_constructor_validates_metadata() -> None:
    factory = next(iter(declared_fixture_factories().values()))
    with pytest.raises(SerializationError, match="arguments"):
        factory("main", None, {"n": 3})
    with pytest.raises(SerializationError, match="signature"):
        factory("main", tuple(Signature.build(q=1)), {})
