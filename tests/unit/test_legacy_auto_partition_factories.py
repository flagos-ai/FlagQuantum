"""Source-valid empty layouts retain the exact child graph and refusal domains."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from flagquantum.compiler.formats.legacy_auto_partition_factories import (
    auto_partition_factories,
)
from flagquantum.compiler.formats.legacy_component_resolution import (
    resolve_component_program,
)
from flagquantum.compiler.formats.legacy_composition_fixture_factories import (
    composition_fixture_factories,
)
from flagquantum.compiler.formats.legacy_declared_fixture_factories import (
    declared_fixture_factories,
)
from flagquantum.compiler.registers.register_binding import bind_register_program
from flagquantum.core.ir.program import (
    FunctionRecord,
    ProgramRecord,
    verify_program_record,
)
from flagquantum.errors import SerializationError
from tests.unit.test_legacy_arithmetic_factories import _library

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("left_only", (False, True))
def test_empty_partition_source_roundtrip_retains_declared_child(
    left_only: bool,
) -> None:
    from qualtran.bloqs.bookkeeping.auto_partition import AutoPartition
    from qualtran.bloqs.for_testing.with_call_graph import TestBloqWithCallGraph

    source = AutoPartition(TestBloqWithCallGraph(), (), left_only=left_only)
    factories = declared_fixture_factories()
    factories.update(auto_partition_factories(lambda child: ProgramRecord((child,))))
    program = resolve_component_program(_library(source, 0), 0, factories)
    assert verify_program_record(program) == ()
    root = program.functions[0]
    assert root.registers == ()
    assert len(root.blocks[0].operations) == 1
    child = next(
        fn for fn in program.functions if fn.name == root.blocks[0].operations[0].callee
    )
    assert child.registers == () and child.blocks == ()
    with pytest.raises(ValueError, match="bodies"):
        bind_register_program(program, ())


def test_empty_partition_requires_explicit_child_context() -> None:
    child = FunctionRecord("child", (), registers=())
    args = {"bloq": child, "partitions": ()}
    factory = next(
        iter(auto_partition_factories(lambda fn: ProgramRecord((fn,))).values())
    )
    for invalid in ({}, {**args, "left_only": 2}, {**args, "partitions": ("q",)}):
        with pytest.raises(SerializationError):
            factory("main", None, invalid)
    missing = next(
        iter(auto_partition_factories(lambda fn: ProgramRecord(())).values())
    )
    with pytest.raises(SerializationError, match="retain"):
        missing("main", None, args)


@pytest.mark.parametrize("left_only", (False, True))
def test_empty_partition_preserves_executable_child_binding(left_only: bool) -> None:
    owner = composition_fixture_factories()[
        "qualtran.bloqs.for_testing.with_decomposition.TestIndependentParallelCombo"
    ]
    child = owner("child", None, {})
    assert isinstance(child, ProgramRecord)
    factory = next(iter(auto_partition_factories(lambda fn: child).values()))
    wrapped = factory(
        "main",
        (),
        {"bloq": child.functions[0], "partitions": (), "left_only": left_only},
    )
    assert isinstance(wrapped, ProgramRecord)
    assert verify_program_record(wrapped) == ()
    actual = bind_register_program(wrapped, (), clean=(0,))
    expected = bind_register_program(child, (), clean=(0,), entry="child")
    assert actual.circuit == expected.circuit
    assert actual.outputs == expected.outputs == ()
    assert actual.events == expected.events
