"""Native decomposition ownership and unchanged source graph assertions."""

from dataclasses import replace

import pytest

from flagquantum.core.ir.program import ProgramRecord, ValueRef
from flagquantum.testing._component_graph_checks import assert_component_decomposition
from tests.unit.test_reference_testing_file import parallel_example

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def test_complete_native_graph_and_original_parallel_decomposition() -> None:
    from qualtran.bloqs.for_testing import TestParallelCombo
    from qualtran.testing import assert_valid_bloq_decomposition

    original = TestParallelCombo()
    graph = assert_valid_bloq_decomposition(original)
    assert graph.signature == original.signature
    record = parallel_example()
    registers = record.functions[0].registers
    assert registers is not None
    assert assert_component_decomposition(registers, lambda: record) is record


@pytest.mark.parametrize("fault", ("parent", "missing", "duplicate", "return"))
def test_native_graph_refuses_invalid_ownership(fault: str) -> None:
    record = parallel_example()
    function = record.functions[0]
    registers = function.registers
    assert registers is not None
    if fault == "parent":
        with pytest.raises(ValueError, match="Parent registers"):
            assert_component_decomposition((), lambda: record)
        return
    block = function.blocks[0]
    operation = block.operations[0]
    if fault == "missing":
        operation = replace(operation, operands=(ValueRef("entry", 99, "register"),))
        block = replace(block, operations=(operation,))
    elif fault == "duplicate":
        block = replace(block, operations=(operation, operation))
    else:
        block = replace(block, return_values=(ValueRef("entry", 99, "register"),))
    bad = replace(
        record, functions=(replace(function, blocks=(block,)), *record.functions[1:])
    )
    with pytest.raises(ValueError, match="invalid component graph"):
        assert_component_decomposition(registers, lambda: bad)


def test_entry_and_factory_failures() -> None:
    record = parallel_example()
    with pytest.raises(ValueError, match="unknown component entry"):
        assert_component_decomposition((), lambda: record, "absent")
    function = record.functions[0]
    assert function.registers is not None
    declaration = replace(
        record, functions=(replace(function, blocks=()), *record.functions[1:])
    )
    with pytest.raises(ValueError, match="requires a stored body"):
        assert_component_decomposition(function.registers, lambda: declaration)

    def fail() -> ProgramRecord:
        raise NotImplementedError("atomic component")

    with pytest.raises(NotImplementedError, match="atomic component"):
        assert_component_decomposition((), fail)
