"""Native decomposition ownership and unchanged source graph assertions."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace

import pytest
import torch
from flagquantum_validation._component_graph_checks import (
    assert_component_decomposition,
)

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum import Circuit
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.core.ir.program import ProgramRecord, ValueRef
from flagquantum.ecosystem.cirq._register_graph import import_register_graph
from tests.unit.test_reference_testing_file import parallel_example

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def test_shaped_source_graph_reaches_assertion_and_normal_append() -> None:
    from qualtran import BloqBuilder, QBit, Register, Signature
    from qualtran.bloqs.basic_gates import CNOT
    from qualtran.testing import assert_valid_cbloq

    builder, values = BloqBuilder.from_signature(
        Signature((Register("q", QBit(), shape=(2,)),))
    )
    word = values["q"]
    word[0], word[1] = builder.add(CNOT(), ctrl=word[0], target=word[1])
    source = builder.finalize(q=word)
    assert_valid_cbloq(source)
    record = import_register_graph(source)
    registers = record.functions[0].registers
    assert registers is not None and registers[0].shape == (2,)
    verified = assert_component_decomposition(registers, lambda: record)
    bound = bind_register_program(verified, ((0,), (1,)))
    circuit = Circuit(2)
    circuit.append(FieldOperation(2, bound.circuit.instructions))
    columns = torch.stack(
        [
            Circuit.from_ir(
                circuit.to_ir(),
                inputs=column,
                dtype=torch.complex128,
            )
            .state()
            .flatten()
            for column in torch.eye(4, dtype=torch.complex128)
        ],
        dim=1,
    )
    torch.testing.assert_close(
        columns, torch.as_tensor(source.tensor_contract()), rtol=0, atol=1e-12
    )
    assert tuple(gate.name for gate in bound.circuit.instructions) == ("cx",)
    assert not bound.events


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
