"""Local component binding preserves actual work reuse and pool ownership."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace
from typing import Any

import pytest

from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.compiler.registers.layout._local_register_binding import (
    _bind_local_register_program,
)
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.core.types.bindings import RegisterBinding
from flagquantum.core.types.register_types import quantum_bit_type
from flagquantum.core.types.registers import Register
from flagquantum.core.types.signatures import Signature

pytestmark = pytest.mark.unit


def test_repeated_quantum_calls_keep_only_live_physical_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.registers.component_power import binary_power_program
    from flagquantum.compiler.registers.layout import register_binding
    from flagquantum.core.ir.program import ProgramRecord

    observed: list[int] = []
    original = register_binding._PhysicalBinding.emit

    def observe(self: Any, position: int, operation: Any) -> None:
        original(self, position, operation)
        observed.append(len(self.qubits))

    monkeypatch.setattr(register_binding._PhysicalBinding, "emit", observe)
    rotation = Instruction("rz", (0,), {"theta": 0.00037})
    child = bit_gate_function(
        "rotation",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (rotation,)),
    )
    record = binary_power_program(ProgramRecord((child,)), 13)
    bound = bind_register_program(record, ((0,),))
    assert bound.outputs == ((0,),)
    assert bound.circuit.instructions == (rotation,) * 8192
    assert not bound.events
    assert max(observed) == 2


@pytest.mark.parametrize("dirty", [False, True])
@pytest.mark.parametrize("reverse_storage", [False, True])
def test_local_binding_reuses_work_and_rejects_forward_references(
    dirty: bool, reverse_storage: bool
) -> None:
    bit = quantum_bit_type()
    cx = bit_gate_function(
        "cx",
        (Register("a", bit), Register("b", bit)),
        CircuitIR(2, (Instruction("cx", (0, 1)),)),
    )
    builder = ComponentProgramBuilder(Signature((Register("data", bit),)), (cx,))
    data = builder.inputs["data"]
    for _ in range(3):
        work = builder.allocate(dtype=bit, dirty=dirty)
        for _ in range(2):
            data, returned_work = builder.call_tuple("cx", {"a": data, "b": work})
            assert isinstance(returned_work, RegisterBinding)
            work = returned_work
        assert isinstance(work, RegisterBinding)
        builder.free(work, dirty=dirty)
    program = builder.finalize({"data": data})
    if reverse_storage:
        program = replace(
            program,
            functions=tuple(
                replace(
                    function,
                    blocks=(
                        replace(
                            function.blocks[0],
                            operations=tuple(reversed(function.blocks[0].operations)),
                        ),
                    ),
                )
                for function in program.functions
            ),
        )
        with pytest.raises(ValueError, match="invalid local register Program"):
            _bind_local_register_program(program, "main")
        return
    actual = _bind_local_register_program(program, "main")
    expected = bind_register_program(
        program,
        ((0,),),
        clean=() if dirty else (1,),
        borrowed=(1,) if dirty else (),
        input_ownership=((0, False),),
    )
    assert actual == expected
    assert actual.circuit.n_wires == 2
    assert len(actual.events) == 6


def test_local_binding_rejects_invalid_entry() -> None:
    builder = ComponentProgramBuilder(
        Signature((Register("data", quantum_bit_type()),))
    )
    program = builder.finalize(builder.inputs)
    with pytest.raises(ValueError, match="unknown Program entry"):
        _bind_local_register_program(program, "missing")
    empty = replace(program, functions=(replace(program.functions[0], blocks=()),))
    with pytest.raises(ValueError, match="finite function bodies"):
        _bind_local_register_program(empty, "main")


def test_local_binding_transfers_reused_input_as_output() -> None:
    from flagquantum.core.types.registers import RegisterSide

    bit = quantum_bit_type()
    builder = ComponentProgramBuilder(
        Signature(
            (
                Register("old", bit, side=RegisterSide.LEFT),
                Register("new", bit, side=RegisterSide.RIGHT),
            )
        )
    )
    old = builder.inputs["old"]
    assert isinstance(old, RegisterBinding)
    builder.free(old)
    new = builder.allocate(dtype=bit)
    bound = _bind_local_register_program(builder.finalize({"new": new}), "main")
    assert bound.outputs == ((0,),)
    assert bound.circuit.n_wires == 1
    assert [(event.kind, event.qubits) for event in bound.events] == [
        ("free", (0,)),
        ("allocate", (0,)),
    ]


def test_local_empty_component_retains_scalar_carrier() -> None:
    builder = ComponentProgramBuilder(Signature(()))
    bound = _bind_local_register_program(builder.finalize({}), "main")
    assert bound.circuit.n_wires == 1
    assert bound.circuit.instructions == ()
    assert bound.outputs == ()
    assert bound.events == ()


def test_registerless_scalar_records_physical_carrier_lease() -> None:
    from flagquantum.compiler.registers.primitives.global_phase_component import (
        scalar_phase_program,
    )

    bound = _bind_local_register_program(scalar_phase_program(0.37), "main")
    assert bound.outputs == ()
    assert len(bound.circuit.instructions) == 4
    assert [
        (event.kind, event.qubits, event.instruction_offset) for event in bound.events
    ] == [
        ("allocate", (0,), 0),
        ("free", (0,), 4),
    ]


def test_registerless_scalar_export_replays_its_clean_lease() -> None:
    pytest.importorskip("numpy")
    import numpy as np
    import torch

    from flagquantum.compiler.registers.primitives.global_phase_component import (
        scalar_phase_program,
    )
    from flagquantum.ecosystem.cirq._register_gate import RegisterCirqGate

    cirq = pytest.importorskip("cirq")
    bound = _bind_local_register_program(scalar_phase_program(0.37), "main")
    gate = RegisterCirqGate(bound, Signature(()), feedback_key_prefix="scalar")
    operations = cirq.decompose_once(gate.on())
    assert len(operations) == 4
    qubits = sorted({q for op in operations for q in op.qubits})
    assert len(qubits) == 1
    matrix = cirq.Circuit(operations).unitary(qubit_order=qubits)
    np.testing.assert_allclose(matrix, np.exp(0.37j) * np.eye(2), atol=1e-12, rtol=0)
    state = torch.tensor([1, 0], dtype=torch.complex128)
    assert torch.count_nonzero(torch.as_tensor(matrix) @ state) == 1


@pytest.mark.parametrize("dirty", [False, True])
def test_shared_allocation_capacity_reuses_released_storage(dirty: bool) -> None:
    from flagquantum.compiler.registers.component_power import binary_power_program
    from flagquantum.compiler.registers.layout._local_register_binding import (
        _allocation_capacity,
    )

    bit = quantum_bit_type()
    builder = ComponentProgramBuilder(Signature((Register("data", bit),)))
    work = builder.allocate(3, dirty=dirty)
    assert isinstance(work, RegisterBinding)
    builder.free(work, dirty=dirty)
    child = builder.finalize(builder.inputs)
    record = binary_power_program(child, 20)
    functions = {function.name: function for function in record.functions}
    capacity = _allocation_capacity(functions, record.functions[0].name)
    assert capacity == {dirty: 4, not dirty: 0}


@pytest.mark.parametrize("dirty", [False, True])
def test_shared_capacity_bounds_literal_expanded_allocation_sum(dirty: bool) -> None:
    from flagquantum.compiler.registers.component_power import binary_power_program
    from flagquantum.compiler.registers.layout._local_register_binding import (
        _allocation_capacity,
    )
    from flagquantum.core.ir.program.register_verifier import executable_register_width

    bit = quantum_bit_type()
    builder = ComponentProgramBuilder(Signature((Register("data", bit),)))
    work = builder.allocate(2, dirty=dirty)
    assert isinstance(work, RegisterBinding)
    builder.free(work, dirty=dirty)
    record = binary_power_program(builder.finalize(builder.inputs), 5)
    functions = {function.name: function for function in record.functions}
    expected = {False: 0, True: 0}
    pending = list(record.functions[0].blocks[0].operations)
    while pending:
        operation = pending.pop()
        if operation.opcode == "call":
            pending.extend(functions[operation.callee or ""].blocks[0].operations)
        elif operation.opcode == "allocate_register":
            assert operation.register_type is not None
            assert operation.workspace_dirty is not None
            expected[operation.workspace_dirty] += executable_register_width(
                operation.register_type
            )
    capacity = _allocation_capacity(functions, record.functions[0].name)
    assert capacity == {dirty: 3, not dirty: 0}
    assert capacity[dirty] < expected[dirty]


def test_local_capacity_retains_unreleased_call_outputs() -> None:
    from flagquantum.compiler.registers.layout._local_register_binding import (
        _allocation_capacity,
    )
    from flagquantum.core.types.registers import RegisterSide

    bit = quantum_bit_type()
    builder = ComponentProgramBuilder(
        Signature((Register("output", bit, shape=(3,), side=RegisterSide.RIGHT),))
    )
    outputs = tuple(builder.allocate(dtype=bit) for _ in range(3))
    record = builder.finalize({"output": outputs})
    functions = {function.name: function for function in record.functions}
    assert _allocation_capacity(functions, "main") == {False: 3, True: 0}
    bound = _bind_local_register_program(record, "main")
    assert bound.outputs == ((0,), (1,), (2,))


@pytest.mark.parametrize("dirty", [False, True])
def test_local_capacity_returns_mixed_word_to_original_pools(dirty: bool) -> None:
    builder = ComponentProgramBuilder(Signature(()))
    clean = builder.allocate(dtype=quantum_bit_type())
    borrowed = builder.allocate(dtype=quantum_bit_type(), dirty=True)
    builder.free(builder.join((clean, borrowed)), dirty=dirty)
    clean = builder.allocate(dtype=quantum_bit_type())
    borrowed = builder.allocate(dtype=quantum_bit_type(), dirty=True)
    builder.free(builder.join((clean, borrowed)), dirty=not dirty)
    record = builder.finalize({})
    actual = _bind_local_register_program(record, "main")
    expected = bind_register_program(
        record, (), clean=(0,), borrowed=(1,), allow_workspace_outputs=True
    )
    assert actual == expected


def test_local_dense_binding_reuses_materialized_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.registers.component_power import binary_power_program
    from flagquantum.compiler.registers.layout import _local_register_binding as local
    from flagquantum.compiler.registers.layout.register_binding import (
        BoundRegisterProgram,
    )
    from flagquantum.core.ir.program import ProgramRecord

    captured: list[BoundRegisterProgram] = []
    original = bind_register_program

    def capture(*args: Any, **kwargs: Any) -> BoundRegisterProgram:
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    monkeypatch.setattr(local, "bind_register_program", capture)
    gate = Instruction("rz", (0,), {"theta": 0.00037})
    child = bit_gate_function(
        "rotation",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (gate,)),
    )
    record = binary_power_program(ProgramRecord((child,)), 13)
    actual = local._bind_local_register_program(record, "main")
    assert actual is captured[0]
    assert actual.circuit.instructions == (gate,) * 8192
    assert actual.outputs == ((0,),)
    assert actual.events == ()


def test_sparse_compaction_retains_unchanged_instruction_and_event_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.registers.layout import _local_register_binding as local
    from flagquantum.compiler.registers.layout.register_binding import (
        BoundRegisterProgram,
        WorkspaceEvent,
    )
    from flagquantum.core.ir.program import ProgramRecord

    child = bit_gate_function(
        "main",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("h", (0,)),)),
    )
    stable = Instruction("h", (0,))
    moved = Instruction("cx", (0, 2))
    stable_event = WorkspaceEvent(0, "allocate", (0,), False)
    moved_event = WorkspaceEvent(1, "free", (2,), False)
    original = BoundRegisterProgram(
        CircuitIR(3, (stable, moved)),
        ((0,),),
        (stable_event, moved_event),
    )

    def bind(*args: Any, **kwargs: Any) -> BoundRegisterProgram:
        return original

    monkeypatch.setattr(local, "bind_register_program", bind)
    actual = local._bind_local_register_program(ProgramRecord((child,)), "main")
    assert actual.circuit.n_wires == 2
    assert actual.circuit.instructions == (stable, Instruction("cx", (0, 1)))
    assert actual.circuit.instructions[0] is stable
    assert actual.circuit.instructions[1] is not moved
    assert actual.events == (stable_event, replace(moved_event, qubits=(1,)))
    assert actual.events[0] is stable_event
    assert actual.events[1] is not moved_event
    assert original.circuit.n_wires == 3
    assert moved.wires == (0, 2)
    assert moved_event.qubits == (2,)
