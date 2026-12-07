"""Approved Program scalar effects preserve phases without logical carriers."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


from dataclasses import replace

import pytest
import torch

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum import Circuit
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.compiler.registers.primitives.global_phase_component import (
    scalar_phase_program,
)
from flagquantum.compiler.resource_analysis.program_cost_query import (
    query_program_qec_gate_cost,
)
from flagquantum.compiler.resource_analysis.program_logical_width import (
    query_program_logical_width,
)
from flagquantum.core.ir import CircuitIR
from flagquantum.core.ir.program import (
    Operation,
    ProgramRecord,
    ValueRef,
    verify_program_record,
)
from flagquantum.core.ir.program.model import ConditionRef
from flagquantum.core.parameters import Parameter
from flagquantum.core.types.signatures import Signature
from tests.unit.measurement_checks import forced_branch

pytestmark = pytest.mark.unit


def test_nested_repeated_effects_and_exact_inverse_on_entangled_live_input() -> None:
    phase = scalar_phase_program(0.37)
    inverse = scalar_phase_program(-0.37)
    assert verify_program_record(phase) == ()
    assert query_program_logical_width(phase) == 0
    assert query_program_qec_gate_cost(phase, {}).asdict() == {}
    builder = ComponentProgramBuilder(Signature.build(q=1))
    builder.call_program(phase, {})
    builder.call_program(phase, {})
    builder.call_program(inverse, {})
    program = builder.finalize(dict(builder.inputs))
    bound = bind_register_program(program, ((1,),))
    assert bound.outputs == ((1,),) and bound.events == ()
    assert len(bound.circuit.instructions) == 12
    assert CircuitIR.from_json(bound.circuit.to_json()) == bound.circuit
    state = torch.tensor([1, 2j, -3j, 4], dtype=torch.complex128)
    state /= state.norm()
    actual = (
        Circuit(2, inputs=state, dtype=torch.complex128)
        .append(FieldOperation(2, bound.circuit.instructions))
        .state()
        .flatten()
    )
    torch.testing.assert_close(
        actual,
        state * complex(torch.exp(torch.tensor(0.37j, dtype=torch.complex128))),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize("outcome", (0, 1))
def test_measured_conditional_scalar_preserves_absolute_branch_amplitude(
    outcome: int,
) -> None:
    phase = scalar_phase_program(0.43)
    function = phase.functions[0]
    constant, effect = function.blocks[0].operations
    q = ValueRef("entry", 1, "qubit")
    after = ValueRef("entry", 2, "qubit")
    bit = ValueRef("entry", 3, "bool")
    block = replace(
        function.blocks[0],
        arguments=(q,),
        return_values=(after,),
        operations=(
            constant,
            Operation("measure", (q,), (after, bit)),
            replace(effect, condition_clauses=((ConditionRef(bit, True),),)),
        ),
    )
    measured = ProgramRecord((replace(function, blocks=(block,), registers=None),))
    bound = bind_register_program(measured, ((0,),))
    state = torch.tensor([1, 2j, -3j, 4], dtype=torch.complex128)
    state /= state.norm()
    expected = state.clone()
    expected[:2] *= int(outcome == 0)
    expected[2:] *= int(outcome == 1)
    if outcome:
        expected *= complex(torch.exp(torch.tensor(0.43j, dtype=torch.complex128)))
    torch.testing.assert_close(
        forced_branch(state, bound.circuit.instructions, (outcome,)),
        expected,
        atol=1e-12,
        rtol=0,
    )


def test_symbolic_effect_and_malformed_operation_boundaries() -> None:
    phase = scalar_phase_program(Parameter("theta"))
    bound = bind_register_program(phase, (), borrowed=(0,))
    state = torch.tensor([1, 2j], dtype=torch.complex128)
    state /= state.norm()
    result = (
        Circuit(1, inputs=state, dtype=torch.complex128)
        .append(FieldOperation(1, bound.circuit.instructions))
        .bind_parameters({"theta": 0.37})
        .state()
        .flatten()
    )
    torch.testing.assert_close(
        result,
        state * complex(torch.exp(torch.tensor(0.37j, dtype=torch.complex128))),
        atol=1e-12,
        rtol=0,
    )
    with pytest.raises(ValueError, match="physical wire"):
        bind_register_program(phase, ())
    function = phase.functions[0]
    block = function.blocks[0]
    for effect in (
        replace(block.operations[1], parameters=()),
        replace(block.operations[1], results=(ValueRef("entry", 1, "scalar"),)),
    ):
        malformed = replace(
            phase,
            functions=(
                replace(
                    function,
                    blocks=(replace(block, operations=(block.operations[0], effect)),),
                ),
            ),
        )
        assert verify_program_record(malformed)
