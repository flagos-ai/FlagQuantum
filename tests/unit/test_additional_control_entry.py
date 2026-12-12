"""Additional control retains the actual entry of a stored typed component."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from flagquantum.compiler.registers.comparison._component_gates import (
    comparison_bit_functions,
)
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.compiler.registers.modular.additional_control_component import (
    _control_calls,
)
from flagquantum.core.ir import Instruction
from flagquantum.core.ir.program import verify_program_record
from flagquantum.core.types.signatures import Signature

pytestmark = pytest.mark.unit


def test_additional_control_uses_named_entry_and_retains_exact_gate_operands() -> None:
    x, _ = comparison_bit_functions()
    builder = ComponentProgramBuilder(Signature.build(q=1), (x,), name="named_entry")
    record = builder.finalize(builder.call_dict(x.name, builder.inputs))
    controlled = _control_calls(record, ())
    assert controlled.functions[0].name == "named_entry"
    assert verify_program_record(controlled) == ()
    bound = bind_register_program(controlled, ((2,), (0,)), entry="named_entry")
    assert bound.circuit.instructions == (Instruction("cx", (2, 0)),)
    assert bound.outputs == ((2,), (0,))
