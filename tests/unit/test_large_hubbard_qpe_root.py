"""Retain the complete actual 21-bit Hubbard QPE root dependency graph."""

from importlib import import_module as _optional_import

from tests._reference_dependencies import unavailable_reference as _missing_reference

try:
    _optional_import("numpy")
except ModuleNotFoundError as _dependency_error:
    _missing_reference(_dependency_error)


import pytest

from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.compiler.registers.component_power import binary_power_program
from flagquantum.compiler.registers.phase.qubitization_phase_estimation_component import (
    qubitization_phase_estimation_program,
)
from flagquantum.compiler.registers.phase.textbook_qft_component import (
    textbook_qft_program,
)
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.core.ir.program import verify_program_record
from flagquantum.core.ir.program.register_types import quantum_bit_type
from flagquantum.core.ir.program.registers import Register
from flagquantum.core.ir.program.signatures import Signature
from flagquantum.ecosystem._hubbard_walk_component_library import (
    capture_hubbard_walk_context,
)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


def test_actual_large_hubbard_root_has_complete_21_bit_forward_dependencies() -> None:
    from qualtran.bloqs.phase_estimation.qubitization_qpe import (
        _qubitization_qpe_hubbard_model_large,
    )

    from flagquantum.algorithms.primitives.luis_perina_state import (
        luis_perina_state_program,
    )

    source = _qubitization_qpe_hubbard_model_large.make()
    assert source.m_bits == 21
    context = capture_hubbard_walk_context(source.walk, retain_signal_junk=True)
    ordinary_pair = context.pair()
    controlled_pair = context.pair(controlled=True)
    assert context.positive_reflection_pair is not None
    positive = context.positive_reflection_pair[0]
    registers = positive.functions[0].registers
    assert registers is not None

    flip = bit_gate_function(
        "open_control_x",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("x", (0,)),)),
    )
    builder = ComponentProgramBuilder(Signature(registers), (flip,))
    state = dict(builder.inputs)
    state["control"] = builder.call_dict(flip.name, {"q": state["control"]})["q"]
    state = builder.call_program(positive, state)
    state["control"] = builder.call_dict(flip.name, {"q": state["control"]})["q"]
    reflection = builder.finalize(state)

    powers = tuple(binary_power_program(ordinary_pair[0], i) for i in range(1, 21))
    root = qubitization_phase_estimation_program(
        luis_perina_state_program(21),
        controlled_pair[0],
        reflection,
        powers,
        textbook_qft_program(21, adjoint=True),
        tuple(context.signature),
    )

    assert verify_program_record(root) == ()
    assert len(root.functions) == 18_867
    assert len(powers) == 20
    entry = root.functions[0]
    assert entry.registers is not None
    assert tuple(register.name for register in entry.registers)[0] == "qpe_reg"
    assert entry.registers[-1] == tuple(context.signature)[-1]
