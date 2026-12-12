"""Cover the complete locked Power test file through native owners."""

# Optional comparison dependencies must be checked before dependent imports.
import pytest

pytest.importorskip("numpy")


import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum import Circuit
from flagquantum.compiler.registers.component_builder import ComponentProgramBuilder
from flagquantum.compiler.registers.component_gate_function import bit_gate_function
from flagquantum.compiler.registers.component_power import (
    binary_power_program,
    power_word_program,
)
from flagquantum.compiler.registers.layout.register_binding import bind_register_program
from flagquantum.compiler.registers.primitives.power import register_power_ir
from flagquantum.compiler.resource_analysis.qec_gate_cost import query_qec_gate_cost
from flagquantum.compiler.resource_analysis.resource_generalization import (
    PowerCall,
    RotationCall,
)
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.core.ir.program import (
    FunctionRecord,
    ProgramRecord,
    verify_program_record,
)
from flagquantum.core.operator_schema import MAX_POWER_REPEATS
from flagquantum.core.types.register_types import (
    opaque_register_type,
    quantum_bit_type,
)
from flagquantum.core.types.registers import Register, RegisterSide
from flagquantum.core.types.signatures import Signature
from flagquantum.drawer.symbols.power_symbols import power_qubit_symbols
from flagquantum.simulation.unitary import get_unitary

pytestmark = pytest.mark.unit


@pytest.mark.ftqc_reference
def test_binary_power_large_source_schedule_and_complete_complex_operator() -> None:
    from qualtran.bloqs.basic_gates import Power, Rz

    angle = 0.00037
    child = bit_gate_function(
        "rotation",
        (Register("q", quantum_bit_type()),),
        CircuitIR(1, (Instruction("rz", (0,), {"theta": angle}),)),
    )
    original = Power(Rz(angle), 8192)
    record = binary_power_program(ProgramRecord((child,)), 13)
    assert not verify_program_record(record)
    assert len(record.functions) == 14
    assert all(
        len(function.blocks[0].operations) == 2 for function in record.functions[:-1]
    )
    bound = bind_register_program(record, ((0,),))
    source_calls = tuple(original.decompose_bloq().bloq_instances)
    assert len(source_calls) == len(bound.circuit.instructions) == 8192
    assert (
        bound.circuit.instructions
        == (Instruction("rz", (0,), {"theta": angle}),) * 8192
    )
    torch.testing.assert_close(
        get_unitary(
            Circuit(1).append(FieldOperation(1, bound.circuit.instructions)),
            dtype=torch.complex128,
        ),
        torch.as_tensor(original.tensor_contract(), dtype=torch.complex128),
        atol=3e-11,
        rtol=0,
    )
    assert not bound.events and bound.outputs == ((0,),)
    assert binary_power_program(ProgramRecord((child,)), 0) == ProgramRecord((child,))
    with pytest.raises(ValueError, match="nonnegative"):
        binary_power_program(ProgramRecord((child,)), -1)


@pytest.mark.ftqc_reference
def test_original_small_hubbard_qpe_power_closure() -> None:
    from qualtran.bloqs.phase_estimation.qubitization_qpe import (
        _qubitization_qpe_hubbard_model_small,
    )

    from flagquantum.ecosystem._hubbard_walk_component_library import (
        capture_hubbard_walk_context,
    )

    source = _qubitization_qpe_hubbard_model_small.make()
    assert source.m_bits == 14
    context = capture_hubbard_walk_context(source.walk)
    for direction in context.pair():
        largest = binary_power_program(direction, source.m_bits - 1)
        assert not verify_program_record(largest)
        assert largest.functions[0].registers == direction.functions[0].registers
        definitions = {function.name: function for function in largest.functions}

        def occurrences(
            name: str,
            remaining: int,
            definitions: dict[str, FunctionRecord] = definitions,
        ) -> int:
            if not remaining:
                return 1
            operations = definitions[name].blocks[0].operations
            assert len(operations) == 2
            assert operations[0].callee == operations[1].callee
            assert operations[0].operands == definitions[name].blocks[0].arguments
            assert operations[1].operands == operations[0].results
            assert definitions[name].blocks[0].return_values == operations[1].results
            child_name = operations[0].callee
            assert child_name is not None
            return 2 * occurrences(child_name, remaining - 1)

        assert occurrences(largest.functions[0].name, 13) == 8192


@pytest.mark.ftqc_reference
def test_power_preserves_shaped_signature_and_ten_owned_calls() -> None:
    pytest.importorskip("qualtran")
    from qualtran.bloqs.basic_gates import Power
    from qualtran.bloqs.for_testing import TestMultiRegister

    signature = Signature(
        (
            Register("xx", quantum_bit_type()),
            Register("yy", opaque_register_type(2), (2, 2)),
            Register("zz", opaque_register_type(3)),
        )
    )
    leaf = bit_gate_function(
        "x", tuple(Signature.build(q=1)), CircuitIR(1, (Instruction("x", (0,)),))
    )
    pair = bit_gate_function(
        "cx",
        tuple(Signature.build(ctrl=1, target=1)),
        CircuitIR(2, (Instruction("cx", (0, 1)),)),
    )
    builder = ComponentProgramBuilder(signature, (leaf, pair), name="child")
    outputs = dict(builder.inputs)
    outputs["xx"] = builder.call_dict("x", {"q": outputs["xx"]})["q"]
    shaped = np.asarray(outputs["yy"], dtype=object).copy()
    for index in np.ndindex(shaped.shape):
        ctrl, target = builder.split(shaped[index])
        result = builder.call_dict("cx", {"ctrl": ctrl, "target": target})
        shaped[index] = builder.join((result["ctrl"], result["target"]))
    outputs["yy"] = shaped
    record = builder.finalize(outputs)
    child = next(fn for fn in record.functions if fn.name == "child")

    source_child = TestMultiRegister()
    source = Power(source_child, 10)
    assert [(r.name, r.bitsize, r.shape) for r in signature] == [
        (r.name, r.bitsize, r.shape) for r in source.signature
    ]
    assert source.signature == source_child.signature
    original = [
        instance.bloq for instance, _, _ in source.decompose_bloq().iter_bloqnections()
    ]
    assert original == [source_child] * 10

    definitions = tuple(fn for fn in record.functions if fn.name != child.name)
    powered = power_word_program(child, 10, definitions=definitions)
    assert verify_program_record(powered) == ()
    main = next(fn for fn in powered.functions if fn.name == "main")
    assert main.registers == tuple(signature)
    block = main.blocks[0]
    assert [op.callee for op in block.operations] == [child.name] * len(original)
    previous = block.arguments
    for operation in block.operations:
        assert operation.operands == previous
        previous = operation.results
    assert block.return_values == previous

    # The original fixture's TestAtom and TestTwoBitOp tensors are X and CX.
    # The zz split and join has no physical effect.
    wires = ((11,), (9, 10), (7, 8), (5, 6), (3, 4), (0, 1, 2))
    bound = bind_register_program(powered, wires)
    assert bound.outputs == wires and not bound.events
    single_call = (
        Instruction("x", (11,)),
        *(Instruction("cx", pair) for pair in wires[1:-1]),
    )
    assert bound.circuit.instructions == single_call * 10
    directional = replace(
        child, registers=(Register("q", quantum_bit_type(), side=RegisterSide.LEFT),)
    )
    with pytest.raises(ValueError, match="THRU"):
        power_word_program(directional, 0)
    with pytest.raises(ValueError, match="positive integer"):
        power_word_program(child, -2)
    with pytest.raises(ValueError, match="exceeds"):
        power_word_program(child, MAX_POWER_REPEATS + 1)


@pytest.mark.ftqc_reference
@pytest.mark.parametrize("inner,outer", [(2, 3), (-2, -3), (2, -3)])
def test_flattened_signed_power_matches_source_exactly(inner: int, outer: int) -> None:
    pytest.importorskip("qualtran")
    from qualtran.bloqs.basic_gates import Power, Rz
    from qualtran.resource_counting import QECGatesCost, get_cost_value

    angle = 0.37
    body = CircuitIR(1, (Instruction("rz", (0,), {"theta": angle}),))
    first = register_power_ir(body, abs(inner), adjoint=inner < 0)
    nested = register_power_ir(CircuitIR(1, first), abs(outer), adjoint=outer < 0)
    flat = register_power_ir(body, abs(inner * outer), adjoint=inner * outer < 0)
    source = (Power(Rz(angle), 1) ** inner) ** outer
    assert nested == flat
    assert len(nested) == source.power
    assert [gate.params["theta"] for gate in nested] == [
        item.bloq.angle for item, _, _ in source.decompose_bloq().iter_bloqsoqs()
    ]
    circuit = Circuit(1, dtype=torch.complex128)
    circuit.append(FieldOperation(1, nested))
    torch.testing.assert_close(
        get_unitary(circuit),
        torch.as_tensor(source.tensor_contract()),
        rtol=0,
        atol=2e-12,
    )
    model = query_qec_gate_cost(
        PowerCall(RotationCall("rz", angle), abs(inner * outer))
    )
    assert model.rotation == get_cost_value(source, QECGatesCost()).rotation


@pytest.mark.ftqc_reference
def test_original_atom_and_shaped_power_labels() -> None:
    pytest.importorskip("cirq")
    pytest.importorskip("qualtran")
    import cirq
    from qualtran.bloqs.basic_gates import Power
    from qualtran.bloqs.for_testing import TestMultiRegister
    from qualtran.bloqs.for_testing.atom import TestGWRAtom
    from sympy import Symbol

    for source, labels in (
        (TestGWRAtom(), ("TestGWRAtom",)),
        (TestMultiRegister(), ("Power", *("yy",) * 8, *("zz",) * 3)),
    ):
        powered = Power(source, 4)
        info = cirq.circuit_diagram_info(powered)
        assert power_qubit_symbols(labels, 4) == tuple(info.wire_symbols)
    count = Symbol("n")
    assert power_qubit_symbols(("U", "target"), count) == ("U^n", "target^n")


def test_power_owners_import_in_fresh_process() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import flagquantum.compiler.registers.component_power; "
            "import flagquantum.simulation.classical.arithmetic.power; import flagquantum.drawer.symbols.power_symbols",
        ],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=30,
    )


@pytest.mark.ftqc_reference
@pytest.mark.parametrize("width,shape", ((1, ()), (2, (2, 2)), (0, ()), (1, (0,))))
def test_missing_child_diagram_uses_original_register_fallback(
    width: int, shape: tuple[int, ...]
) -> None:
    pytest.importorskip("cirq")
    import cirq
    from qualtran import Bloq, QAny
    from qualtran import Register as SourceRegister
    from qualtran import Signature as SourceSignature
    from qualtran.bloqs.basic_gates import Power

    def source_signature(self: object) -> object:
        return SourceSignature(
            (
                SourceRegister("word", QAny(width), shape=shape),
                SourceRegister("tail", QAny(2)),
            )
        )

    foreign_type = type(
        "UndrawnChild", (Bloq,), {"signature": property(source_signature)}
    )
    source = Power(foreign_type(), 3)
    assert cirq.circuit_diagram_info(source.bloq, default=None) is None
    expected = tuple(cirq.circuit_diagram_info(source).wire_symbols)
    registers = (
        Register("word", opaque_register_type(width), shape=shape),
        Register("tail", opaque_register_type(2)),
    )
    assert power_qubit_symbols(None, 3, registers=registers) == expected
    labels = ("custom", "")
    # A supplied child diagram takes precedence over register fallback.
    assert power_qubit_symbols(labels, 3, registers=registers) == ("custom^3", "^3")


@pytest.mark.ftqc_reference
@pytest.mark.parametrize("symbolic", (False, True))
def test_empty_and_symbolic_diagram_fallback_retains_source_failures(
    symbolic: bool,
) -> None:
    pytest.importorskip("cirq")
    import cirq
    from qualtran import Bloq, QAny
    from qualtran import Register as SourceRegister
    from qualtran import Signature as SourceSignature
    from qualtran.bloqs.basic_gates import Power
    from sympy import Symbol

    width = Symbol("n") if symbolic else 0

    def source_signature(self: object) -> object:
        return SourceSignature((SourceRegister("q", QAny(width)),))

    foreign_type = type(
        "UndrawnChild", (Bloq,), {"signature": property(source_signature)}
    )
    source = Power(foreign_type(), 2)
    error = IndexError if width == 0 else TypeError
    with pytest.raises(error):
        cirq.circuit_diagram_info(source)
    with pytest.raises(error):
        power_qubit_symbols(
            None, 2, registers=(Register("q", opaque_register_type(width)),)
        )
