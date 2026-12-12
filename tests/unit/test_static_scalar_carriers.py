"""Explicit SDK carriers preserve complete complex scalar operators."""

import pytest
import torch

from examples.algorithms.binary_field_arithmetic import FieldOperation
from flagquantum import Circuit
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.ecosystem.cirq import from_cirq, to_cirq
from flagquantum.ecosystem.pennylane import from_pennylane, to_pennylane
from tests._reference_dependencies import unavailable_reference

try:
    import cirq
    import numpy as np
    import pennylane as qml
except ModuleNotFoundError as error:
    unavailable_reference(error)

pytestmark = [pytest.mark.unit, pytest.mark.ftqc_reference]


@pytest.mark.parametrize("angle", (0.0, 0.37, -1.7, np.pi / 2))
@pytest.mark.parametrize("sdk", ("cirq", "pennylane"))
def test_scalar_phase_sign_and_complete_entangled_round_trip(
    angle: float, sdk: str
) -> None:
    if sdk == "cirq":
        wires = (cirq.NamedQubit("b"), cirq.NamedQubit("a"))
        source = cirq.FrozenCircuit(cirq.global_phase_operation(np.exp(1j * angle)))
        ir = from_cirq(source, qubit_order=wires)
        expected = np.exp(1j * angle)
        exported = to_cirq(
            CircuitIR(
                2, (*ir.instructions, Instruction("i", (0,)), Instruction("i", (1,)))
            )
        )
        operator = exported.unitary(qubit_order=cirq.LineQubit.range(2))
    else:
        source = qml.tape.QuantumScript([qml.GlobalPhase(angle)])
        ir = from_pennylane(source, qubit_order=("b", "a"))
        expected = np.exp(-1j * angle)
        operator = qml.matrix(
            to_pennylane(
                CircuitIR(
                    2,
                    (*ir.instructions, Instruction("i", (0,)), Instruction("i", (1,))),
                )
            ),
            wire_order=[0, 1],
        )
    assert ir.n_wires == 2
    assert len(ir.instructions) == (0 if angle == 0 else 4)
    assert CircuitIR.from_json(ir.to_json()).to_json() == ir.to_json()
    np.testing.assert_allclose(operator, expected * np.eye(4), atol=1e-12, rtol=0)
    state = torch.tensor([1, 2j, -3j, 4], dtype=torch.complex128)
    state /= state.norm()
    actual = (
        Circuit(2, inputs=state, dtype=torch.complex128)
        .append(FieldOperation(2, ir.instructions))
        .state()
        .flatten()
    )
    torch.testing.assert_close(actual, state * expected, atol=1e-12, rtol=0)


def test_declared_mapping_and_invalid_carriers() -> None:
    a, b = cirq.LineQubit.range(2)
    source = cirq.Circuit(cirq.X(a))
    assert from_cirq(source, qubit_order=(b, a)).instructions[0].wires == (1,)
    script = qml.tape.QuantumScript([qml.PauliX("a")])
    assert from_pennylane(script, qubit_order=("b", "a")).instructions[0].wires == (1,)
    for order in ((), (a, a), (b,), (cirq.LineQid(0, dimension=3),)):
        with pytest.raises(ValueError):
            from_cirq(source, qubit_order=order)
    for labels in ((), ("a", "a"), ("b",)):
        with pytest.raises(ValueError):
            from_pennylane(script, qubit_order=labels)
    with pytest.raises(ValueError):
        from_cirq(cirq.Circuit(cirq.global_phase_operation(1j)))
    with pytest.raises(ValueError):
        from_pennylane(qml.tape.QuantumScript([qml.GlobalPhase(0.5)]))
