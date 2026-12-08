"""Check graph-free local admission against ordinary Program IR verification."""

from dataclasses import replace

import pytest

from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.dynamic import DynamicCircuit
from flagquantum.runtime.dynamic import deployment

pytestmark = pytest.mark.unit


def _feedback() -> CircuitIR:
    circuit = DynamicCircuit(3)
    circuit.ry(0, theta=0.5)
    circuit.measure(0, classical_bit=0)
    circuit.measure(1, classical_bit=1)
    circuit.conditional("cx", (0, 2), any_of=({0: 1}, {1: 0}))
    circuit.reset(0)
    circuit.measure(0, classical_bit=0)
    source = circuit.to_ir()
    assignment = Instruction(
        "classical_xor",
        (),
        {"sources": (0, 1)},
        metadata={"is_dynamic": True, "classical_bit": 1, "conditions": ((0, 1),)},
    )
    return replace(source, instructions=(*source.instructions, assignment))


def test_local_feedback_admission_uses_classical_definition_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _feedback()
    assert deployment._circuit_program_ir_blockers(source) == ()

    def materializing_graph(program: CircuitIR) -> None:
        pytest.fail("locally proved admission materialized a Program IR graph")

    monkeypatch.setattr(deployment, "_roundtrip_circuit_program", materializing_graph)
    assert (
        deployment._circuit_program_ir_blockers(source, admit_straight_line=True) == ()
    )


def test_canonical_local_feedback_does_not_serialize_the_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _feedback()

    def serializing_circuit(_program: CircuitIR) -> None:
        pytest.fail("canonical feedback serialized a circuit just to prove admission")

    monkeypatch.setattr(CircuitIR, "to_dict", serializing_circuit)
    assert (
        deployment._circuit_program_ir_blockers(source, admit_straight_line=True) == ()
    )


@pytest.mark.parametrize(
    "invalid", ("undefined_bit", "duplicate_wire", "noncanonical_payload")
)
def test_local_feedback_admission_preserves_fallback_blockers(invalid: str) -> None:
    source = _feedback()
    if invalid == "undefined_bit":
        instruction = Instruction("x", (0,), metadata={"conditions": ((50, 1),)})
        source = replace(source, instructions=(*source.instructions, instruction))
    elif invalid == "duplicate_wire":
        instruction = Instruction("cx", (0, 2))
        object.__setattr__(instruction, "wires", (0, 0))
        source = replace(source, instructions=(*source.instructions, instruction))
    else:
        source = replace(source, metadata={"$complex": (1, 2)})
    ordinary = deployment._circuit_program_ir_blockers(source)
    assert ordinary
    assert (
        deployment._circuit_program_ir_blockers(source, admit_straight_line=True)
        == ordinary
    )


@pytest.mark.parametrize("extra", ([1, 2], {"$complex": (1, 2)}))
def test_instruction_literal_normalization_uses_existing_roundtrip(
    extra: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _feedback()
    instruction = source.instructions[0]
    params = dict(instruction.params, extra=extra)
    source = replace(
        source,
        instructions=(replace(instruction, params=params), *source.instructions[1:]),
    )
    previous = deployment._circuit_program_ir_blockers(source)
    ordinary = CircuitIR.to_dict
    serialized = []

    def serialize(program: CircuitIR) -> dict[str, object]:
        serialized.append(program)
        return ordinary(program)

    monkeypatch.setattr(CircuitIR, "to_dict", serialize)
    assert (
        deployment._circuit_program_ir_blockers(source, admit_straight_line=True)
        == previous
    )
    assert serialized
