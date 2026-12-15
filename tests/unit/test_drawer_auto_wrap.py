"""Continuation panels preserve IR order, readout and feedback provenance."""

import re

import pytest

import flagquantum as fq
from flagquantum.core.ir import CircuitIR, Instruction, MeasurementNode, ObservableNode
from flagquantum.drawer import draw_latex
from flagquantum.drawer.registers.register_tex import RegisterLayout
from flagquantum.dynamic import DynamicCircuit

pytestmark = pytest.mark.unit


def test_static_panels_keep_terminal_annotations_only_once() -> None:
    ir = CircuitIR(
        2,
        (Instruction("h", (0,)), Instruction("cx", (0, 1)), Instruction("z", (1,))),
        observables=(ObservableNode("z", (0,), coefficient=0.5),),
        measurements=(MeasurementNode("probabilities", (0, 1), shots=512),),
    )
    before = ir.to_dict()
    source = draw_latex(ir, gates_per_panel=2, standalone=False).source
    assert source == draw_latex(before, gates_per_panel=2, standalone=False).source
    assert ir.to_dict() == before
    assert "documentclass" not in source
    first, last = source.split(r"\\[3mm]")
    assert "h q[0];" in first and "cnot q[1] | q[0];" in first
    assert "z q[1];" in last
    for label in ("Observable:", "Readout:"):
        assert source.count(label) == 1 and label in last


def test_feedback_moves_with_measurement_and_reset() -> None:
    circuit = DynamicCircuit(2).h(0).x(1)
    for _ in range(2):
        circuit.measure(0, classical_bit=0).conditional("z", 1, classical_bit=0)
        circuit.reset(0)
    source = circuit.draw(
        format="latex", gates_per_panel=3, inputs={0: "anc"}, outputs={1: "out"}
    ).source
    rows = source.split(r"\\[3mm]")
    assert len(rows) == 3
    assert source.count("{anc}") == 3 and source.count("{out}") == 1
    for panel, step in ((1, 3), (2, 6)):
        assert rows[panel].count(f"% fq-source classical-{panel}-{step} ") == 3
        assert rows[panel].count(r"\draw[doublewire]") == 2
    assert re.findall(r"% fq-source gate-\d+-(\d+) ", source) == list(
        map(str, range(8))
    )


def test_long_feedback_group_stays_intact_even_after_reset() -> None:
    circuit = DynamicCircuit(2).measure(0, classical_bit=0).reset(0)
    circuit.h(0).conditional("x", 1, classical_bit=0).z(1)
    source = circuit.draw(format="latex", gates_per_panel=2).source
    first, last = source.split(r"\\[3mm]")
    assert "classical-0-3 " in first and "gate-1-4 " in last


def test_no_wrap_preserves_source() -> None:
    for circuit in (fq.Circuit(1), fq.Circuit(1).h(0), DynamicCircuit(1).measure(0)):
        assert (
            draw_latex(circuit, gates_per_panel=1).source == draw_latex(circuit).source
        )


def test_reject_bad_limits_and_explicit_geometry() -> None:
    circuit = fq.Circuit(1).h(0)
    with pytest.raises(ValueError, match="gates_per_panel"):
        draw_latex(circuit, gates_per_panel=0)
    with pytest.raises(TypeError, match="gates_per_panel"):
        draw_latex(circuit, gates_per_panel=True)
    with pytest.raises(ValueError, match="layout"):
        draw_latex(circuit, gates_per_panel=1, layout=RegisterLayout((3,), {}, {}))


def test_overlapping_feedback_intervals_move_as_one_group() -> None:
    circuit = DynamicCircuit(3).h(2)
    circuit.measure(0, classical_bit=0).measure(1, classical_bit=1)
    circuit.conditional("z", 2, classical_bit=0)
    circuit.conditional("x", 2, classical_bit=1)
    source = circuit.draw(format="latex", gates_per_panel=4).source
    first, last = source.split(r"\\[3mm]")
    assert "gate-0-0 " in first and "gate-0-1 " not in first
    assert "gate-1-1 " in last and "gate-1-2 " in last
    assert "classical-1-3 " in last and "classical-1-4 " in last
