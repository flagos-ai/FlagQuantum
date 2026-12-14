"""Classical feedback and qubit reuse in paper circuit drawings."""

import re

import pytest

from flagquantum.drawer.circuits.paper_drawer import draw_paper_circuit
from flagquantum.dynamic import DynamicCircuit

pytestmark = pytest.mark.unit


def _reused_qubit() -> DynamicCircuit:
    circuit = DynamicCircuit(2)
    for _ in range(2):
        circuit.measure(0, classical_bit=0)
        circuit.conditional("z", 1, classical_bit=0)
        circuit.reset(0).cx(0, 1)
    return circuit


def test_each_measurement_ends_at_its_own_reset() -> None:
    source = _reused_qubit().draw(format="latex", inputs={0: "a"}).source
    positions = dict(re.findall(r"% fq-source gate-0-(\d+) (\S+) ", source))
    for step in (0, 4):
        start, feedback, reset, quantum = (
            positions[str(i)] for i in range(step, step + 4)
        )
        assert rf"\draw[doublewire] ({start},0) -- ({reset},0);" in source
        assert rf"\draw[doublewire] ({feedback},0) -- ({feedback},1);" in source
        assert rf"\draw ({quantum},0) -- ({quantum},1);" in source
        assert source.count(f"% fq-source classical-0-{step + 1} ") == 3
    assert rf"\draw ({positions['2']},0) -- ({positions['4']},0);" in source


def test_saved_bit_survives_reset_without_relabeling_quantum_control() -> None:
    circuit = DynamicCircuit(2).measure(0, classical_bit=0).reset(0)
    circuit.cx(0, 1).conditional("z", 1, classical_bit=0)
    source = circuit.draw(format="latex", inputs={0: "a"}).source
    assert "classical-0-2 " not in source
    # Only the control and vertical link belong to the saved bit.
    assert source.count("classical-0-3 ") == 2


def test_paper_plot_restores_quantum_lines_after_reset() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    figure = draw_paper_circuit(_reused_qubit())
    try:
        lines = [tuple(line.get_xdata()) for line in figure.axes[0].lines]
        for step in (1, 5):
            assert lines.count((step, step + 2)) == 2
            assert (step + 3, step + 3) in lines
        assert (3, 5) in lines
    finally:
        plt.close(figure)
