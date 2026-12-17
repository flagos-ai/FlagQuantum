"""One appended operation has three views sharing instruction origins."""

from dataclasses import replace

import pytest

from examples.circuits.controlled_select_levels import op
from flagquantum import Circuit
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.drawer import draw_latex

pytestmark = pytest.mark.unit


def test_three_levels_share_one_ir() -> None:
    circuit = Circuit(12).append(op)
    before = circuit.to_ir().to_json()
    component = circuit.draw(format="latex", level="component").source
    assert "% fq-call 0 ControlledSelect 0 148" in component
    assert component.count("% fq-call") == 1
    register = circuit.draw(format="latex", level="register").source
    assert register.count("% fq-call") == 4
    assert "% fq-call 0 MajoranaX 75 148" in register
    assert register == draw_latex(CircuitIR.from_json(before), level="register").source
    primitive = circuit.draw(
        format="latex", level="primitive", gates_per_panel=38
    ).source
    assert primitive == circuit.draw(format="latex", gates_per_panel=38).source
    assert primitive.count(r"\begin{tikzpicture}") == 4
    assert primitive.count(r"\draw[doublewire]") == 12
    assert circuit.to_ir().to_json() == before


def test_repeated_calls_retain_global_indices_and_port_mapping() -> None:
    block = Circuit(12).append(op)
    circuit = Circuit(12).compose(block, qubits=tuple(reversed(range(12)))).append(op)
    source = circuit.draw(format="latex", level="register").source
    assert "control [11]" in source and "target [6,5,4,3]" in source
    assert "gate-1-223 " in source
    assert "gate-0-75 " in source


def test_missing_partial_or_stale_calls_do_not_hide_instructions() -> None:
    circuit = Circuit(12)
    with pytest.raises(ValueError, match="No recorded"):
        circuit.draw(format="latex", level="component")
    ir = circuit.append(op).to_ir()
    changed = replace(
        ir,
        instructions=(
            *ir.instructions[:73],
            Instruction("x", (0,)),
            *ir.instructions[74:],
        ),
    )
    with pytest.raises(ValueError, match="origin"):
        draw_latex(changed, level="register")
    with pytest.raises(ValueError, match="Unrecorded"):
        circuit.h(1).draw(format="latex", level="component")
