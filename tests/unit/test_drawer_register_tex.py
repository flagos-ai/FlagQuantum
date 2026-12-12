"""Register layout geometry and source anchors through the drawing entry point."""

import pytest
import torch

import flagquantum as fq
from flagquantum.drawer.registers.register_tex import GateSymbol, RegisterLayout

pytestmark = pytest.mark.unit


def test_register_port_and_group_share_circuit_coordinates() -> None:
    circuit = fq.Circuit(4).any(0, 1, 2, 3, name="select", matrix=torch.eye(16))
    layout = RegisterLayout(
        (8,),
        {"select": GateSymbol("SELECT", (1,), ports=("Address",))},
        {0: "Control", 1: "Index", 2: "System"},
        buses=(2,),
        grouped_qubits=((2, 3),),
        bus_labels={2: "$N$"},
        gap_before=(2, 3),
    )
    source = circuit.draw(format="latex", layout=layout).source
    assert r"\node[box] at (8,-4.5) {Address};" in source
    assert r"\node[box,minimum height=2.9mm] at (8,-12.0) {SELECT};" in source
    assert r"at (3.35,-11.0) {$N$};" in source
    assert "% fq-source gate-0-0 8 -4.5 5 3.5" in source
    assert "% fq-source gate-0-0 8 -12 3.9 2.8" in source


@pytest.mark.parametrize("groups", [((0, 1), (1, 2)), ((0, 3),), ((0,),)])
def test_invalid_register_group_is_rejected(
    groups: tuple[tuple[int, ...], ...],
) -> None:
    circuit = fq.Circuit(3).h(0)
    layout = RegisterLayout((8,), {"h": GateSymbol("H")}, {}, grouped_qubits=groups)
    with pytest.raises(ValueError, match="[Gg]rouped register"):
        circuit.draw(format="latex", layout=layout)
