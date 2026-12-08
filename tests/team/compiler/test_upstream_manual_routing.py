"""Verify the upstream operand planner through FlagQuantum routing and emission."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import compile
from flagquantum.compiler.topology import routing_emission, routing_strategy
from flagquantum.compiler.topology.coupling import CouplingMap
from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap
from flagquantum.compiler.topology.upstream_sabre import (
    _plan_upstream_sabre_candidate,
    _plan_upstream_static_sabre,
)
from flagquantum.core.ir import CircuitIR, Instruction

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("strategy", ["sabre", "sabre_layout", "auto"])
@pytest.mark.parametrize("ordered", [False, True])
def test_upstream_manual_routing_preserves_ir_and_pass_boundary(
    monkeypatch: pytest.MonkeyPatch, strategy: str, ordered: bool
) -> None:
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    topology = (
        DirectedCouplingMap(4, ((0, 1), (2, 1), (2, 3)))
        if ordered
        else CouplingMap.line(4)
    )
    source = (
        fq.Circuit(4, dtype=torch.complex128)
        .h(0)
        .cx(0, 3)
        .swap(1, 3)
        .ry(2, 0.37)
        .cz(2, 0)
        .to_ir()
    )
    planned = []

    def choose(program, model, requested, **_options):
        plan = _plan_upstream_sabre_candidate(program, model, requested)
        assert plan is not None
        planned.append(requested)
        return plan

    observed = []

    def inspect(program: CircuitIR) -> CircuitIR:
        observed.append("routing" in program.metadata)
        return program

    monkeypatch.setattr(routing_strategy, "_plan_sabre_candidate", choose)
    monkeypatch.setattr(routing_emission, "_plan_sabre_candidate", choose)
    compiled = compile(
        source,
        coupling_map=topology,
        routing_strategy=strategy,
        passes={"example.inspect": inspect},
    )
    assert planned
    assert False in observed and True in observed
    routing = compiled.metadata["routing"]
    if strategy == "auto":
        selection = compiled.metadata["routing_strategy_selection"]
        assert selection["selected_strategy"] == routing["strategy"]
        assert (
            selection["candidates"][routing["strategy"]]["planned_inserted_swap_count"]
            == routing["planned_inserted_swap_count"]
        )
    assert routing["mapping_restored"] and routing["final_logical_to_physical"] == (
        0,
        1,
        2,
        3,
    )
    for op in compiled:
        if op.name == "cx":
            assert topology.has_edge(*op.wires)
    for wire in range(source.n_wires):
        placement = routing["initial_logical_to_physical"]
        original = Instruction("x", (wire,))
        placed = Instruction("x", (placement[wire],))
        expected = fq.run(
            replace(source, instructions=(original, *source.instructions))
        ).statevector()
        actual = fq.run(
            replace(compiled, instructions=(placed, *compiled.instructions))
        ).statevector()
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


def test_static_operand_planner_defers_classical_control() -> None:
    from flagquantum.compiler.construction.dynamic import (
        conditional_instruction,
        measurement_instruction,
    )

    source = CircuitIR(
        3,
        (
            measurement_instruction(0, classical_bit=0),
            conditional_instruction("cx", (0, 2), classical_bit=0),
        ),
    )
    assert _plan_upstream_static_sabre(source, CouplingMap.line(3), (0, 1, 2)) is None


def test_manual_layout_search_rejects_disconnected_graph_before_native_search() -> None:
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    coupling = CouplingMap(4, ((0, 1), (2, 3)))
    source = fq.Circuit(4).cx(0, 3).to_ir()
    assert _plan_upstream_static_sabre(source, coupling, None) is None
    from flagquantum.compiler._upstream_compiler import PreparedTarget

    target = PreparedTarget(4, ((0, 1), (1, 0), (2, 3), (3, 2)), ("cx",))
    with pytest.raises(ValueError, match="requires a connected topology"):
        target.route_static_plan([(0, 3)], 19)


def test_native_restore_cost_and_emission_use_the_same_shortest_swap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.topology.layout_restore import restore_swaps
    from flagquantum.compiler.topology.upstream_sabre import (
        _plan_prepared_static_sabre,
        _prepare_static_sabre,
    )

    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    topology = CouplingMap(4, ((0, 1), (0, 3), (1, 2), (2, 3)))
    source = fq.Circuit(4, dtype=torch.complex128).h(2).to_ir()
    layout = (0, 1, 3, 2)
    assert len(restore_swaps(layout, topology)) == 5
    prepared = _prepare_static_sabre(source, topology)
    assert prepared is not None
    target, _ = prepared
    assert target.restore_static_layout(layout, 1) is None

    def choose(program, model, strategy, **_options):
        assert program.instructions == source.instructions
        assert strategy == "sabre_layout"
        return _plan_prepared_static_sabre(
            *prepared, layout, restore_on=model.weak_coupling
        )

    monkeypatch.setattr(routing_strategy, "_plan_sabre_candidate", choose)
    monkeypatch.setattr(routing_emission, "_plan_sabre_candidate", choose)
    estimate = routing_strategy.estimate_routing_cost(
        source, topology, strategy="sabre_layout"
    )
    compiled = compile(
        source, coupling_map=topology, routing_strategy="sabre_layout", optimize=False
    )

    assert estimate.planned_inserted_swap_count == 1
    assert compiled.metadata["routing"]["inserted_swap_count"] == 1
    assert [(op.name, op.wires) for op in compiled] == [("h", (3,)), ("swap", (2, 3))]
    assert compiled.instructions[-1].metadata["routing_phase"] == "final_restore"
    torch.testing.assert_close(
        fq.run(compiled).statevector(), fq.run(source).statevector()
    )
