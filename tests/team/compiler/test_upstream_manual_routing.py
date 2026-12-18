"""Verify the upstream operand planner through FlagQuantum routing and emission."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import compile, pipeline
from flagquantum.compiler.construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
)
from flagquantum.compiler.lowering.schedule_legalization import schedule_layers
from flagquantum.compiler.topology import (
    routing_emission,
    routing_strategy,
    upstream_sabre,
)
from flagquantum.compiler.topology.coupling import CouplingMap
from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap
from flagquantum.compiler.topology.upstream_sabre import (
    _plan_upstream_sabre_candidate,
    _plan_upstream_static_sabre,
)
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.runtime.options import ExecutionOptions

pytestmark = pytest.mark.unit


def _require_sabre_backend() -> None:
    from flagquantum.compiler.topology._pipeline_selection import _has_upstream_compiler

    if not _has_upstream_compiler():
        pytest.importorskip("flagquantum.compiler._rust")


@pytest.mark.parametrize("strategy", ["sabre", "sabre_layout", "auto"])
@pytest.mark.parametrize("ordered", [False, True])
def test_upstream_manual_routing_preserves_ir_and_pass_boundary(
    monkeypatch: pytest.MonkeyPatch, strategy: str, ordered: bool
) -> None:
    _require_sabre_backend()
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
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    observed = []

    def inspect(program: CircuitIR) -> CircuitIR:
        observed.append("routing" in program.metadata)
        return program

    with (
        patch.object(
            upstream_sabre,
            "_plan_upstream_sabre_candidate",
            wraps=_plan_upstream_sabre_candidate,
        ) as planner,
        patch.object(
            pipeline,
            (
                "_optimize_to_fixed_point"
                if pipeline._has_upstream_compiler()
                else "_optimize_lowered_native"
            ),
            side_effect=AssertionError("unexpected optimizer backend"),
        ),
    ):
        compiled = compile(
            source,
            coupling_map=topology,
            routing_strategy=strategy,
            passes={"example.inspect": inspect},
        )
    assert planner.call_count == 1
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


def test_post_routing_native_synthesis_keeps_predicates_and_swap_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    source = CircuitIR(
        4,
        (
            Instruction("h", (0,)),
            measurement_instruction(0, classical_bit=0),
            Instruction("x", (3,)),
            conditional_instruction("cx", (3, 0), conditions={0: 1}),
        ),
        dtype="complex128",
    )

    def add_after_routing(program: CircuitIR) -> CircuitIR:
        if "routing" not in program.metadata or program.metadata.get("added_pair"):
            return program
        # Use the guarded gate's actual placement and branch anchor. Inserting
        # an identity here makes the second optimizer observable independently
        # from the logical optimizer.
        instructions = []
        for op in program:
            instructions.append(op)
            if op.name == "cx":
                x = replace(op, name="x", wires=(op.wires[1],))
                instructions.extend((x, x))
        return replace(
            program,
            instructions=tuple(instructions),
            metadata={**program.metadata, "added_pair": True},
        )

    topology = CouplingMap.line(4)
    direct = compile(source, coupling_map=topology, routing_strategy="sabre")
    actual = compile(
        source,
        coupling_map=topology,
        routing_strategy="sabre",
        passes={"example.identity": add_after_routing},
    )
    assert actual.metadata["added_pair"]
    assert [op.name for op in actual] == [op.name for op in direct]
    swaps = [op for op in direct if "routing_phase" in op.metadata]
    assert swaps
    assert [op for op in actual if "routing_phase" in op.metadata] == swaps
    options = ExecutionOptions(seed=19)
    expected = fq.run(source, options=options, shots=64)
    result = fq.run(CircuitIR.from_json(actual.to_json()), options=options, shots=64)
    assert torch.equal(result.samples, expected.samples)


def test_native_layout_keeps_an_adjacent_reversed_gate_on_the_initial_wires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_sabre_backend()
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    topology = DirectedCouplingMap(2, ((0, 1),))
    source = fq.Circuit(2, dtype=torch.complex128).h(1).cx(1, 0).to_ir()
    estimate = routing_strategy.estimate_routing_cost(
        source, topology, strategy="sabre_layout"
    )
    compiled = compile(
        source, coupling_map=topology, routing_strategy="sabre_layout", optimize=False
    )
    evidence = compiled.metadata["routing"]

    assert evidence["initial_logical_to_physical"] == (0, 1)
    assert evidence["direction_swap_count"] == estimate.direction_swap_count == 1
    assert evidence["inserted_swap_count"] == estimate.planned_inserted_swap_count == 2
    assert [(op.name, op.wires) for op in compiled] == [
        ("h", (1,)),
        ("swap", (1, 0)),
        ("cx", (0, 1)),
        ("swap", (1, 0)),
    ]
    torch.testing.assert_close(
        fq.run(compiled).statevector(), fq.run(source).statevector()
    )


def test_reverse_native_route_preserves_all_input_basis_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_sabre_backend()
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    topology = CouplingMap.line(4)
    source = CircuitIR(
        4,
        (
            Instruction("cx", (2, 0)),
            Instruction("cx", (1, 2)),
            Instruction("h", (1,)),
            Instruction("cx", (0, 2)),
            Instruction("cx", (1, 0)),
            Instruction("cx", (0, 2)),
            Instruction("h", (3,)),
            Instruction("h", (3,)),
            Instruction("h", (2,)),
            Instruction("cx", (2, 1)),
        ),
        dtype="complex128",
    )
    compiled = compile(
        source, coupling_map=topology, routing_strategy="sabre", optimize=False
    )
    routing = compiled.metadata["routing"]
    assert routing["initial_logical_to_physical"] == (0, 1, 2, 3)
    assert routing["final_logical_to_physical"] == (0, 1, 2, 3)
    assert routing["planned_inserted_swap_count"] == 4
    assert compiled.instructions[0].metadata["routing_phase"] == "forward"
    assert len(schedule_layers(compiled)) == 10
    for basis in range(1 << source.n_wires):
        preparation = tuple(
            Instruction("x", (wire,))
            for wire in range(source.n_wires)
            if basis & (1 << wire)
        )
        expected = fq.run(
            replace(source, instructions=preparation + source.instructions)
        ).statevector()
        actual = fq.run(
            replace(compiled, instructions=preparation + compiled.instructions)
        ).statevector()
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


def test_native_trial_tie_is_decided_by_actual_output_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("flagquantum.compiler._native_compiler")
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    topology = CouplingMap(4, ((0, 1), (0, 3), (1, 2), (2, 3)))
    source = fq.Circuit(4, dtype=torch.complex128).cz(2, 0).cx(0, 3).cz(1, 0).to_ir()
    upstream = _plan_upstream_static_sabre(source, topology, (0, 1, 2, 3))
    assert upstream is not None
    assert len(upstream.swaps) == 2
    assert len(upstream_sabre.plan_restore_swaps(upstream, topology)) == 2

    estimate = routing_strategy.estimate_routing_cost(
        source, topology, strategy="sabre"
    )
    compiled = compile(
        source, coupling_map=topology, routing_strategy="sabre", optimize=False
    )

    assert estimate.planned_inserted_swap_count == 2
    routing = compiled.metadata["routing"]
    assert routing["inserted_swap_count"] == 2
    assert routing["pre_restore_logical_to_physical"] == (0, 1, 2, 3)
    assert all(op.metadata.get("routing_phase") != "final_restore" for op in compiled)
    for wire in range(4):
        prepared = Instruction("x", (wire,))
        expected = fq.run(
            replace(source, instructions=(prepared, *source.instructions))
        ).statevector()
        actual = fq.run(
            replace(compiled, instructions=(prepared, *compiled.instructions))
        ).statevector()
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "strategy, topology, interactions, expected",
    [
        (
            "sabre",
            CouplingMap.line(4),
            (
                (2, 1),
                (1, 2),
                (1, 2),
                (1, 0),
                (1, 0),
                (0, 2),
                (1, 2),
                (2, 0),
                (3, 0),
                (0, 1),
            ),
            4,
        ),
        (
            "sabre_layout",
            CouplingMap.grid(2, 4),
            (
                (2, 4),
                (1, 2),
                (1, 3),
                (7, 3),
                (6, 7),
                (3, 0),
                (7, 0),
                (6, 3),
                (0, 5),
                (7, 2),
            ),
            5,
        ),
    ],
)
def test_native_refinement_preserves_fixed_output_and_terminal_restore(
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    topology: CouplingMap,
    interactions: tuple[tuple[int, int], ...],
    expected: int,
) -> None:
    _require_sabre_backend()
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    width = topology.n_qubits
    identity = tuple(range(width))
    source = CircuitIR(
        width,
        tuple(Instruction("cx", pair) for pair in interactions),
        dtype="complex128",
    )
    estimate = routing_strategy.estimate_routing_cost(
        source, topology, strategy=strategy
    )
    routed = compile(
        source, coupling_map=topology, routing_strategy=strategy, optimize=False
    )
    routing = routed.metadata["routing"]
    assert (
        routing["inserted_swap_count"]
        == estimate.planned_inserted_swap_count
        == expected
    )
    assert routing["final_logical_to_physical"] == identity
    initial = routing["initial_logical_to_physical"]
    assert (initial == identity) == (strategy == "sabre")
    assert routed.instructions[-1].metadata["routing_phase"] == "final_restore"
    assert all(topology.has_edge(*op.wires) for op in routed)
    for wire in identity:
        original = Instruction("x", (wire,))
        placed = Instruction("x", (initial[wire],))
        torch.testing.assert_close(
            fq.run(
                replace(routed, instructions=(placed, *routed.instructions))
            ).statevector(),
            fq.run(
                replace(source, instructions=(original, *source.instructions))
            ).statevector(),
        )


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("strategy", ["sabre", "sabre_layout"])
def test_native_sabre_keeps_barrier_dependencies_without_routing_the_barrier(
    monkeypatch: pytest.MonkeyPatch, ordered: bool, strategy: str
) -> None:
    _require_sabre_backend()
    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "sabre")
    edges = ((0, 1), (1, 2), (2, 3))
    topology = DirectedCouplingMap(4, edges) if ordered else CouplingMap(4, edges)
    source = CircuitIR(
        4,
        (
            Instruction("h", (0,)),
            Instruction("barrier", (0, 3), metadata={"is_dynamic": True}),
            Instruction("cx", (0, 3)),
            Instruction("barrier", (0, 1, 2, 3), metadata={"is_dynamic": True}),
            Instruction("x", (2,)),
            Instruction("cx", (2, 0)),
        ),
        dtype="complex128",
    )
    with patch.object(
        upstream_sabre,
        "_plan_upstream_sabre_candidate",
        wraps=_plan_upstream_sabre_candidate,
    ) as planner:
        compiled = compile(
            source, coupling_map=topology, routing_strategy=strategy, optimize=False
        )
    assert planner.call_count == 1
    model = routing_strategy._topology_cost_model(topology, source.n_wires, "test")
    assert _plan_upstream_sabre_candidate(source, model, strategy) is not None
    placed = tuple(op for op in compiled if "routing_phase" not in op.metadata)
    assert tuple(op.metadata["source_instruction_index"] for op in placed) == tuple(
        range(6)
    )
    assert [op.metadata["logical_wires"] for op in placed if op.name == "barrier"] == [
        (0, 3),
        (0, 1, 2, 3),
    ]
    assert all(op.metadata.get("routed_from") != "barrier" for op in compiled)
    assert all(topology.has_edge(*op.wires) for op in placed if op.name == "cx")

    def no_barriers(ir: CircuitIR) -> CircuitIR:
        return replace(ir, instructions=tuple(op for op in ir if op.name != "barrier"))

    torch.testing.assert_close(
        fq.run(no_barriers(compiled)).statevector(),
        fq.run(no_barriers(source)).statevector(),
    )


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
    pytest.importorskip("flagquantum.compiler._native_compiler")
    coupling = CouplingMap(4, ((0, 1), (2, 3)))
    source = fq.Circuit(4).cx(0, 3).to_ir()
    assert _plan_upstream_static_sabre(source, coupling, None) is None
    from flagquantum.compiler._native_compiler import PreparedTarget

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

    pytest.importorskip("flagquantum.compiler._native_compiler")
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
