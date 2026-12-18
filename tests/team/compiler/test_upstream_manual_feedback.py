"""Exercise the manual topology feedback route through the existing entry point."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import CouplingMap, compile, route_to_topology
from flagquantum.compiler.construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
    reset_instruction,
)
from flagquantum.core.classical.control import instruction_condition_clauses
from flagquantum.core.classical.dataflow import ClassicalXor
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.runtime.options import ExecutionOptions

pytestmark = pytest.mark.unit


def test_upstream_manual_feedback_keeps_classical_writes_and_restores_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    store = ClassicalXor((0, 1), 2).instruction()
    guarded_store = ClassicalXor((2,), 2, True).instruction()
    guarded_store = replace(
        guarded_store, metadata={**guarded_store.metadata, "conditions": ((2, 1),)}
    )
    guard = ({0: 1}, {1: 1})
    source = CircuitIR(
        6,
        (
            Instruction("h", (2,)),
            Instruction("x", (5,)),
            measurement_instruction(2, classical_bit=0),
            measurement_instruction(5, classical_bit=1),
            store,
            conditional_instruction("cx", (5, 0), any_of=guard),
            conditional_instruction("rz", (0,), any_of=guard, params={"theta": 0.27}),
            guarded_store,
            conditional_instruction("cx", (0, 5), conditions={0: 1, 2: 0}),
            reset_instruction(2),
            measurement_instruction(2, classical_bit=0),
            measurement_instruction(0, classical_bit=1),
        ),
        dtype="complex128",
    )
    coupling = CouplingMap.line(6)

    routed = route_to_topology(source, coupling, strategy="sabre")
    compiled = compile(
        source, coupling_map=coupling, routing_strategy="sabre", optimize=False
    )
    assert compiled.instructions == routed.instructions

    meta = routed.metadata["routing"]
    assert (
        meta["dynamic_boundary_mapping_policy"]
        == "branch_entry_layout_restored_at_join"
    )
    assert meta["final_logical_to_physical"] == tuple(range(6))
    branch_swaps = [
        op for op in routed if op.metadata.get("routing_phase") == "branch_forward"
    ]
    assert branch_swaps
    assert instruction_condition_clauses(branch_swaps[0])
    assert all(coupling.has_edge(*op.wires) for op in routed if len(op.wires) == 2)
    assert [op for op in routed if op.name == "classical_xor"] == [store, guarded_store]
    restored = CircuitIR.from_json(routed.to_json())
    options = ExecutionOptions(seed=19)
    expected = fq.run(source, options=options, shots=32)
    actual = fq.run(restored, options=options, shots=32)
    assert torch.equal(actual.samples, expected.samples)
    assert torch.equal(actual.measurements[1].value, expected.measurements[1].value)


def test_upstream_manual_feedback_guards_direction_repairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap

    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    coupling = DirectedCouplingMap(3, ((0, 1), (1, 2)))
    guard = {0: 1}
    source = CircuitIR(
        3,
        (
            Instruction("x", (1,)),
            Instruction("h", (2,)),
            measurement_instruction(2, classical_bit=0),
            conditional_instruction("cx", (1, 0), conditions=guard),
            measurement_instruction(0, classical_bit=1),
        ),
        dtype="complex128",
    )

    routed = compile(
        source, coupling_map=coupling, routing_strategy="sabre", optimize=False
    )

    info = routed.metadata["routing"]
    assert info["direction_swap_count"] == 1
    assert info["inserted_swap_count"] == 2
    assert info["final_logical_to_physical"] == (0, 1, 2)
    body = [op for op in routed if op.metadata.get("routing_branch_anchor") == 3]
    assert [op.name for op in body] == ["swap", "cx", "swap"]
    assert [op.metadata.get("routing_phase") for op in body] == [
        "orientation",
        None,
        "orientation_restore",
    ]
    assert coupling.has_edge(*body[1].wires)
    assert all(instruction_condition_clauses(op) == (((0, 1),),) for op in body)
    options = ExecutionOptions(seed=19)
    expected = fq.run(source, options=options, shots=64)
    actual = fq.run(CircuitIR.from_json(routed.to_json()), options=options, shots=64)
    assert torch.equal(expected.samples, actual.samples)
    assert torch.equal(expected.measurements[1].value, actual.measurements[1].value)


def test_guarded_sabre_meets_on_interior_directed_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler.topology.directed_topology import DirectedCouplingMap
    from flagquantum.compiler.topology.routing_strategy import estimate_routing_cost

    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    # Exercise the independent path even in reference-enabled builds.
    monkeypatch.setattr(
        "flagquantum.compiler.topology.upstream_feedback_sabre._upstream_sabre_target",
        lambda coupling: None,
    )
    device = DirectedCouplingMap(4, ((1, 0), (1, 2), (3, 2)))
    source = CircuitIR(
        4,
        (
            Instruction("x", (0,)),
            Instruction("h", (1,)),
            measurement_instruction(1, classical_bit=0),
            conditional_instruction("cx", (0, 3), conditions={0: 1}),
            measurement_instruction(3, classical_bit=1),
        ),
        dtype="complex128",
    )
    result = compile(
        source, coupling_map=device, routing_strategy="sabre", optimize=False
    )
    branch = [op for op in result if op.metadata.get("routing_branch_anchor") == 3]
    assert [op.wires for op in branch] == [(0, 1), (3, 2), (1, 2), (3, 2), (0, 1)]
    assert all(instruction_condition_clauses(op) == (((0, 1),),) for op in branch)
    estimate = estimate_routing_cost(source, device, strategy="sabre")
    assert estimate.planned_inserted_swap_count == 4
    assert result.metadata["routing"]["inserted_swap_count"] == 4
    assert estimate.direction_swap_count == 0
    opts = ExecutionOptions(seed=19)
    assert torch.equal(
        fq.run(source, options=opts, shots=64).samples,
        fq.run(result, options=opts, shots=64).samples,
    )


def test_fragment_optimization_does_not_admit_conditional_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.compiler import optimize
    from flagquantum.errors import ValidationError

    monkeypatch.setenv("FQ_RUST_STATIC_PIPELINE", "off")
    measurement = Instruction(
        "measure",
        (0,),
        metadata={"is_dynamic": True, "classical_bit": 0, "conditions": ((0, 1),)},
    )
    fragment = CircuitIR(1, (Instruction("z", (0,)), measurement))
    assert optimize(fragment).instructions == fragment.instructions
    with pytest.raises(ValidationError, match="conditional measure"):
        compile(fragment)
