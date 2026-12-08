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
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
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
