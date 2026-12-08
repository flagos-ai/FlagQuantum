"""Verify calibrated manual routing through dependency-preserving feedback."""

import pytest
import torch

import flagquantum as fq
from flagquantum.compiler import CouplingMap, LinkErrorRates, compile
from flagquantum.compiler.construction.dynamic import (
    conditional_instruction,
    measurement_instruction,
)
from flagquantum.compiler.topology.routing import estimate_routing_cost
from flagquantum.core.classical.dataflow import ClassicalXor
from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.runtime.options import ExecutionOptions

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "strategy", ["restore_after_each_gate", "persistent_layout", "auto"]
)
@pytest.mark.parametrize("optimize", [False, True])
def test_calibrated_feedback_routes_both_branch_outcomes_and_prices_the_emission(
    strategy: str, optimize: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("flagquantum.compiler._upstream_compiler")
    monkeypatch.setenv("FQ_RUST_DYNAMIC_PIPELINE", "sabre")
    errors = {
        (0, 1): 0.16,
        (1, 4): 0.14,
        (0, 2): 0.002,
        (2, 3): 0.003,
        (3, 4): 0.004,
        (4, 5): 0.01,
    }
    calibrated = LinkErrorRates(CouplingMap(6, tuple(errors)), errors)
    assignment = ClassicalXor((0,), 3).instruction()
    source = CircuitIR(
        6,
        (
            Instruction("x", (0,)),
            Instruction("h", (5,)),
            measurement_instruction(5, classical_bit=0),
            assignment,
            conditional_instruction("cx", (0, 4), conditions={3: 1}),
            measurement_instruction(4, classical_bit=1),
        ),
        dtype="complex128",
    )

    compiled = compile(
        source, coupling_map=calibrated, routing_strategy=strategy, optimize=optimize
    )

    info = compiled.metadata["routing"]
    assert info["final_logical_to_physical"] == tuple(range(6))
    assert info["inserted_swap_count"] == 4
    assert info["expected_link_faults"] == pytest.approx(0.014)
    if strategy == "auto":
        selected = compiled.metadata["routing_strategy_selection"]
        winner = selected["candidates"][selected["selected_strategy"]]
        assert winner["expected_link_faults"] == info["expected_link_faults"]
        assert winner["planned_inserted_swap_count"] == info["inserted_swap_count"]
    else:
        price = estimate_routing_cost(source, calibrated, strategy=strategy)
        assert price.expected_link_faults == info["expected_link_faults"]
        assert price.planned_inserted_swap_count == info["inserted_swap_count"]
    branch = [op for op in compiled if op.metadata.get("routing_branch_anchor") == 4]
    assert [op.wires for op in branch] == [(0, 2), (2, 3), (3, 4), (2, 3), (0, 2)]
    assert all(op.metadata["conditions"] == ((3, 1),) for op in branch)
    assert compiled.instructions[3] is assignment
    options = ExecutionOptions(seed=19)
    expected = fq.run(source, options=options, shots=64)
    actual = fq.run(CircuitIR.from_json(compiled.to_json()), options=options, shots=64)
    assert torch.equal(expected.samples, actual.samples)
    assert set(actual.measurements[1].value[:, 3].tolist()) == {0, 1}
    assert torch.equal(expected.measurements[1].value, actual.measurements[1].value)
