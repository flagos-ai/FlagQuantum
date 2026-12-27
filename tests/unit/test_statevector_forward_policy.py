"""Placement choices depend on communication, independent of parameter values."""

import pytest

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
    select_forward_layout,
)

pytestmark = pytest.mark.unit


def test_rank_control_and_diagonal_stay_canonical():
    ir = fq.Circuit(5).rz(4, 0.7).cx(4, 1).to_ir()
    selected, order, plan = select_forward_layout(ir, merge=True)
    assert selected is ir and order == tuple(range(5)) and plan is None


def test_unused_wire_avoids_all_exchanges():
    ir = fq.Circuit(5).ry(4, 0.2).cx(0, 4).to_ir()
    selected, order, plan = select_forward_layout(ir, merge=True)
    assert order == (0, 1, 2, 4, 3)
    assert [g.wires for g in selected.instructions] == [(3,), (0, 3)]
    assert ir.instructions[1].wires == (0, 4)
    assert plan is None


def test_no_gain_keeps_canonical():
    ir = fq.Circuit(4).h(0).h(1).h(2).cx(0, 3).to_ir()
    assert select_forward_layout(ir, merge=True)[0] is ir


def test_initial_placement_merges_residency_intervals():
    circuit = fq.Circuit(22)
    for _ in range(3):
        for wire in range(22):
            circuit.ry(wire, 0.1)
        for wire in range(21):
            circuit.cx(wire, 21)
    ir = circuit.to_ir()
    _, _, original = select_forward_layout(ir, merge=False)
    _, mapping, optimized = select_forward_layout(ir, merge=True)
    assert original is not None and optimized is not None
    assert optimized.layout_swap_count < original.layout_swap_count
    assert sorted(mapping) == list(range(22))


@pytest.mark.parametrize("world", [2, 4, 8, 16])
def test_controlled_rotations_require_no_layout_swaps(world: int) -> None:
    circuit = fq.Circuit(25)
    for control in range(25 - (world.bit_length() - 1), 25):
        circuit.gate("crx", (control, 0), theta=0.4).cz(control, 0).cy(control, 1)
    ir = circuit.to_ir()
    selected, mapping, plan = select_forward_layout(
        ir, merge=True, world_size=world, local_world_size=min(world, 8)
    )
    assert selected is ir
    assert mapping == tuple(range(25))
    assert plan is None


@pytest.mark.parametrize("mixed", [False, True])
def test_cost_accounts_for_widest_gate_in_fused_target_region(monkeypatch, mixed):
    from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
        ShardCost,
    )

    circuit = fq.Circuit(5).h(0).h(1).h(2).h(3).cy(0, 4).rzz(0, 4, 0.25)
    if mixed:
        circuit.rxx(0, 4, 0.3)
    circuit.gate("cry", (0, 4), theta=0.33)
    ir = circuit.to_ir()
    costs = []
    original = ShardCost.layout

    def record(self, program, cost, *args):
        costs.append(cost)
        return original(self, program, cost, *args)

    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    monkeypatch.setattr(ShardCost, "layout", record)
    select_forward_layout(ir, merge=False)
    assert costs[0] == (2 if mixed else 1)
