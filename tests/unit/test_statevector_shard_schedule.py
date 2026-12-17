"""Whole-interval scheduling must preserve every wire's dependency order."""

from random import Random

import pytest

import flagquantum as fq
from flagquantum.runtime.executors.statevector.forward_policy import (
    select_forward_layout,
)
from flagquantum.runtime.executors.statevector.shard_cost import ShardCost
from flagquantum.runtime.executors.statevector.shard_partition import schedule
from flagquantum.runtime.executors.statevector.shard_schedule import (
    _balance_cut,
    fused_schedule,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("seed", range(15))
def test_dependency_order(seed):
    rng = Random(seed)
    bits = tuple(
        tuple(rng.sample(range(25), rng.choice((1, 2, 2, 2)))) for _ in range(140)
    )
    prior = schedule(bits, 8, bridges=True)
    cost = ShardCost(25)
    groups = fused_schedule(bits, prior, cost, frozenset())
    order = [i for g in groups for i in g]
    assert sorted(order) == list(range(len(bits)))
    assert len(groups) <= len(prior)
    assert cost.schedule(groups, bits) <= cost.schedule(prior, bits)
    for w in range(25):
        assert [i for i in order if w in bits[i]] == [
            i for i, b in enumerate(bits) if w in b
        ]
    for group in groups:
        active = [w for i in group[:4] for w in bits[i]]
        assert len(active) == len(set(active)) <= 8
        if len(group) == 6:
            for j in range(2):
                u, v = bits[group[4 + j]]
                assert u in bits[group[2 * j]] and v in bits[group[2 * j + 1]]
    assert fused_schedule(bits, prior, cost, frozenset({9})) == prior


def test_cut_retains_transitive_predecessors():
    ir = fq.Circuit(6).h(1).cx(1, 2).ry(4, 0.3).cx(2, 3).x(4).to_ir()
    left, right = _balance_cut(ir.instructions, 3, 0)
    assert [g.wires for g in left] == [(1,), (1, 2), (2, 3)]
    assert [g.wires for g in right] == [(4,), (4,)]


@pytest.mark.parametrize("n", [25, 27])
def test_cut_preserves_mapping_and_moves_only_local_gates(n, monkeypatch):
    c = fq.Circuit(n)
    for layer in range(12):
        for i in range(n):
            c.ry(i, 0.01 * (i + layer))
        for j in range(layer % 2, n - 1, 2):
            c.cx(j, j + 1)
    ir = c.to_ir()
    monkeypatch.setenv("FQ_STATEVECTOR_PLAN_FUSION", "0")
    initial, mapping, plan = select_forward_layout(ir, merge=True)
    monkeypatch.setenv("FQ_STATEVECTOR_PLAN_FUSION", "1")
    result, order, new = select_forward_layout(ir, merge=True)
    assert mapping == order
    assert plan is not None and new is not None
    assert plan.final_logical_to_physical == new.final_logical_to_physical
    assert len(plan.swaps) == len(new.swaps) == 1
    assert new.swaps[0].before_instruction < plan.swaps[0].before_instruction
    for wire in range(n):
        assert [g for g in initial.instructions if wire in g.wires] == [
            g for g in result.instructions if wire in g.wires
        ]
    for seg in new.segments:
        for gate in result.instructions[seg.start_instruction : seg.stop_instruction]:
            assert all(seg.logical_to_physical[w] < n - 1 for w in gate.wires)
