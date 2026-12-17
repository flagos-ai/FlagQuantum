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
    path_schedule,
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


@pytest.mark.parametrize("seed", range(20))
def test_padded_paths_preserve_each_wire(seed):
    rng = Random(seed)
    bits = tuple(
        tuple(rng.sample(range(14), rng.choice((1, 2, 2, 2, 2)))) for _ in range(80)
    )
    prior = schedule(bits, 8, bridges=True)
    model = ShardCost(25, local_replay=True)
    order, pads = path_schedule(bits, prior, model, frozenset())
    axes = bits + pads
    assert model.schedule(order, axes) <= model.schedule(prior, bits)
    for wire in range(14):
        assert [
            i for group in order for i in group if i < len(bits) and wire in bits[i]
        ] == [i for i, b in enumerate(bits) if wire in b]
    for group in order:
        used = [w for i in group[:4] for w in axes[i]]
        assert len(used) == len(set(used)) <= 8
        if len(group) == 6:
            for j in range(2):
                x, y = axes[group[4 + j]]
                assert x in axes[group[2 * j]] and y in axes[group[2 * j + 1]]


def test_partial_bridge_requires_available_variant_and_savings():
    bits = ((4, 3), (5, 4), (8, 9), (9, 10))
    prior = schedule(bits, 8)
    model = ShardCost(25, local_replay=True)
    order, pads = path_schedule(bits, prior, model, frozenset())
    assert len(order) == 1 and len(pads) == 2
    assert path_schedule(bits, prior, model, frozenset({9})) == (prior, ())
    assert path_schedule(bits, prior, ShardCost(10), frozenset()) == (prior, ())
    assert model.tile(tuple(range(8)), bridge=True) > model.tile(tuple(range(8)))


def test_shared_frontier_preserves_indegrees():
    from flagquantum.runtime.executors.statevector.shard_schedule import factor_frontier

    bits = ((1, 2), (3, 4), (2, 3), (0, 5), (1, 5), (2, 0))
    graph = factor_frontier(bits)
    original = graph.indegree.copy()
    for width in (4, 6, 8):
        schedule(bits, width, bridges=True)
    assert factor_frontier(bits) is graph
    assert graph.indegree == original
