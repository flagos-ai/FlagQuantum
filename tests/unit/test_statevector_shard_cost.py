"""Rank-invariant layout and local startup scoring."""

import pytest

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.planning.cost import ShardCost

pytestmark = pytest.mark.unit


def test_exchange_and_memory_priors():
    model = ShardCost(26)
    assert model.exchange(2) == 2 * model.exchange(1)
    assert model.exchange(1) > model.tile((3, 4)) > ShardCost(21).tile((3, 4))
    assert model.tile((0, 1, 2, 3)) > model.tile((2, 3, 4, 5))
    assert ShardCost(26, link=90000).exchange(1) > model.exchange(1)


def test_cold_cost_once_per_variant():
    model = ShardCost(21)
    bits = ((3, 4), (5, 6), (7, 8), (9, 10), (4, 5), (8, 9))
    split = ((0, 1, 2, 3), (4, 5))
    bridge = ((0, 1, 2, 3, 4, 5),)
    assert model.schedule(bridge, bits) < model.schedule(split, bits)
    missing = frozenset({9})
    penalty = model.schedule(bridge, bits, missing) - model.schedule(bridge, bits)
    assert penalty > 0
    assert model.schedule(bridge * 2, bits, missing) - model.schedule(
        bridge * 2, bits
    ) == pytest.approx(penalty)
    assert model.schedule(split, bits, missing) == model.schedule(split, bits)


def test_rank_boundary_separates_local_work(monkeypatch):
    model = ShardCost(21)
    ir = fq.Circuit(22).ry(0, 0.2).cx(0, 21).ry(0, 0.1).to_ir()
    expected = 2 * model.tile((20,)) + model.exchange(1)
    for flag in ("0", "1"):
        monkeypatch.setenv("FQ_STATEVECTOR_SHARD_AOT", flag)
        assert model.layout(ir, 1) == pytest.approx(expected)


def test_layout_keeps_a_lower_traffic_candidate(monkeypatch):
    import random

    from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
        select_forward_layout,
    )

    rng = random.Random(1112)
    circuit = fq.Circuit(25)
    for _ in range(12):
        wires = list(range(25))
        for wire in wires:
            circuit.ry(wire, rng.uniform(-2, 2))
        rng.shuffle(wires)
        for a, b in zip(wires[::2], wires[1::2], strict=False):
            circuit.cx(a, b)
    ir = circuit.to_ir()
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "0")
    _, _, traffic = select_forward_layout(ir, merge=True)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COST", "1")
    _, _, selected = select_forward_layout(ir, merge=True)
    assert selected is not None and traffic is not None
    assert selected.layout_swap_count <= traffic.layout_swap_count
