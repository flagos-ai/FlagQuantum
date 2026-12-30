"""Whole-interval scheduling must preserve every wire's dependency order."""

from random import Random

import pytest

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.planning.cost import ShardCost
from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
    schedule,
)
from flagquantum.runtime.executors.statevector.sharding.planning.policy import (
    select_forward_layout,
)
from flagquantum.runtime.executors.statevector.sharding.planning.schedule import (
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
    from flagquantum.runtime.executors.statevector.sharding.planning.schedule import (
        factor_frontier,
    )

    bits = ((1, 2), (3, 4), (2, 3), (0, 5), (1, 5), (2, 0))
    graph = factor_frontier(bits)
    original = graph.indegree.copy()
    for width in (4, 6, 8):
        schedule(bits, width, bridges=True)
    assert factor_frontier(bits) is graph
    assert graph.indegree == original


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("overlap", [False, True])
def test_local_search_preserves_dependencies_and_bridge_orientation(
    seed: int, overlap: bool
) -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.search import (
        local_schedule,
    )

    rng = Random(seed)
    bits = tuple(
        tuple(rng.sample(range(25), rng.choice((1, 2, 2, 2, 2)))) for _ in range(96)
    )
    model = ShardCost(25, local_replay=True)
    prior = schedule(bits, 8, bridges=True)
    old, padding = path_schedule(bits, prior, model, frozenset())
    groups, pads = local_schedule(bits, prior, model, frozenset(), overlap=overlap)
    assert local_schedule(bits, prior, model, frozenset({9}), overlap=overlap) == (
        prior,
        (),
    )
    axes = bits + pads
    assert model.schedule(groups, axes) <= model.schedule(old, bits + padding)
    order = [i for group in groups for i in group if i < len(bits)]
    assert sorted(order) == list(range(len(bits)))
    for w in range(25):
        assert [i for i in order if w in bits[i]] == [
            i for i, pair in enumerate(bits) if w in pair
        ]
    for group in groups:
        active = [w for i in group[:4] for w in axes[i]]
        assert len(active) == len(set(active)) <= 8
        if len(group) == 6:
            for j in range(2):
                x, y = axes[group[4 + j]]
                assert x in axes[group[2 * j]]
                assert y in axes[group[2 * j + 1]]


def test_overlap_prefers_three_independent_tiles_at_equal_cost() -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.search import (
        local_schedule,
    )

    rng = Random(22)
    bits = tuple(
        tuple(rng.sample(range(25), rng.choice((1, 2, 2, 2, 2)))) for _ in range(16)
    )
    model = ShardCost(25, local_replay=True)
    prior = schedule(bits, 8, bridges=True)
    base, padding = local_schedule(bits, prior, model, frozenset())
    order, pads = local_schedule(bits, prior, model, frozenset(), overlap=True)
    assert any(24 in (bits + padding)[i] for group in base[:3] for i in group[:4])
    assert all(24 not in (bits + pads)[i] for group in order[:3] for i in group[:4])
    assert model.schedule(order, bits + pads) == model.schedule(base, bits + padding)
    assert local_schedule(bits, prior, model, frozenset()) == (base, padding)


def test_local_search_combines_two_paths_without_a_tail_pass() -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.search import (
        local_schedule,
    )

    bits = ((9, 4), (11, 5), (11, 10), (8, 0), (7, 3), (10, 0), (2, 1), (5, 7), (3, 6))
    model = ShardCost(25, local_replay=True)
    prior = schedule(bits, 8, bridges=True)
    groups, pads = local_schedule(bits, prior, model, frozenset())
    assert len(groups) == 2
    assert model.schedule(groups, bits + pads) < model.schedule(prior, bits)


@pytest.mark.parametrize(
    "local, spectators", [(25, (10, 11)), (12, (10, 3)), (11, (3, 0))]
)
def test_partial_bridge_prefers_high_spectators_but_reserves_split_bit(
    local, spectators
):
    from flagquantum.runtime.executors.statevector.sharding.planning.schedule import (
        _connectors,
        _path_group,
        factor_frontier,
    )

    bits = ((6, 5), (7, 6), (8, 9), (9, 4))
    graph = factor_frontier(bits)
    choices = _connectors(bits, graph, graph.indegree, [0, 2])
    pads = []
    group = _path_group(bits, choices, [0, 2], pads, local)
    assert group == (4, 0, 2, 5, 1, 3)
    assert pads == [(spectators[0], 7), (4, spectators[1])]
    used = {b for i in group[:4] for b in (bits + tuple(pads))[i]}
    assert len(used) == 8 and local - 1 not in used


def test_ready_connectors_are_independent_of_pair_priority() -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.schedule import (
        _connectors,
        _path_group,
        factor_frontier,
    )

    bits = ((0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (5, 6))
    graph = factor_frontier(bits)
    choices = _connectors(bits, graph, graph.indegree, [0, 1, 2, 3])
    for order, expected in (
        ([0, 1, 2, 3], (0, 1, 2, 3, 4, 5)),
        ([3, 2, 1, 0], (2, 3, 0, 1, 5, 4)),
    ):
        assert _path_group(bits, choices, order, [], 12) == expected


def test_blocked_first_tile_skips_overlap_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.statevector.sharding.planning import search

    # Every ready pair touches the split bit. No alternative can start early.
    bits = tuple((24, i) for i in range(8))
    prior = schedule(bits, 8, bridges=True)
    model = ShardCost(25, local_replay=True)
    expected = search.local_schedule(bits, prior, model, frozenset())
    spy = Mock(wraps=search._search)
    monkeypatch.setattr(search, "_search", spy)
    search.local_schedule.cache_clear()
    assert (
        search.local_schedule(bits, prior, model, frozenset(), overlap=True) == expected
    )
    spy.assert_called_once()


def test_single_connector_keeps_alternative_filler_pairs() -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning import search

    bits = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (1, 2))
    graph = search.factor_frontier(bits)
    start = search._Prefix(0.0, graph.indegree, set(range(5)), (), (), 0)
    fillers = {
        frozenset(group[2:4])
        for group, _ in search._choices(bits, graph, start, 25)
        if len(group) == 6
    }
    assert fillers == {frozenset((2, 3)), frozenset((2, 4))}


def test_promoting_either_ready_connector_builds_the_bridge_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.statevector.sharding.planning import search

    bits = ((0, 1), (2, 3), (4, 5), (6, 7), (1, 2), (5, 6))
    graph = search.factor_frontier(bits)
    start = search._Prefix(0.0, graph.indegree, set(range(4)), (), (), 0)
    build = Mock(wraps=search._path_group)
    monkeypatch.setattr(search, "_path_group", build)
    assert list(search._choices(bits, graph, start, 12)) == [
        ((0, 1, 2, 3), ()),
        ((0, 1, 2, 3, 4, 5), ()),
    ]
    build.assert_called_once()


def test_ready_parent_cannot_skip_an_intervening_single_gate() -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.schedule import (
        _connectors,
        factor_frontier,
    )

    bits = ((0, 1), (2, 3), (2,), (1, 2))
    graph = factor_frontier(bits)
    assert not _connectors(bits, graph, graph.indegree, [0, 1])
    degree = graph.indegree.copy()
    degree[3] -= 1
    assert _connectors(bits, graph, degree, [0]) == {0: [((0, None, 3), {0, 1, 2})]}
