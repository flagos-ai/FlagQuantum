"""Check incremental TN scores against exhaustive connected-pair selection."""

import random
from collections import Counter
from typing import NamedTuple

import pytest
import torch

from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.pair_search import (
    _choose_greedy_pair,
    _ConnectedPairs,
    _estimate_pair,
)
from flagquantum.simulation.tensor_network.path_search import _contract_nodes_greedy

pytestmark = pytest.mark.unit


class _Node(NamedTuple):
    labels: tuple[int, ...]


@pytest.mark.parametrize("objective", ["quality", "treewidth"])
@pytest.mark.parametrize("pool", [1, 5])
def test_frontier_matches_rescan(objective: str, pool: int) -> None:
    # Ring edges keep the graph connected. Groups of four share hyperedges,
    # every operand has a private axis, and a unit axis spans the full ring.
    n = 36
    nodes = [_Node((i, (i + 1) % n, n + i // 4, 2 * n + i, -1)) for i in range(n)]
    dims = {k: 2 + k % 4 for k in range(3 * n)}
    dims[-1] = 1
    outputs = {0, n, 2 * n}
    counts = Counter(k for node in nodes for k in node.labels)
    frontier = _ConnectedPairs(nodes, dims, counts, outputs, objective)
    rng = random.Random(123)
    reference_rng = random.Random(123)
    while len(nodes) > 1:
        i, j, _, _, labels = _choose_greedy_pair(
            nodes,
            dims=dims,
            label_counts=counts,
            final_outputs=outputs,
            objective=objective,
            random_state=reference_rng,
            random_pool_size=pool,
        )
        assert frontier.choose(rng, pool) == (i, j)
        for priority in frontier.heap:
            left, right = priority[-2:]
            if left not in frontier.nodes or right not in frontier.nodes:
                continue
            a = nodes[frontier.ids.index(left)]
            b = nodes[frontier.ids.index(right)]
            cost, size, _, contracted = _estimate_pair(
                a, b, dims=dims, label_counts=counts, final_outputs=outputs
            )
            shared = sum(dims[k] > 1 for k in set(a.labels) & set(b.labels))
            expected = (
                (size, cost, -len(contracted))
                if objective == "treewidth"
                else (-len(contracted), size, cost)
            )
            assert priority[:4] == (*expected, -shared)
        counts.subtract(nodes.pop(j).labels)
        counts.subtract(nodes.pop(i).labels)
        counts.update(labels)
        nodes.append(_Node(labels))
        frontier.update(i, j, nodes[-1])


def test_shared_empty_axis_uses_full_scoring() -> None:
    nodes = [
        TensorNetworkNode(torch.empty(2, 0), (i // 2, i // 2 + 16), str(i))
        for i in range(32)
    ]
    value, steps = _contract_nodes_greedy(
        nodes, (), dry_run=True, objective="quality", random_state=random.Random(0)
    )
    assert value.shape == ()
    assert len(steps) == len(nodes) - 1
    assert steps[0].estimated_cost == 0
    assert steps[0].intermediate_size == 1


def test_ordered_pair_cost_with_singletons_and_persistent_labels() -> None:
    # 7 is shared and contracted, 5 has another owner, 2 is a final output,
    # and the diagonal 9 is repeated on just the left operand.
    score = _estimate_pair(
        _Node((7, 9, 5, 9, 2, 3)),
        _Node((2, 7, 5, 8)),
        dims={7: 4, 9: 3, 5: 2, 2: 5, 3: 6, 8: 7},
        label_counts={7: 2, 9: 2, 5: 3, 2: 2, 3: 1, 8: 1},
        final_outputs={2, 8},
    )
    assert score == (4 * 3 * 2 * 5 * 6 * 7, 3 * 2 * 5 * 7, (9, 5, 2, 8), (7, 3))


def test_uncached_paths_skip_profile_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.tensor_network import path_search

    nodes = [TensorNetworkNode(torch.empty(3), (0,), str(i)) for i in range(2)]

    def unexpected(*args: object, **kwargs: object) -> None:
        raise AssertionError("uncached trials should not build a cache key")

    monkeypatch.setattr(path_search, "_profile_cache_key", unexpected)
    _, trial = _contract_nodes_greedy(
        nodes, (), dry_run=True, random_state=random.Random(4)
    )
    _, replay = _contract_nodes_greedy(nodes, (), dry_run=True, replay_pairs=[(0, 1)])
    assert trial == replay


def test_seeded_trials_reuse_only_the_initial_frontier() -> None:
    nodes = [
        TensorNetworkNode(torch.empty(3, 3, 2), (i, (i + 1) % 64, 64 + i // 4), str(i))
        for i in range(64)
    ]
    initial: list[_ConnectedPairs] = []
    for seed in (13, 2, 13):
        _, fresh = _contract_nodes_greedy(
            nodes,
            (),
            dry_run=True,
            objective="quality",
            random_state=random.Random(seed),
            random_pool_size=4,
        )
        _, reused = _contract_nodes_greedy(
            nodes,
            (),
            dry_run=True,
            objective="quality",
            random_state=random.Random(seed),
            random_pool_size=4,
            initial_pairs=initial,
        )
        assert reused == fresh
        assert len(initial) == 1 and len(initial[0].nodes) == len(nodes)
