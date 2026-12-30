"""The binary scorer must preserve seeded greedy paths and all tie breaks."""

import random
from unittest.mock import patch

import pytest
import torch

from flagquantum.simulation.tensor_network import path_search
from flagquantum.simulation.tensor_network.binary_search import (
    _binary_graph,
    binary_order,
)
from flagquantum.simulation.tensor_network.models import TensorNetworkNode

pytestmark = pytest.mark.unit


def _network(seed: int) -> list[TensorNetworkNode]:
    # Two disconnected rings with parallel bonds and random chords. One
    # unit hyperedge survives until its scalar owner can be merged.
    rng = random.Random(seed)
    labels: list[list[int]] = [[] for _ in range(256)]
    bond = 0
    for start in (0, 128):
        ring = list(range(start, start + 128))
        chords = ring.copy()
        rng.shuffle(chords)
        for i, j in [
            *zip(ring, ring[1:] + ring[:1], strict=True),
            *zip(chords[::2], chords[1::2], strict=True),
        ]:
            for _ in range(rng.randint(1, 2)):
                labels[i].append(bond)
                labels[j].append(bond)
                bond += 1
    for i, row in enumerate(labels):
        row.append(-1 if i % 3 else -2)
    labels.extend([[-1, -2], []])
    return [
        TensorNetworkNode(
            torch.empty(tuple(2 if k >= 0 else 1 for k in row), device="meta"),
            tuple(row),
            f"leaf-{seed}-{i}",
        )
        for i, row in enumerate(labels)
    ]


@pytest.mark.parametrize(
    "seed,pool,weight", [(0, 1, 0), (13, 4, 32), (31, 9, 128), (47, 1024, 32)]
)
def test_binary_trials_match_full_paths(seed: int, pool: int, weight: int) -> None:
    nodes = _network(seed)
    outputs = (-1,)
    graph = _binary_graph(nodes, path_search._label_dims(nodes), set(outputs))
    assert graph is not None
    expected = []
    for trial in range(-1, 3):
        rng = None if trial < 0 else random.Random(seed + trial)
        _, steps = path_search._contract_nodes_greedy(
            nodes,
            outputs,
            dry_run=True,
            objective="treewidth" if trial < 0 else "quality",
            random_state=rng,
            random_pool_size=pool,
        )
        expected.append(steps)
    winner = min(
        expected,
        key=lambda steps: path_search._weighted_path_score(
            path_search._path_score(steps), weight
        ),
    )
    pairs = binary_order(graph, 3, seed, pool, weight)
    assert pairs is not None
    _, replayed = path_search._contract_nodes_greedy(
        nodes, outputs, dry_run=True, objective="quality", replay_pairs=pairs
    )
    assert replayed == winner
    assert (
        path_search._contract_nodes_quality_multistart(
            nodes,
            outputs,
            repeats=3,
            seed=seed,
            random_pool_size=pool,
            write_weight=weight,
        )
        == winner
    )


def test_binary_graph_rejects_unrepresentable_bonds() -> None:
    nodes = _network(47)
    dims = path_search._label_dims(nodes)
    assert _binary_graph(nodes, dims, {0}) is None
    assert _binary_graph(nodes, {**dims, 0: 3}, {-1}) is None
    assert _binary_graph(nodes[:-2], dims, {-1}) is None
    assert _binary_graph(nodes[1:], dims, {-1}) is None
    assert _binary_graph([*nodes, nodes[0]], dims, {-1}) is None
    repeated = TensorNetworkNode(torch.empty(2, 2), (0, 0), "trace")
    assert _binary_graph([repeated], {0: 2}, set()) is None
    graph = _binary_graph([nodes[-1]] * 33, {}, set())
    assert graph is not None
    assert binary_order(graph, 1, 0, 4, 1) is None


def test_large_binary_ring_materializes_only_the_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = 5115
    tensor = torch.empty(2, 2)
    nodes = [
        TensorNetworkNode(tensor, (i, (i + 1) % count), str(i)) for i in range(count)
    ]
    monkeypatch.setattr(path_search, "_QUALITY_MULTISTART_PATH_CACHE", {})
    with patch.object(
        path_search, "_contract_nodes_greedy", wraps=path_search._contract_nodes_greedy
    ) as greedy:
        winner = path_search._contract_nodes_quality_multistart(
            nodes, (), repeats=1, seed=47
        )
        greedy.assert_called_once()
        assert len(greedy.call_args.kwargs["replay_pairs"]) == count - 1
    monkeypatch.setattr(path_search, "_QUALITY_MULTISTART_PATH_CACHE", {})
    monkeypatch.setattr(path_search, "_binary_graph", lambda *_: None)
    reference = path_search._contract_nodes_quality_multistart(
        nodes, (), repeats=1, seed=47
    )
    assert winner == reference
