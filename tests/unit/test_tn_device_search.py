"""Compare every generated contraction with the scalar quality heuristic."""

import random

import pytest
import torch

from flagquantum.simulation.tensor_network.device_search import (
    _generate,
    _incidence,
    _winner,
)
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.path_search import (
    _contract_nodes_greedy,
    _pack_path_metrics,
)

pytestmark = pytest.mark.unit


def _node(labels: tuple[int, ...], name: str) -> TensorNetworkNode:
    return TensorNetworkNode(
        torch.empty(tuple(1 if i == 0 else 2 for i in labels), device="meta"),
        labels,
        name,
    )


@pytest.mark.parametrize(
    "labels,outputs",
    [
        ([(0, 1), (1, 2), (1, 3), (4, 5), (4, 6)], (1, 2, 5)),
        ([(1,), (2,), (3,), (4,), (5,)], (5,)),
        ([(), (), ()], ()),
        ([(0, 1), (0, 2), (3, 4), (4, 5)], (0, 4)),
        ([(1, 2), (1, 3), (2, 4), (3, 4), (4, 5), (5, 6)], (6,)),
    ],
)
def test_trials_match_host_step_by_step(
    labels: list[tuple[int, ...]], outputs: tuple[int, ...]
) -> None:
    nodes = tuple(_node(term, str(i)) for i, term in enumerate(labels))
    network = _incidence(nodes, outputs, torch.device("cpu"))
    draws = [[0.0] * (len(nodes) - 1)]
    paths = [
        _contract_nodes_greedy(nodes, outputs, dry_run=True, objective="quality")[1]
    ]
    for seed in range(24):
        rng = random.Random(seed)
        draws.append([rng.random() for _ in range(len(nodes) - 1)])
        paths.append(
            _contract_nodes_greedy(
                nodes,
                outputs,
                dry_run=True,
                objective="quality",
                random_state=random.Random(seed),
                random_pool_size=4,
            )[1]
        )
    pairs, metrics = _generate(network, torch.tensor(draws, dtype=torch.float64))
    assert torch.equal(metrics, _pack_path_metrics(paths).long())
    for expected, indices in zip(paths, pairs.tolist(), strict=True):
        _, actual = _contract_nodes_greedy(
            nodes, outputs, dry_run=True, replay_pairs=indices
        )
        assert actual == expected


def test_ties_and_large_costs() -> None:
    scores = torch.tensor(
        [[8, 1, 1], [4, 2**55 + 1, 1], [4, 2**55, 5], [4, 2**55, 3], [4, 2**55, 3]]
    )
    assert _winner(scores).item() == 3


def test_device_search_limits() -> None:
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="distinct labels"):
        _incidence([_node((1, 1), "a")], (), cpu)
    with pytest.raises(ValueError, match="known outputs"):
        _incidence([_node((1,), "a")], (2,), cpu)
    with pytest.raises(ValueError, match="32 nodes"):
        _incidence([_node((1,), "a")] * 33, (), cpu)
    with pytest.raises(ValueError, match="dimension"):
        _incidence([TensorNetworkNode(torch.empty(3), (1,))], (), cpu)
    with pytest.raises(ValueError, match="56 labels"):
        _incidence([_node(tuple(range(57)), "a")], (), cpu)
    with pytest.raises(ValueError, match="invalid replay"):
        _contract_nodes_greedy(
            [_node((1,), "a")] * 2, (), dry_run=True, replay_pairs=[(1, 1)]
        )
