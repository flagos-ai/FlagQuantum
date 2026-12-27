"""Check incremental path search against a full rescan after every merge."""

import random

import pytest
import torch

from flagquantum.simulation.tensor_network import path_search as search
from flagquantum.simulation.tensor_network.models import TensorNetworkNode

pytestmark = pytest.mark.unit


def _network(seed: int) -> list[TensorNetworkNode]:
    """Two chains with ties, isolated vertices and shared hyperedges."""
    rng = random.Random(seed)
    labels: list[list[int]] = [[] for _ in range(40)]
    dims: dict[int, int] = {}
    for edge in range(36):
        if edge != 18:
            labels[edge].append(edge)
            labels[edge + 1].append(edge)
            dims[edge] = rng.choice((2, 3))
    for edge in range(40, 56):
        start = 19 if edge % 2 else 0
        for index in rng.sample(range(start, start + 18), rng.randint(2, 5)):
            labels[index].append(edge)
        dims[edge] = rng.choice((1, 2))
    return [
        TensorNetworkNode(
            torch.empty(tuple(dims[k] for k in axes), device="meta"),
            tuple(axes),
            str(i),
        )
        for i, axes in enumerate(labels)
    ]


@pytest.mark.parametrize("objective", ["quality", "treewidth"])
@pytest.mark.parametrize("pool_size", [1, 4, 100])
def test_incremental_search_matches_rescan(objective: str, pool_size: int) -> None:
    active = _network(pool_size)
    expected = random.Random(7)
    actual = random.Random(7)
    _, steps = search._contract_nodes_greedy(
        active,
        (40,),
        dry_run=True,
        objective=objective,
        random_state=actual,
        random_pool_size=pool_size,
    )
    dims = search._label_dims(active)
    for step in steps:
        i, j, cost, size, labels = search._choose_greedy_pair(
            active,
            dims=dims,
            label_counts=search._label_counts(active),
            final_outputs={40},
            objective=objective,
            random_state=expected,
            random_pool_size=pool_size,
        )
        right = active.pop(j)
        left = active.pop(i)
        assert (left.name, right.name, cost, size, labels) == (
            step.left,
            step.right,
            step.estimated_cost,
            step.intermediate_size,
            step.output_labels,
        )
        active.append(
            TensorNetworkNode(
                torch.empty(step.output_shape, device="meta"),
                labels,
                f"({left.name},{right.name})",
            )
        )
    assert len(active) == 1
    assert actual.getstate() == expected.getstate()


def test_connected_chain_avoids_full_rescans(monkeypatch: pytest.MonkeyPatch) -> None:
    nodes = [
        TensorNetworkNode(torch.empty(2, 2), (i, i + 1), str(i)) for i in range(64)
    ]

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("connected search should use the frontier")

    monkeypatch.setattr(search, "_choose_greedy_pair", unexpected)
    _, steps = search._contract_nodes_greedy(
        nodes,
        (0, 64),
        objective="treewidth",
        dry_run=True,
        random_state=random.Random(1),
    )
    assert len(steps) == 63
