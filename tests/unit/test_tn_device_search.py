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
    assert _winner(scores, write_weight=0).item() == 3
    # The default objective charges write traffic eight times a product, so
    # the path with one fewer product and four more writes loses.
    assert _winner(scores).item() == 1


def test_device_search_limits() -> None:
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="distinct labels"):
        _incidence([_node((1, 1), "a")], (), cpu)
    with pytest.raises(ValueError, match="known outputs"):
        _incidence([_node((1,), "a")], (2,), cpu)
    with pytest.raises(ValueError, match="512 nodes"):
        _incidence([_node((1,), "a")] * 513, (), cpu)
    with pytest.raises(ValueError, match="dimension"):
        _incidence([TensorNetworkNode(torch.empty(3), (1,))], (), cpu)
    with pytest.raises(ValueError, match="512 labels"):
        _incidence(
            [_node(tuple(range(i, i + 3)), str(i)) for i in range(0, 515, 3)], (), cpu
        )
    with pytest.raises(ValueError, match="invalid replay"):
        _contract_nodes_greedy(
            [_node((1,), "a")] * 2, (), dry_run=True, replay_pairs=[(1, 1)]
        )


@pytest.mark.parametrize("count", [33, 64, 128])
def test_sparse_chain_matches_scalar_search(count: int) -> None:
    from flagquantum.simulation.tensor_network.device_search import _sparse_edges

    cpu = torch.device("cpu")
    nodes = tuple(_node((i + 1, i + 2), str(i)) for i in range(count))
    outputs = (1, count + 1)
    edges, components = _sparse_edges(nodes, cpu)
    assert edges.shape == (count - 1, 2)
    assert components == 1
    rng = random.Random(25)
    draws = torch.tensor(
        [[0.0] * (count - 1), [rng.random() for _ in range(count - 1)]],
        dtype=torch.float64,
    )
    pairs, metrics = _generate(
        _incidence(nodes, outputs, cpu),
        draws,
        graph=(edges, components),
        treewidth_first=count >= 64,
    )
    expected = [
        _contract_nodes_greedy(
            nodes,
            outputs,
            dry_run=True,
            objective="treewidth" if count >= 64 else "quality",
        )[1],
        _contract_nodes_greedy(
            nodes,
            outputs,
            dry_run=True,
            objective="quality",
            random_state=random.Random(25),
            random_pool_size=4,
        )[1],
    ]
    assert torch.equal(metrics, _pack_path_metrics(expected).long())
    for path, indices in zip(expected, pairs.tolist(), strict=True):
        assert (
            path
            == _contract_nodes_greedy(
                nodes, outputs, dry_run=True, replay_pairs=indices
            )[1]
        )


def test_sparse_hyperedges_and_disconnected_outer_products() -> None:
    from flagquantum.simulation.tensor_network.device_search import _sparse_edges

    cpu = torch.device("cpu")
    # Two chains and an isolated scalar. Multiple bonds coalesce after merging.
    nodes = tuple(
        _node((i, i + 1, 100 + i // 3, 200 + i // 3), str(i))
        for i in range(1, 39)
        if i != 20
    ) + (
        _node((), "scalar"),
    )
    network = _incidence(nodes, (1, 39, 101), cpu)
    graph = _sparse_edges(nodes, cpu)
    draws = torch.rand(
        (6, len(nodes) - 1),
        generator=torch.Generator().manual_seed(17),
        dtype=torch.float64,
    )
    dense = _generate(network, draws)
    sparse = _generate(network, draws, graph=graph)
    assert graph[1] == 3
    assert all(torch.equal(a, b) for a, b in zip(dense, sparse, strict=True))


def test_unsafe_exponent_is_flagged_before_shifting() -> None:
    nodes = (_node(tuple(range(1, 34)), "l"), _node(tuple(range(34, 65)), "r"))
    network = _incidence(nodes, (), torch.device("cpu"))
    _, metrics = _generate(network, torch.zeros(1, 1))
    assert metrics.tolist() == [[[1], [0]]]


def test_bond_masks_pack_bits_and_keep_general_routes() -> None:
    from flagquantum.simulation.tensor_network.device_search import (
        _bond_masks,
        _sparse_edges,
    )

    cpu = torch.device("cpu")

    def pack(
        terms: list[tuple[int, ...]], outputs: tuple[int, ...] = ()
    ) -> torch.Tensor | None:
        nodes = tuple(_node(term, str(i)) for i, term in enumerate(terms))
        return _bond_masks(nodes, outputs, _sparse_edges(nodes, cpu))

    bonds = tuple(range(1, 18))
    masks = pack([bonds, (*bonds, 18)], (18,))
    assert masks is not None and masks.tolist() == [[65535, 1], [65535, 3]]
    assert pack([(1,), (1,), (1,)]) is None
    assert pack([(1,), (1,)], (1,)) is None
    assert pack([(1,), (1, 2)]) is None
    assert pack([(1,), (1, 0)]) is None
    batched = pack([(1, 0), (1, 0)], (0,))
    assert batched is not None and batched.tolist() == [[1], [1]]
    assert pack([(1,), (2,)], (1, 2)) is None


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf"), True])
def test_invalid_time_limit_rejected_before_device_work(seconds: float) -> None:
    from flagquantum.simulation.tensor_network.device_search import search_device_trials

    with pytest.raises(ValueError, match="max_time"):
        search_device_trials(
            [], (), device=torch.device("cuda"), seed=0, repeats=128, max_time=seconds
        )


@pytest.mark.parametrize("weight", [-1, 1.5, True])
def test_invalid_write_weight_rejected_before_device_work(weight: int) -> None:
    from flagquantum.simulation.tensor_network.device_search import search_device_trials

    with pytest.raises(ValueError, match="write_weight"):
        search_device_trials(
            [],
            (),
            device=torch.device("cuda"),
            seed=0,
            repeats=128,
            write_weight=weight,
        )
