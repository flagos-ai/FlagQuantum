"""Differential checks for the optional CPU planning extension."""

from __future__ import annotations

import random
from unittest.mock import patch

import pytest

from flagquantum.simulation.tensor_network.planning import (
    GreedyOptimizer,
    HyperGraph,
    _accelerate,
    optimize_greedy,
)

pytestmark = pytest.mark.unit
requires_rust = pytest.mark.skipif(
    _accelerate.kernels is None, reason="build with FQ_BUILD_TN_RUST=1"
)


def test_rust_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLAGQUANTUM_TN_RUST", "0")
    assert _accelerate._load() is None


def test_python_only_and_stochastic_paths() -> None:
    inputs = [(i, (i + 1) % 24) for i in range(24)]
    dims = dict.fromkeys(range(24), 2)
    with patch.object(_accelerate, "kernels") as kernels:
        GreedyOptimizer(accel=False)(inputs, (), dims)
        optimize_greedy(inputs, (), dims, temperature=0.1, seed=11)
        optimize_greedy(inputs, (), dims, costmod=1.5)
        kernels.greedy_path.assert_not_called()


@requires_rust
@pytest.mark.parametrize("seed", range(12))
def test_exact_paths_and_slicing(seed: int) -> None:
    from flagquantum.simulation.tensor_network.planner_backend import _native_search

    rng = random.Random(seed)
    n = 24
    terms = [[i, (i + 1) % n] for i in range(n)]
    for label in range(n, n + 8):
        for _ in range(rng.randint(2, 5)):
            rng.choice(terms).append(label)
    # Include a trace and a scalar absorbed during simplification.
    terms[0].extend([32, 32])
    terms.append([])
    inputs = tuple(map(tuple, terms))
    dims = {i: rng.choice([2, 2, 3]) for i in range(33)}
    output = (0, 6)

    def signature() -> tuple[object, ...]:
        tree = _native_search(
            inputs=inputs,
            output=output,
            dims=dims,
            methods=None,
            minimize=("flops", "size", "write")[seed % 3],
            max_repeats=1,
            parallel=False,
            seed=seed,
            target_peak_elements=36,
            target_slices=32,
        )
        return (
            optimize_greedy(inputs, output, dims, use_ssa=True),
            tree.get_path(),
            tuple(tree.sliced_inds),
            tree.contract_stats(),
        )

    with patch.object(_accelerate, "kernels", None):
        expected = signature()
    assert signature() == expected


@requires_rust
def test_noncontiguous_disconnected_hypergraph() -> None:
    terms = {3 * i: (i, i + 1, i // 4 + 100) for i in range(30)}
    terms[200] = (501,)
    graph = HyperGraph(terms)
    targets = set(terms) - {3, 9, 12, 30}
    with patch.object(_accelerate, "kernels", None):
        expected = graph.all_shortest_distances(targets)
    assert graph.all_shortest_distances(targets) == expected
    assert all(200 not in pair for pair in expected)


@requires_rust
def test_wide_costs_and_disconnected_networks_retry_in_python() -> None:
    terms = [(i, (i + 1) % 24) for i in range(24)]
    for network, dim in (
        (terms, 2**70),
        (terms, 2**130),
        (terms + [(a + 24, b + 24) for a, b in terms], 2),
    ):
        dims = dict.fromkeys(range(len(network)), dim)
        with patch.object(_accelerate, "kernels", None):
            expected = optimize_greedy(network, (), dims)
        assert optimize_greedy(network, (), dims) == expected


@requires_rust
def test_rust_kernels_return_results_on_a_connected_grid() -> None:
    from benchmarks.runners.tn.benchmark_rust_planning import workloads

    for name, run in workloads(6).items():
        extension = _accelerate.kernels
        original = getattr(extension, name)
        with patch.object(extension, name, wraps=original) as call:
            run()
            call.assert_called_once()
        assert original(*call.call_args.args) is not None


@requires_rust
def test_dense_incidence_labels_and_ids():
    from flagquantum.simulation.tensor_network.planning import get_hypergraph

    label = ("a", 3)
    inputs = {1 << 110: (label, label, "z"), -1: (label, 42), 17: (), 8: (42, "z")}
    graph = get_hypergraph(inputs, ("z",), {label: 3, "z": 4, 42: 5}, accel=True)
    assert graph.edges == {
        label: (1 << 110, 1 << 110, -1),
        "z": (1 << 110, 8),
        42: (-1, 8),
    }
    assert graph.nodes == inputs
    assert graph.copy().edges == graph.edges
    with pytest.raises(ValueError, match="dense"):
        _accelerate.kernels.incidence([[2]])


@requires_rust
@pytest.mark.parametrize("method", ["greedy", "optimal", "random"])
def test_explicit_native_incidence(method):
    from flagquantum.simulation.tensor_network import planning as p

    args = (("aa", "ab", "bc", "cd", "de", "ae"), "e", dict(a=2, b=1, c=3, d=4, e=2))
    factory = {
        "greedy": p.GreedyOptimizer,
        "optimal": p.OptimalOptimizer,
        "random": p.RandomGreedyOptimizer,
    }[method]
    opts = {"seed": 2, "max_repeats": 6} if method == "random" else {}
    expected = factory(accel=False, **opts)(*args)
    with patch.object(_accelerate, "incidence", wraps=_accelerate.incidence) as invert:
        assert factory(accel=True, **opts)(*args) == expected
        invert.assert_called_once()
    tree = p.ContractionTree.from_path(*args, path=expected)
    assert (
        tree.get_hypergraph(accel=True).edges == tree.get_hypergraph(accel=False).edges
    )


def test_explicit_incidence_requires_extension():
    inputs = (("a",), ("a",))
    with (
        patch.object(_accelerate, "kernels", None),
        pytest.raises(NotImplementedError, match="FQ_BUILD_TN_RUST"),
    ):
        GreedyOptimizer(accel=True)(inputs, (), {"a": 2})
