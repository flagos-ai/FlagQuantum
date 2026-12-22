"""Differential compressed planning on grids and disconnected graphs."""

from importlib import import_module

import pytest

from flagquantum.simulation.tensor_network import planning as native

pytestmark = pytest.mark.unit


def reference():
    ctg = pytest.importorskip("cotengra")
    if ctg.__version__ != "0.8.3":
        pytest.skip("requires cotengra 0.8.3")
    return ctg


def grid():
    rows, cols = 4, 5
    terms = [[] for _ in range(rows * cols)]
    sizes = {}
    for node, term in enumerate(terms):
        for neighbor in (node + 1, node + cols):
            if neighbor >= len(terms) or (
                neighbor == node + 1 and neighbor % cols == 0
            ):
                continue
            label = len(sizes)
            sizes[label] = 2 + label % 3
            term.append(label)
            terms[neighbor].append(label)
    return tuple(map(tuple, terms)), (), sizes


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("chi", [2, 5, 16])
def test_stats(chi, late):
    ref = reference()
    problem = grid()
    path = native.GreedyCompressed(chi, seed=22).get_ssa_path(*problem)
    a = native.ContractionTreeCompressed.from_path(*problem, ssa_path=path)
    b = ref.ContractionTreeCompressed.from_path(*problem, ssa_path=path)
    assert a.get_ssa_path() == b.get_ssa_path()
    opts = dict(chi=chi, compress_late=late)
    for method in (
        "total_flops",
        "total_write",
        "max_size",
        "peak_size",
        "combo_cost",
        "contraction_width",
    ):
        assert getattr(a, method)(**opts) == getattr(b, method)(**opts)
        if method != "contraction_width":
            assert getattr(a, method + "_exact")() == getattr(b, method + "_exact")()
    for key in ("size", "max", "peak", "write", "flops", "combo"):
        spec = f"{key}-compressed:{chi}"
        actual = native.get_score_fn(spec)
        expected = ref.scoring.get_score_fn(spec)
        trial = {"tree": a}
        other = {"tree": b}
        assert actual(trial) == expected(other)
        for stat in ("size", "flops", "write"):
            assert trial[stat] == other[stat]
        assert (
            actual.get_compressed_stats_tracker(a.get_hypergraph()).score
            == expected.get_compressed_stats_tracker(b.get_hypergraph()).score
        )


@pytest.mark.parametrize(
    "method", ["greedy-compressed", "greedy-span", "greedy-span-max", "greedy"]
)
def test_hyper_compressed(method):
    opt = native.HyperCompressedOptimizer(
        chi=3, methods=method, max_repeats=3, parallel=False, on_trial_error="raise"
    )
    tree = opt.search(*grid())
    assert isinstance(tree, native.ContractionTreeCompressed)
    assert tree.get_default_chi() == 3
    assert tree.is_complete()
    assert tree.total_flops() == opt.best["flops"]


def test_span():
    reference()
    ref = import_module("cotengra.pathfinders.path_compressed_greedy")
    for start in ("min", "max"):
        opts = dict(seed=4, temperature=0.4, start=start)
        assert native.GreedySpan(**opts).get_ssa_path(*grid()) == ref.GreedySpan(
            **opts
        ).get_ssa_path(*grid())
    tree = native.GreedySpan().search(
        [("a",), ("a",), ("b",), ("b",)], (), {"a": 2, "b": 2}
    )
    assert tree.is_complete()


def test_compressed_rejects_slicing():
    with pytest.raises(ValueError, match="slicing_opts"):
        native.HyperCompressedOptimizer(slicing_opts={"target_size": 4})


def test_exact_budget_uses_uncompressed_costs():
    opt = native.HyperOptimizer(
        methods="greedy-compressed",
        optlib="random",
        parallel=False,
        max_repeats=2,
        simulated_annealing_opts=None,
        slicing_opts=None,
        slicing_reconf_opts=None,
        reconf_opts=None,
        on_trial_error="raise",
    )
    tree = opt.search(*grid())
    assert type(tree) is native.ContractionTree
    assert tree.max_size() == tree.contract_stats().size
    assert tree.total_flops() == opt.best["flops"]


def test_all_reference_drivers_registered():
    assert native.list_hyper_functions() == reference().list_hyper_functions()
