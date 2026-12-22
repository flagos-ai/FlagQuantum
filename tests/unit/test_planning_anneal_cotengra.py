"""Exact tree refinement, replica exchange and parallel path search."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from flagquantum.simulation.tensor_network import planning as tn

pytestmark = pytest.mark.unit


def problem():
    edges = [
        (u, v)
        for u in range(12)
        for v in (u + 4, u + 1)
        if v < 12 and (v == u + 4 or v % 4)
    ]
    inputs = [[j for j, pair in enumerate(edges) if i in pair] for i in range(12)]
    return inputs, (), dict.fromkeys(range(len(edges)), 2)


def trees():
    ctg = pytest.importorskip("cotengra")
    if ctg.__version__ != "0.8.3":
        pytest.skip("requires cotengra 0.8.3")
    args = problem()
    path = tn.RandomOptimizer(31)(*args)
    return (
        cls.from_path(*args, path=path)
        for cls in (tn.ContractionTree, ctg.ContractionTree)
    )


@pytest.mark.parametrize("mode", ["basic", "reslice", "drift", 1, None])
def test_exact_annealing(mode):
    native, ref = trees()
    opts = dict(tsteps=3, numiter=4, seed=9)
    if mode is not None:
        opts.update(slice_mode=mode, target_size=16)
    original = native.get_path()
    a = native.simulated_anneal(**opts)
    b = ref.simulated_anneal(**opts)
    assert native.get_path() == original
    assert a.get_ssa_path() == b.get_ssa_path()
    assert tuple(a.sliced_inds) == tuple(b.sliced_inds)
    assert a.total_flops() == b.total_flops()


@pytest.mark.parametrize("parallel", [False, "threads"])
def test_tempering(parallel):
    native, ref = trees()
    opts = dict(num_trees=3, tsteps=3, numiter=2, seed=19)
    b = ref.parallel_temper(**opts, parallel=False)
    assert native.parallel_temper_(**opts, parallel=parallel) is native
    assert native.get_ssa_path() == b.get_ssa_path()


@pytest.mark.parametrize("parallel", [False, "threads"])
def test_forests(parallel):
    native, _ = trees()
    initial = native.total_flops()
    tree = native.subtree_reconfigure_forest(
        num_trees=2,
        num_restarts=2,
        subtree_maxiter=4,
        subtree_size=5,
        parallel=parallel,
        seed=3,
    )
    assert tree.total_flops() <= initial
    assert native.total_flops() == initial
    assert (
        native.slice_and_reconfigure_forest_(
            num_trees=2,
            target_size=16,
            max_repeats=3,
            parallel=parallel,
            reconf_opts={"maxiter": 2},
        )
        is native
    )
    assert native.max_size() <= 16
    assert native.is_complete()


def test_parallel_random_greedy():
    ref = pytest.importorskip("cotengra")
    with ThreadPoolExecutor(max_workers=2) as pool:
        opts = dict(max_repeats=7, seed=13, parallel=pool, accel=False)
        a = tn.RandomGreedyOptimizer(**opts)
        b = ref.RandomGreedyOptimizer(**opts)
        assert a.ssa_path(*problem()) == b.ssa_path(*problem())
        assert a.best_flops == b.best_flops


def test_hyper_refinement_stages():
    opt = tn.HyperOptimizer(
        methods="greedy",
        max_repeats=2,
        optlib="random",
        parallel=False,
        simulated_annealing_opts={"tsteps": 2, "numiter": 2, "seed": 3},
        slicing_opts=None,
        slicing_reconf_opts={
            "forested": True,
            "target_size": 16,
            "num_trees": 2,
            "parallel": False,
        },
        reconf_opts={
            "forested": True,
            "num_trees": 2,
            "num_restarts": 1,
            "subtree_maxiter": 2,
            "parallel": False,
        },
        on_trial_error="raise",
    )
    tree = opt.search(*problem())
    assert tree.is_complete()
    assert tree.max_size() <= 16
