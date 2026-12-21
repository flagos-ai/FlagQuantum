"""Seeded refinement of compressed trees and bounded searches."""

import pytest

from flagquantum.simulation.tensor_network import planning as tn
from flagquantum.simulation.tensor_network.planning.windowed import (
    bit_path_to_ssa_path,
    ssa_path_to_bit_path,
)

pytestmark = pytest.mark.unit


def graph():
    edges = [
        (u, v)
        for u in range(12)
        for v in (u + 4, u + 1)
        if v < 12 and (v == u + 4 or v % 4)
    ]
    inputs = [[j for j, pair in enumerate(edges) if i in pair] for i in range(12)]
    return inputs, (), dict.fromkeys(range(len(edges)), 2)


def make_tree():
    tree = tn.GreedyCompressed(4, seed=7, temperature=0.4).search(*graph())
    tree.set_default_objective("peak-compressed-4")
    return tree


@pytest.mark.parametrize("mode", ["ascend", "descend", "random", "bounce"])
def test_seeded_anneal(mode):
    ctg = pytest.importorskip("cotengra")
    t = make_tree()
    initial = t.get_ssa_path()
    assert bit_path_to_ssa_path(ssa_path_to_bit_path(initial)) == initial
    r = ctg.ContractionTreeCompressed.from_path(*graph(), ssa_path=initial)
    opts = dict(numiter=3, tsteps=3, select=mode, seed=14)
    a = t.simulated_anneal(**opts)
    b = r.simulated_anneal(minimize=ctg.scoring.CompressedPeakObjective(4), **opts)
    assert t.get_ssa_path() == initial
    assert a.get_ssa_path() == b.get_ssa_path()
    assert a.peak_size() == b.peak_size()


@pytest.mark.parametrize("order_only", [True, False])
def test_window(order_only):
    ctg = pytest.importorskip("cotengra")
    t = make_tree()
    r = ctg.ContractionTreeCompressed.from_path(*graph(), ssa_path=t.get_ssa_path())
    opts = dict(
        max_iterations=5,
        max_window_tries=60,
        window_size=6,
        order_only=order_only,
        seed=42,
    )
    b = r.windowed_reconfigure(minimize=ctg.scoring.CompressedPeakObjective(4), **opts)
    assert t.windowed_reconfigure_(**opts) is t
    assert t.get_ssa_path() == b.get_ssa_path()
    assert t.peak_size() == b.peak_size()


@pytest.mark.parametrize("order_only", [True, False])
def test_bounded_search(order_only):
    t = make_tree()
    t2 = t.compressed_reconfigure(max_nodes=100, order_only=order_only)
    assert t2.is_complete()
    assert t2.peak_size() <= t.peak_size()
    assert t2.get_default_chi() == 4
    if order_only:
        assert set(t.children) == set(t2.children)
    assert t.compressed_reconfigure_(max_nodes=5, best_score=0) is t


def test_refined_hyper_search():
    opt = tn.HyperCompressedOptimizer(
        chi=3,
        methods="greedy-span",
        max_repeats=2,
        simulated_annealing_opts={"numiter": 2, "tsteps": 2, "seed": 9},
        reconf_opts={"max_iterations": 2, "max_window_tries": 10, "seed": 3},
        on_trial_error="raise",
    )
    t = opt.search(*graph())
    assert t.is_complete()
    assert t.get_default_chi() == 3
    assert opt.best["flops"] == t.total_flops()
