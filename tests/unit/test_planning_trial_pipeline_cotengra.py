"""Composition and state transitions in native hyper search."""

import pytest

from flagquantum.simulation.tensor_network import planning as p
from flagquantum.simulation.tensor_network.planning import hyper

pytestmark = pytest.mark.unit

ARGS = (("ab", "bc", "cd", "de", "ef"), "af", dict.fromkeys("abcdef", 2))


def make_trial():
    return {"tree": p.array_contract_tree(*ARGS, optimize="greedy")}


def test_chained_refinement():
    start = make_trial()["tree"].contract_stats()
    anneal = hyper.SimulatedAnnealingTrialFn(make_trial, tsteps=2, numiter=1, seed=17)
    sliced = hyper.SlicedTrialFn(anneal, target_slices=2, allow_outer=False, seed=17)
    final = hyper.ReconfTrialFn(sliced, maxiter=2, seed=17)()
    tree = final["tree"]
    assert tree.nslices == 2 and tree.is_complete()
    for k, v in start.items():
        assert final["original_" + k] == v
        assert final[k] == tree.contract_stats()[k]


def test_compressed_conversion():
    convert = hyper.TrialConvertTree(make_trial, p.ContractionTreeCompressed)
    objective = p.get_score_fn("peak-compressed-3")
    assigned = hyper.TrialSetObjective(convert, objective)
    trial = hyper.CompressedReconfTrial(
        assigned, minimize=objective, window_size=3, max_iterations=1, seed=21
    )()
    tree = trial["tree"]
    assert isinstance(tree, p.ContractionTreeCompressed)
    assert tree.is_complete() and tree.peak_size(3) > 0
    assert len(tree.get_path_surface()) == 4


def test_multi_dependencies():
    trial = hyper.TrialTreeMulti(make_trial, ("a", "f"), 4)()
    tree = trial["tree"]
    assert isinstance(tree, p.ContractionTreeMulti)
    assert tree.get_default_objective().num_configs == 4
    assert set(tree.get_node_var_inds(tree.root)) == {"a", "f"}


def test_slice_trial_uses_local_random_stream():
    import random

    from flagquantum.simulation.tensor_network.planning.hyper_parallel import run_trial

    before = random.getstate()
    fn = hyper.SlicedTrialFn(make_trial, target_slices=2, temperature=1, max_repeats=1)
    first = run_trial(fn, (), {}, 31)
    second = run_trial(fn, (), {}, 31)
    assert first["tree"].sliced_inds == second["tree"].sliced_inds
    assert random.getstate() == before


def test_conversion_preserves_explicit_and_default_surface_priorities():
    args = (tuple((i, i + 1) for i in range(6)), (0, 6), dict.fromkeys(range(7), 2))
    path = [(0, 1), (2, 3), (6, 7), (4, 5), (8, 9)]
    for explicit in (False, True):
        tree = p.ContractionTree.from_path(*args, ssa_path=path)
        if explicit:
            tree.set_surface_order_from_path(path)
        expected = tree.get_ssa_path_surface()
        assert (expected == tree.get_ssa_path()) == explicit
        convert = hyper.TrialConvertTree(
            lambda t=tree: {"tree": t}, p.ContractionTreeCompressed
        )
        assert convert()["tree"].get_ssa_path() == expected
