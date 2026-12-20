"""Check executable hyper trials and the pinned reference under matched seeds."""

import random
from unittest.mock import patch

import pytest
import torch

from benchmarks.runners.tn.hyper_slice_budget import _reference_trial
from benchmarks.runners.tn.slice_comparison import _contract, _workload
from flagquantum.simulation.tensor_network.hyper_slice import (
    _search,
    search_hyper_slices,
)
from flagquantum.simulation.tensor_network.stages import execute_pair_steps

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("world", [2, 4])
def test_joint_trials_reproduce_full_state(world: int) -> None:
    from itertools import product

    p = _workload(8, torch.device("cpu"))
    before = random.getstate()
    result = search_hyper_slices(
        p.nodes, p.output_labels, world_size=world, max_repeats=5, seed=13
    )
    assert result.trials == 5 and 0 <= result.winning_trial < 5
    assert result.plan.n_slices == world
    assert before == random.getstate()
    assert (
        result.plan
        == search_hyper_slices(
            p.nodes, p.output_labels, world_size=world, max_repeats=5, seed=13
        ).plan
    )
    labels = result.plan.sliced_labels
    owned = [
        dict(zip(labels, values, strict=True))
        for values in product(*(range(d) for d in result.plan.slice_shape))
    ]
    torch.testing.assert_close(
        _contract(p, result.plan, owned, False),
        execute_pair_steps(p.nodes, p.output_labels, p.quality_greedy_path()),
    )


def test_budget_and_inputs() -> None:
    p = _workload(6, torch.device("cpu"))
    with patch(
        "flagquantum.simulation.tensor_network.hyper_slice.time.perf_counter",
        side_effect=[1.0, 1.5],
    ):
        result = search_hyper_slices(
            p.nodes, p.output_labels, world_size=2, max_time=0.5
        )
    assert result.trials == 1 and result.elapsed_seconds == 0.5
    for budget in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="max_time"):
            search_hyper_slices(p.nodes, p.output_labels, world_size=2, max_time=budget)
    with pytest.raises(ValueError, match="budget"):
        search_hyper_slices(p.nodes, p.output_labels, world_size=3, max_slices=2)


def test_equal_trial_reference() -> None:
    if pytest.importorskip("cotengra").__version__ != "0.8.3":
        pytest.skip("requires pinned reference")
    p = _workload(12, torch.device("cpu"))
    opts = dict(world_size=2, max_slices=2, max_time=None, max_repeats=6, seed=42)
    native = search_hyper_slices(p.nodes, p.output_labels, **opts)
    ref = _search(p.nodes, p.output_labels, trial=_reference_trial, **opts)
    assert native.plan.total_estimated_cost == ref.plan.total_estimated_cost
    assert native.plan.sliced_labels == ref.plan.sliced_labels


@pytest.mark.parametrize("sliced,refined", [(True, False), (False, True), (True, True)])
def test_trial_stats_and_independent_stages(sliced: bool, refined: bool) -> None:
    from flagquantum.simulation.tensor_network.planning import HyperOptimizer

    optimizer = HyperOptimizer(
        methods=["random-greedy"],
        parallel=False,
        optlib="random-uniform",
        optlib_opts={"seed": 11},
        max_repeats=1,
        constants={"random-greedy": {"seed": 11}},
        simulated_annealing_opts=None,
        slicing_reconf_opts=None,
        slicing_opts=(
            {"target_slices": 2, "allow_outer": False, "seed": 11} if sliced else None
        ),
        reconf_opts={"subtree_size": 4, "maxiter": 4, "seed": 11} if refined else None,
        on_trial_error="raise",
    )
    tree = optimizer.search(("ab", "bc", "cd", "de"), "ae", dict.fromkeys("abcde", 2))
    assert tree.nslices == (2 if sliced else 1)
    stats = tree.contract_stats()
    for key in ("flops", "write", "size"):
        assert optimizer.best[key] == getattr(stats, key)
        assert optimizer.best["original_" + key] > 0
