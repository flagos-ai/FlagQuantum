"""Exercise the native process pool without optional reference packages."""

import random

import pytest
import torch

from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkNode,
)
from flagquantum.simulation.tensor_network.planning import HyperOptimizer

pytestmark = pytest.mark.unit


def test_parallel_reconfiguration_is_repeatable() -> None:
    nodes = tuple(
        TensorNetworkNode(torch.ones(4, 4), (i, (i + 1) % 5), str(i)) for i in range(5)
    )
    plan = TensorNetworkContractionPlan(0, 1, nodes, (), ())
    before = random.getstate()
    plans = [
        plan.cotengra_slicing_plan(
            methods=("greedy", "random-greedy"),
            parallel=2,
            target_peak_elements=4,
            max_repeats=5,
            seed=17,
            planner_backend=backend,
        )
        for backend in ("auto", "native")
    ]
    assert plans[0] == plans[1]
    assert plans[0].contraction_path_source == "native:planning"
    assert plans[0].peak_size <= 4
    assert plans[0].n_slices > 1
    assert random.getstate() == before
    assert plan.contract_slicing_plan(plans[0]).item() == 4**5


def test_process_pool_records_every_trial() -> None:
    optimizer = HyperOptimizer(
        methods="greedy",
        optlib="random",
        parallel=2,
        max_repeats=3,
        optlib_opts={"seed": 42},
        simulated_annealing_opts=None,
        slicing_opts=None,
        slicing_reconf_opts={"target_size": 4},
        reconf_opts=None,
        on_trial_error="raise",
    )
    tree = optimizer.search(("ab", "bc", "cd", "da"), (), dict.fromkeys("abcd", 4))
    assert tree.max_size() <= 4
    assert len(optimizer.scores) == 3
