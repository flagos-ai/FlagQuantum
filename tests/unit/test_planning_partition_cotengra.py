"""Path and partition comparisons against cotengra 0.8.3."""

from importlib import import_module

import pytest

from flagquantum.simulation.tensor_network.planning import (
    EdgeSortOptimizer,
    HyperOptimizer,
    RandomOptimizer,
)
from flagquantum.simulation.tensor_network.planning.pathfinders.labels import (
    labels_partition,
    labels_to_tree,
)

pytestmark = pytest.mark.unit

INPUTS = tuple((i, i + 1) for i in range(24))
PROBLEM = (INPUTS, (0, 24), {i: 2 + i % 4 for i in range(25)})


def reference(name):
    if pytest.importorskip("cotengra").__version__ != "0.8.3":
        pytest.skip("requires cotengra 0.8.3")
    return import_module(f"cotengra.pathfinders.path_{name}")


@pytest.mark.parametrize("seed", [0, 3, 14])
def test_seeded_paths(seed):
    expected = reference("random").RandomOptimizer(seed)
    actual = RandomOptimizer(seed)
    for _ in range(2):
        assert actual(*PROBLEM) == expected(*PROBLEM)
    labels = reference("labels")
    opts = dict(parts=5, memory=-1, seed=seed)
    assert labels_partition(*PROBLEM, **opts) == labels.labels_partition(
        *PROBLEM, **opts
    )
    opts.update(cutoff=4, super_optimize="greedy", check=True)
    tree = labels_to_tree.build_divide(*PROBLEM, **opts)
    other = labels.labels_to_tree.build_divide(*PROBLEM, **opts)
    assert tree.get_path() == other.get_path()
    assert tree.total_flops() == other.total_flops()


@pytest.mark.parametrize("reverse", [True, False])
def test_edge_order(reverse):
    expected = reference("edgesort").EdgeSortOptimizer(reverse)
    assert EdgeSortOptimizer(reverse)(*PROBLEM) == expected(*PROBLEM)


@pytest.mark.parametrize("method", ["labels", "labels-agglom", "random"])
def test_native_trials(method):
    optimizer = HyperOptimizer(
        methods=method,
        max_repeats=3,
        optlib="random",
        parallel=False,
        simulated_annealing_opts=None,
        slicing_opts=None,
        reconf_opts=None,
        slicing_reconf_opts=None,
        on_trial_error="raise",
    )
    tree = optimizer.search(*PROBLEM)
    assert tree.is_complete()
    assert len(tree.get_path()) == len(INPUTS) - 1


def test_disconnected_singletons_stop():
    inputs = tuple((i,) for i in range(12))
    sizes = dict.fromkeys(range(12), 1)
    tree = labels_to_tree.build_agglom(inputs, tuple(sizes), sizes, check=True, seed=7)
    assert tree.is_complete()
    assert labels_partition([(), ()], (), {}) == [0, 1]


def test_repeatable_agglomeration():
    def build():
        return labels_to_tree.build_agglom(*PROBLEM, seed=27, groupsize=3, check=True)

    assert build().get_path() == build().get_path()
