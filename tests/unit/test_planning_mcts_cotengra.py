"""Compressed Monte Carlo paths and collection refinement."""

import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pytest

from flagquantum.simulation.tensor_network import array_examples as examples
from flagquantum.simulation.tensor_network import planning
from flagquantum.simulation.tensor_network.planning.branchbound import (
    CompressedTreeRefiner,
)
from flagquantum.simulation.tensor_network.planning.pathfinders.compressed_mcts import (
    MCTS,
    Node,
)

pytestmark = pytest.mark.unit


def problem(seed):
    pytest.importorskip("networkx")
    c = examples.rand_equation(6, 4, seed=seed, d_min=2, d_max=4)
    return c.inputs, c.output, c.size_dict


def test_running_mean():
    node = Node(planning.HyperGraph(["a", "a"], (), {"a": 2}), (), 4, 0, 4)
    node.update(8)
    node.update(4)
    assert node.mean == 6 and math.isfinite(node.leaf_score)


@pytest.mark.parametrize("seed", range(4))
def test_pruning_against_enumeration(seed):
    args = problem(seed)
    all_paths = MCTS(3, prune=False, seed=5)
    tree = all_paths.search(*args)
    pruned = MCTS(3, seed=5)
    result = pruned.search(*args)
    assert pruned.rollouts < all_paths.rollouts
    assert result.is_complete() and result.get_default_compress_late()
    assert (
        result.peak_size()
        == tree.peak_size()
        == pruned.best_score
        == all_paths.best_score
    )
    assert len(pruned.ssa_path) == 5


def test_optimized_rollouts_and_reuse():
    opt = MCTS(
        3,
        prune=False,
        optimize_factory=True,
        optimize=planning.GreedyOptimizer,
        max_rollouts=4,
    )
    assert len(opt(*problem(0))) == 5
    assert opt.rollouts == 4
    assert opt(("a",), "a", {"a": 2}) == []
    assert opt.rollouts == 1


@pytest.mark.parametrize(
    "inputs,output", [(("a", "b", "c"), ""), (("a", "ab", "ac", "b"), "c")]
)
def test_disconnected_and_hyperedges(inputs, output):
    tree = MCTS(2).search(inputs, output, dict.fromkeys("abc", 2))
    assert tree.is_complete()


@pytest.mark.parametrize("parallel", [False, True])
def test_refine_collection(parallel):
    tree = planning.ContractionTreeCompressed.from_path(*problem(3), path=[(0, 1)] * 5)
    original = tree.peak_size(3)
    trees = {0: tree, "other": tree.copy()}
    stored = []

    class Cache:
        def update_from_tree(self, tree):
            stored.append(tree)

    with ThreadPoolExecutor(2) if parallel else nullcontext() as executor:
        refiner = CompressedTreeRefiner(
            trees, Cache(), 3, executor=executor, max_refine_time=2
        )
        refiner.refine(4)
    assert len(stored) == 2
    assert tree.peak_size(3) == original
    assert all(t.peak_size(3) < original for t in trees.values())
    assert not refiner.futures and not refiner.scores
