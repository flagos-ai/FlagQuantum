"""Optional KaHyPar search and compression-aware local path checks."""

from importlib import import_module

import pytest

from flagquantum.simulation.tensor_network.planning import (
    AutoHQOptimizer,
    kahypar_subgraph_find_membership,
)
from flagquantum.simulation.tensor_network.planning.hyper import base_trial_fn
from flagquantum.simulation.tensor_network.planning.pathfinders.compressed_greedy import (
    GreedyCompressed,
)
from flagquantum.simulation.tensor_network.planning.reconfigure import find_path

pytestmark = pytest.mark.unit

PROBLEM = (
    tuple((i, i + 1) for i in range(24)),
    (0, 24),
    {i: 2 + i % 4 for i in range(25)},
)


def reference(driver):
    if pytest.importorskip("cotengra").__version__ != "0.8.3":
        pytest.skip("requires cotengra 0.8.3")
    return import_module("cotengra.pathfinders.path_" + driver)


@pytest.mark.parametrize("objective", ["cut", "km1"])
@pytest.mark.parametrize("mode", ["direct", "recursive"])
@pytest.mark.ftqc_reference
def test_kahypar_partition(objective, mode):
    pytest.importorskip("kahypar")
    opts = dict(parts=3, seed=11, objective=objective, mode=mode, imbalance=0.1)
    expected = reference("kahypar").kahypar_subgraph_find_membership(*PROBLEM, **opts)
    assert kahypar_subgraph_find_membership(*PROBLEM, **opts) == expected


@pytest.mark.parametrize("method", ["kahypar", "kahypar-balanced", "kahypar-agglom"])
@pytest.mark.ftqc_reference
def test_kahypar_trial(method):
    pytest.importorskip("kahypar")
    assert "kahypar" in AutoHQOptimizer().kwargs["methods"]
    opts = (
        {"groupsize": 3, "compress": 3}
        if method.endswith("agglom")
        else {"cutoff": 4, "imbalance": 0.01, "imbalance_decay": 0.5}
    )
    tree = base_trial_fn(
        *PROBLEM,
        method,
        seed=4,
        check=True,
        sub_optimize="greedy-compressed",
        fix_output_nodes="auto",
        **opts,
    )["tree"]
    assert tree.is_complete()
    assert len(tree.get_path()) == 23


@pytest.mark.ftqc_reference
def test_fixed_outputs_and_disconnected():
    pytest.importorskip("kahypar")
    membership = kahypar_subgraph_find_membership(
        *PROBLEM, seed=22, fix_output_nodes=True
    )
    assert membership[0] == membership[-1] == 0
    assert kahypar_subgraph_find_membership([(), (), (), ()], (), {}, parts=2) == [
        0,
        0,
        1,
        1,
    ]


@pytest.mark.parametrize("chi", [2, 8])
def test_compressed_subpaths(chi):
    ref = reference("compressed_greedy")
    inputs = tuple((i, (i + 1) % 12, i + 12, (i + 1) % 12 + 12) for i in range(12))
    problem = inputs, (), dict.fromkeys(range(24), 3)
    opts = dict(chi=chi, temperature=0.1, seed=123, coeff_centrality=0.1)
    assert GreedyCompressed(**opts).get_ssa_path(*problem) == ref.GreedyCompressed(
        **opts
    ).get_ssa_path(*problem)
    path = find_path(*problem, optimize="greedy-compressed", **opts)
    assert path == ref.greedy_compressed(*problem, **opts)
