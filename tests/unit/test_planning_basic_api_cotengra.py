"""Native path entry points and partial paths."""

import pytest

from flagquantum.simulation.tensor_network import planning as p
from flagquantum.simulation.tensor_network.planning.pathfinders import (
    basic as path_basic,
)
from flagquantum.simulation.tensor_network.planning.pathfinders import (
    solvers as path_solvers,
)

pytestmark = pytest.mark.unit

SIZES = dict.fromkeys("abcde", 2)


@pytest.mark.parametrize(
    "first,ssa,linear", [("aa", [(0,)], [[0]]), ("ab", [(1, 0)], [[0, 1]])]
)
def test_partial_simplification(first, ssa, linear):
    inputs = (first, "ab", "bc", "cd", "de")
    assert p.optimize_simplify(inputs, "e", SIZES, use_ssa=True) == ssa
    assert p.optimize_simplify(inputs, "e", SIZES) == linear
    assert p.ssa_to_linear(ssa, len(inputs)) == linear
    assert p.ssa_to_linear(p.linear_to_ssa(linear, len(inputs)), len(inputs)) == linear


@pytest.mark.parametrize(
    "opt", [p.greedy_optimize, p.optimal_optimize, p.optimal_outer_optimize]
)
def test_path_presets(opt):
    inputs = ("ab", "bc", "cd", "de")
    path = opt(inputs, "ae", SIZES)
    assert len(path) == 3
    assert path_basic.ssa_to_linear(p.linear_to_ssa(path)) == [
        sorted(pair) for pair in path
    ]


@pytest.mark.parametrize(
    "name,solver,seconds",
    [("quickbb", "QuickBBOptimizer", 60), ("flowcutter", "FlowCutterOptimizer", 10)],
)
def test_solver_entry_points(monkeypatch, name, solver, seconds):
    args = (("ab", "bc"), "ac", SIZES)

    def factory(max_time, seed):
        return lambda *problem: (max_time, seed, problem)

    monkeypatch.setattr(path_solvers, solver, factory)
    optimize = getattr(p, "optimize_" + name)
    assert optimize(*args) == (seconds, None, args)
    assert optimize(*args, max_time=3, seed=5) == (3, 5, args)
