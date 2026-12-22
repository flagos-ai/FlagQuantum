"""Check the interval planner against direct, gate-by-gate accounting."""

from types import SimpleNamespace

import pytest

from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
    _choose,
    select,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("wires", [(-1,), (24,), (-1, 0), (24, 0), (0, -1), (0, 24)])
def test_invalid_endpoint(wires):
    gate = SimpleNamespace(
        name="ry" if len(wires) == 1 else "cx",
        wires=wires,
        params={"theta": 0.5} if len(wires) == 1 else {},
        matrix=None,
        metadata={},
    )
    ir = SimpleNamespace(
        n_wires=24, instructions=(gate,), measurements=(), observables=()
    )
    assert select(ir, wide=True) is None


def _direct(n, gates, wide):
    choices = []
    for left in range(max(10, n - 16), min(16, n - 10) + 1):
        sizes = (1 << left, 1 << (n - left))
        for start in (range(1, n - left - 3) if wide else (0,)):
            region = range(start, start + left)
            paths, cost = 1, 0
            for gate in gates:
                cost += paths * sizes[int(gate[-1] not in region)]
                if (gate[0] in region) != (gate[-1] in region):
                    cost += paths * sum(sizes)
                    paths *= 2
            cost += paths * sum(sizes)
            if paths <= (256 if wide else 16) and cost <= 1 << (n + 2 * wide):
                key = (paths, sum(sizes), cost) if wide else (cost,)
                choices.append((key, left, paths, n - start - left if wide else 0))
    return min(choices, key=lambda item: item[0])[1:] if choices else None


@pytest.mark.parametrize("n", range(24, 31))
@pytest.mark.parametrize("wide", [False, True])
def test_cost_at_repeated_crossings(n, wide):
    for count in (0, 1, 4, 5, 8, 9):
        for edge in ((0, n - 1), (n - 1, 9), (9, n - 1)):
            gates = ((0,),) * 63 + (edge,) * count + ((n - 1,),) * (193 - count)
            plan = _choose(n, gates, wide)
            actual = (plan.split, plan.paths, plan.tail) if plan else None
            assert actual == _direct(n, gates, wide)
