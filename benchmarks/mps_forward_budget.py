"""Evaluate dispatch overhead at every prefix of two validated forward runs.

Inputs include plan construction once and each synchronized call in order.
Callers must validate input equality and numerical parity before comparing
timings. This diagnostic does not test a release baseline.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import accumulate

from flagquantum.simulation.mps.forward_planner import ForwardCosts


def _curve(setup: float, times: Sequence[float]) -> list[float]:
    if type(setup) not in (float, int) or not 0 <= setup < math.inf:
        raise ValueError("Expected finite, nonnegative plan time")
    if not len(times) or any(
        type(t) not in (int, float) or not 0 < t < math.inf for t in times
    ):
        raise ValueError("Expected positive finite forward samples")
    totals = list(accumulate(times, initial=setup))[1:]
    if not math.isfinite(totals[-1]):
        raise ValueError("Overflow in cumulative timing")
    return totals


def evaluate_budgets(
    costs: ForwardCosts,
    *,
    short_setup: float,
    short_samples: Sequence[float],
    graph_setup: float,
    graph_samples: Sequence[float],
) -> dict:
    """Compare to the faster full job, preserving spikes and repeated crossings."""
    short = _curve(short_setup, short_samples)
    graph = _curve(graph_setup, graph_samples)
    if len(short) != len(graph):
        raise ValueError("Different call counts")
    last_loss = 0
    predicted = None
    ratios = []
    violations = []
    for count, (a, b) in enumerate(zip(short, graph, strict=True), 1):
        if b > a:
            last_loss = count
        use_graph = costs.use_graph(count)
        if use_graph and predicted is None:
            predicted = count
        ratio = (b if use_graph else a) / min(a, b)
        if not math.isfinite(ratio):
            raise ValueError("Overflow in timing ratio")
        ratios.append(ratio)
        if ratio > 1.05:
            violations.append(count)
    return dict(
        switch=predicted,
        crossover=last_loss + 1 if last_loss < len(short) else None,
        regret=ratios,
        over_five_percent=violations,
    )
