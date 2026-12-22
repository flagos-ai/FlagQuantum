"""Common path construction, simplification and conversion routines.

Derived from ``cotengra/pathfinders/path_basic.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from typing import Any

from .. import oe
from ..cost import (
    compute_contracted,
    compute_flops,
    compute_simplified,
    compute_size,
    is_simplifiable,
)
from ..greedy import (
    DEFAULT_MAX_NEIGHBORS,
    ContractionProcessor,
    GreedyOptimizer,
    OptimalOptimizer,
    compute_con_cost_combo,
    compute_con_cost_flops,
    compute_con_cost_limit,
    compute_con_cost_max,
    compute_con_cost_size,
    compute_con_cost_write,
    edge_path_to_linear,
    edge_path_to_ssa,
    get_optimize_greedy,
    get_optimize_optimal,
    is_ssa_path,
    linear_to_ssa,
    optimize_greedy,
    optimize_optimal,
    parse_minimize_for_optimal,
    ssa_to_linear,
)
from ..reusable import ReusableRandomGreedyOptimizer
from ..search import (
    RandomGreedyOptimizer,
    get_optimize_random_greedy_track_flops,
    optimize_random_greedy_track_flops,
)


def optimize_simplify(
    inputs: Any, output: Any, size_dict: Any, use_ssa: bool = False
) -> list[tuple[int, ...]] | list[list[int]]:
    """Return only simplification steps, retaining the original input count."""
    cp = ContractionProcessor(inputs, output, size_dict)
    cp.simplify()
    if use_ssa:
        return cp.ssa_path
    return ssa_to_linear(cp.ssa_path, len(inputs))


class EnsureInputsOutputAreSequence:
    def __init__(self, f: Any) -> None:
        self.f = f

    def __call__(self, inputs: Any, output: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(inputs[0], (tuple, list)):
            inputs = tuple(map(tuple, inputs))
        if not isinstance(output, (tuple, list)):
            output = tuple(output)
        return self.f(inputs, output, *args, **kwargs)


PathOptimizer = oe.PathOptimizer


__all__ = [
    "ContractionProcessor",
    "GreedyOptimizer",
    "OptimalOptimizer",
    "PathOptimizer",
    "edge_path_to_ssa",
    "edge_path_to_linear",
    "linear_to_ssa",
    "ssa_to_linear",
    "is_ssa_path",
    "get_optimize_greedy",
    "get_optimize_optimal",
    "optimize_greedy",
    "optimize_optimal",
    "parse_minimize_for_optimal",
    "compute_con_cost_combo",
    "compute_con_cost_flops",
    "compute_con_cost_limit",
    "compute_con_cost_max",
    "compute_con_cost_write",
    "compute_con_cost_size",
    "DEFAULT_MAX_NEIGHBORS",
    "compute_flops",
    "compute_size",
    "compute_simplified",
    "compute_contracted",
    "is_simplifiable",
    "RandomGreedyOptimizer",
    "optimize_random_greedy_track_flops",
    "get_optimize_random_greedy_track_flops",
    "ReusableRandomGreedyOptimizer",
    "optimize_simplify",
    "EnsureInputsOutputAreSequence",
]
