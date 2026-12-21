"""Greedy and random-greedy hyper trials.

Derived from ``cotengra/pathfinders/path_greedy.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Hashable, Mapping, Sequence

from ..greedy import optimize_greedy
from ..partition import jitter_dict
from ..registry import register_hyper_function
from ..tree import ContractionTree

ssa_greedy_optimize = functools.partial(optimize_greedy, use_ssa=True)


def trial_greedy(
    inputs: Sequence[Sequence[Hashable]],
    output: Sequence[Hashable],
    size_dict: Mapping[Hashable, int],
    random_strength: float = 0.0,
    temperature: float = 0.0,
    costmod: float = 1.0,
    seed: int | None = None,
) -> ContractionTree:
    """Run one cotengra-compatible greedy hyper trial."""

    rng = random.Random(seed) if seed is not None else None
    if random_strength != 0.0:
        greedy_size_dict: Mapping[Hashable, int | float] = jitter_dict(
            size_dict,
            random_strength,
            seed=rng,
        )
    else:
        greedy_size_dict = size_dict

    ssa_path = optimize_greedy(
        inputs,
        output,
        greedy_size_dict,
        costmod=costmod,
        temperature=temperature,
        use_ssa=True,
        seed=rng,
    )
    return ContractionTree.from_ssa_path(
        inputs,
        output,
        size_dict,
        ssa_path,
    )


register_hyper_function(
    "greedy",
    trial_greedy,
    {
        "random_strength": {"type": "FLOAT_EXP", "min": 0.001, "max": 1.0},
        "temperature": {"type": "FLOAT_EXP", "min": 0.001, "max": 1.0},
        "costmod": {"type": "FLOAT", "min": 0.1, "max": 4.0},
    },
    {},
)
register_hyper_function(
    "random-greedy",
    trial_greedy,
    {
        "temperature": {"type": "FLOAT_EXP", "min": 0.001, "max": 0.1},
        "costmod": {"type": "FLOAT", "min": 0.5, "max": 3.0},
    },
    {"random_strength": 0.0},
)
