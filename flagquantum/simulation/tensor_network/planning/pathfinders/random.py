"""Native random path search.

Derived from ``cotengra/pathfinders/path_random.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning types, dispatch and partition progress guards.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..greedy import PathOptimizer
from ..tree import ContractionTree
from ..utils import get_rng


class RandomOptimizer(PathOptimizer):
    """A fully random pathfinder, that randomly selects pairs of tensors to
    contract (even if they are not connected). This is useful for testing
    purposes, and as a baseline for comparison with other pathfinders.

    Parameters
    ----------
    seed : None, int or random.Random, optional
        Random seed. If None, a random seed is selected. Default is None.
    """

    def __init__(self, seed: Any = None) -> None:
        self.rng = get_rng(seed)

    def __call__(
        self, inputs: Any, outputs: Any, size_dict: Any, memory_limit: Any = None
    ) -> list[tuple[int, int]]:
        count = len(inputs)
        path = []
        for last in range(count - 1, 0, -1):
            i = j = self.rng.randint(0, last)
            while j == i:
                j = self.rng.randint(0, last)
            path.append((i, j))
        return path

    def search(self, inputs: Any, outputs: Any, size_dict: Any) -> ContractionTree:
        from_path: Callable[..., ContractionTree] = ContractionTree.from_path
        return from_path(
            inputs,
            outputs,
            size_dict,
            path=self(inputs, outputs, size_dict),
        )


def trial_random(
    inputs: Any, output: Any, size_dict: Any, seed: Any = None
) -> ContractionTree:
    return RandomOptimizer(seed).search(inputs, output, size_dict)
