"""Native edgesort path search.

Derived from ``cotengra/pathfinders/path_edgesort.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning types, dispatch and partition progress guards.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..greedy import PathOptimizer
from ..tree import ContractionTree


class EdgeSortOptimizer(PathOptimizer):
    """A path optimizer that proceeds by contracting edges in sorted order, as
    is the default in the original `ncon` function. The path is thus specified
    entirely by the naming of the edges.

    Parameters
    ----------
    reverse : bool, optional
        If True, the edges are sorted in reverse order. The default is False.
    """

    def __init__(self, reverse: bool = False) -> None:
        self.reverse = reverse

    def search(
        self, inputs: Any, output: Any, size_dict: Any, **kwargs: Any
    ) -> ContractionTree:
        edge_path = sorted(
            (ix for ix in size_dict if ix not in output), reverse=self.reverse
        )

        from_path: Callable[..., ContractionTree] = ContractionTree.from_path
        return from_path(
            inputs,
            output,
            size_dict,
            edge_path=edge_path,
            **kwargs,
        )

    def __call__(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        memory_limit: Any = None,
        **kwargs: Any,
    ) -> tuple[tuple[int, int], ...]:
        tree = self.search(
            inputs,
            output,
            size_dict,
            **kwargs,
        )
        get_path: Callable[[], tuple[tuple[int, int], ...]] = tree.get_path
        return get_path()
