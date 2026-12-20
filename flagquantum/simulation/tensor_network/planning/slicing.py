"""Index-slicing search derived from cotengra 0.8.3.

Derived from ``cotengra/slicer.py`` in cotengra 0.8.3, Copyright
(c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: reduced to the native planning tree/cost types and package
layout. See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Hashable
from typing import Any

from .cost import ContractionCosts, get_slice_objective
from .plot import plot_slicings, plot_slicings_alt
from .tree_meta import TreeState


def _get_rng(seed: Any = None) -> Any:
    if seed is None or seed is random:
        return random
    if isinstance(seed, random.Random):
        return seed
    return random.Random(seed)


class SliceFinder:
    """Search for indices whose removal meets memory/cost targets."""

    plot_slicings = plot_slicings
    plot_slicings_alt = plot_slicings_alt

    def __init__(
        self,
        tree_or_info: Any = None,
        target_size: int | None = None,
        target_overhead: float | None = None,
        target_slices: int | None = None,
        temperature: float = 0.01,
        minimize: str | Any = "flops",
        allow_outer: bool | str = True,
        seed: int | random.Random | None = None,
        *,
        tree: TreeState | None = None,
    ) -> None:
        if all(
            target is None for target in (target_size, target_overhead, target_slices)
        ):
            raise ValueError(
                "You need to specify at least one of `target_size`, "
                "`target_overhead` or `target_slices`."
            )

        if tree is not None:
            if tree_or_info is not None:
                raise TypeError("Specify only one of tree and tree_or_info")
            tree_or_info = tree
        if tree_or_info is None:
            raise TypeError("A contraction tree or PathInfo is required")
        self.info = tree_or_info
        if hasattr(tree_or_info, "contraction_cost_rows"):
            self.tree = tree_or_info
        else:
            from .tree import ContractionTree

            self.tree = ContractionTree.from_info(tree_or_info)
        self.cost0 = ContractionCosts.from_contraction_tree(self.tree)
        if allow_outer == "only":
            self.forbidden: Any = set(self.cost0.size_dict) - set(self.tree.output)
        elif allow_outer:
            self.forbidden = ()
        else:
            self.forbidden = set(self.tree.output)

        self.costs: dict[frozenset[Hashable], ContractionCosts] = {
            frozenset(): self.cost0
        }
        self.temperature = temperature
        self.rng = _get_rng(seed)
        self.target_size = target_size
        self.target_overhead = target_overhead
        self.target_slices = target_slices
        self.minimize = get_slice_objective(minimize)

    def _maybe_default(self, attribute: str, value: Any) -> Any:
        return getattr(self, attribute) if value is None else value

    def best(
        self,
        k: int | None = None,
        target_size: int | None = None,
        target_overhead: float | None = None,
        target_slices: int | None = None,
    ) -> Any:
        target_size = self._maybe_default("target_size", target_size)
        target_overhead = self._maybe_default("target_overhead", target_overhead)
        target_slices = self._maybe_default("target_slices", target_slices)

        size_specified = target_size is not None
        overhead_specified = target_overhead is not None
        slices_specified = target_slices is not None

        valid = filter(
            lambda item: (
                (not size_specified or item[1].size <= target_size)
                and (not overhead_specified or item[1].overhead <= target_overhead)
                and (not slices_specified or item[1].nslices >= target_slices)
            ),
            self.costs.items(),
        )

        if size_specified or slices_specified:

            def best_score(item: Any) -> tuple[int | float, int, int | float]:
                return (
                    item[1].total_flops,
                    item[1].nslices,
                    item[1].size,
                )

        else:

            def best_score(item: Any) -> tuple[int | float, int, int | float]:
                return (
                    item[1].size,
                    item[1].total_flops,
                    item[1].nslices,
                )

        if k is None:
            return min(valid, key=best_score)
        return sorted(valid, key=best_score)[:k]

    def trial(
        self,
        target_size: int | None = None,
        target_overhead: float | None = None,
        target_slices: int | None = None,
        temperature: float | None = None,
    ) -> ContractionCosts:
        temperature = self._maybe_default("temperature", temperature)
        target_size = self._maybe_default("target_size", target_size)
        target_overhead = self._maybe_default("target_overhead", target_overhead)
        target_slices = self._maybe_default("target_slices", target_slices)

        size_specified = target_size is not None
        overhead_specified = target_overhead is not None
        slices_specified = target_slices is not None

        sliced: frozenset[Hashable] = frozenset()
        cost = self.costs[sliced]
        already_satisfied = (
            (size_specified and cost.size <= target_size)
            or (overhead_specified and cost.overhead > target_overhead)
            or (slices_specified and cost.nslices >= target_slices)
        )

        while not already_satisfied:
            index = max(
                cost.size_dict,
                key=lambda candidate: (
                    self.minimize.score_slice_index(cost, candidate)
                    - temperature * math.log(-math.log(self.rng.random()))
                    - (0 if candidate not in self.forbidden else float("inf"))
                ),
            )
            if index in self.forbidden:
                raise RuntimeError("Ran out of valid indices to slice.")

            next_sliced = sliced | frozenset((index,))
            try:
                next_cost = self.costs[next_sliced]
            except KeyError:
                next_cost = self.costs[next_sliced] = cost.remove(index)

            if overhead_specified and next_cost.overhead > target_overhead:
                break

            sliced = next_sliced
            cost = next_cost

            if slices_specified and cost.nslices >= target_slices:
                break
            if size_specified and cost.size <= target_size:
                break

        return cost

    def search(
        self,
        max_repeats: int = 16,
        temperature: float | None = None,
        target_size: int | None = None,
        target_overhead: float | None = None,
        target_slices: int | None = None,
    ) -> tuple[frozenset[Hashable], ContractionCosts]:
        for _ in range(max_repeats):
            self.trial(
                target_overhead=target_overhead,
                target_slices=target_slices,
                target_size=target_size,
                temperature=temperature,
            )
        result: tuple[frozenset[Hashable], ContractionCosts] = self.best(
            target_overhead=target_overhead,
            target_slices=target_slices,
            target_size=target_size,
        )
        return result
