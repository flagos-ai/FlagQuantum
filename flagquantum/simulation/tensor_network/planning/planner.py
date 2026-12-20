"""High-level CPU planning API for FlagQuantum tensor networks."""

from __future__ import annotations

import random
from collections.abc import Hashable
from dataclasses import dataclass

from .cost import ContractionCosts
from .graph import ContractionProblem
from .greedy import (
    DEFAULT_MAX_NEIGHBORS,
    greedy_ssa_path,
    ssa_to_linear,
)
from .slicing import SliceFinder
from .tree import ContractionTree, TreeStats


@dataclass(frozen=True)
class SlicingConfig:
    target_size: int | None = None
    target_overhead: float | None = None
    target_slices: int | None = None
    temperature: float = 0.0
    minimize: str = "flops"
    allow_outer: bool | str = True
    max_repeats: int = 16
    seed: int | random.Random | None = 0


@dataclass(frozen=True)
class ContractionPlan:
    """A complete, execution-agnostic contraction and slicing plan."""

    ssa_path: tuple[tuple[int, ...], ...]
    path: tuple[tuple[int, ...], ...]
    stats: TreeStats
    sliced_indices: tuple[Hashable, ...]
    sliced_shape: tuple[int, ...]
    nslices: int
    sliced_costs: ContractionCosts | None = None

    @property
    def total_flops(self) -> int:
        if self.sliced_costs is not None:
            return self.sliced_costs.total_flops
        return self.stats.flops

    @property
    def peak_size(self) -> int | float:
        if self.sliced_costs is not None:
            return self.sliced_costs.size
        return self.stats.size

    @property
    def overhead(self) -> float:
        if self.sliced_costs is not None:
            return self.sliced_costs.overhead
        return 1.0


def _ordered_sliced_indices(
    indices: frozenset[Hashable],
    output: tuple[Hashable, ...],
    size_dict: dict[Hashable, int],
) -> tuple[Hashable, ...]:
    output_set = set(output)
    try:
        return tuple(
            sorted(indices, key=lambda label: (label not in output_set, label))
        )
    except TypeError:
        order = {label: position for position, label in enumerate(size_dict)}
        return tuple(sorted(indices, key=order.__getitem__))


def plan_greedy(
    problem: ContractionProblem,
    *,
    costmod: float = 1.0,
    temperature: float = 0.0,
    seed: int | random.Random | None = None,
    max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
    simplify: bool = True,
    slicing: SlicingConfig | None = None,
) -> ContractionPlan:
    """Build a greedy path and, optionally, a cotengra-compatible slicing plan."""

    ssa_path = greedy_ssa_path(
        problem,
        costmod=costmod,
        temperature=temperature,
        seed=seed,
        max_neighbors=max_neighbors,
        simplify=simplify,
    )
    tree = ContractionTree.from_ssa_path(
        problem.inputs,
        problem.output,
        problem.size_dict,
        ssa_path,
    )
    stats = tree.contract_stats()
    path = tuple(
        tuple(step)
        for step in ssa_to_linear(ssa_path, problem.n_inputs)
    )

    if slicing is None:
        return ContractionPlan(
            ssa_path=ssa_path,
            path=path,
            stats=stats,
            sliced_indices=(),
            sliced_shape=(),
            nslices=1,
        )

    finder = SliceFinder(
        tree,
        target_size=slicing.target_size,
        target_overhead=slicing.target_overhead,
        target_slices=slicing.target_slices,
        temperature=slicing.temperature,
        minimize=slicing.minimize,
        allow_outer=slicing.allow_outer,
        seed=slicing.seed,
    )
    selected, costs = finder.search(max_repeats=slicing.max_repeats)
    ordered = _ordered_sliced_indices(
        selected, problem.output, dict(problem.size_dict)
    )
    return ContractionPlan(
        ssa_path=ssa_path,
        path=path,
        stats=stats,
        sliced_indices=ordered,
        sliced_shape=tuple(problem.size_dict[label] for label in ordered),
        nslices=costs.nslices,
        sliced_costs=costs,
    )
