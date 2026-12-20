"""Compose objective, conversion and refinement stages for hyper search.

Derived from ``cotengra/hyperoptimizers/hyper.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: native planning, typed registration and validation.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from typing import Any

from .compressed_tree import ContractionTreeCompressed
from .multi import ContractionTreeMulti
from .multi_cost import MultiObjective, MultiObjectiveUniform
from .tree import ContractionTree


class TrialConvertTree:
    """Convert between native exact and compressed trees, preserving path order."""

    def __init__(self, trial_fn: Any, cls: type[ContractionTree]) -> None:
        self.trial_fn = trial_fn
        self.cls = cls

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial: dict[str, Any] = self.trial_fn(*args, **kwargs)
        tree = trial["tree"]
        if type(tree) is self.cls:
            return trial
        if self.cls is ContractionTreeCompressed:
            path = tree.get_ssa_path()
            tree.__class__ = self.cls
            tree.set_surface_order_from_path(path)
        else:
            tree.__class__ = self.cls
        return trial


class TrialSetObjective:
    """Attach a scoring objective to the generated tree."""

    def __init__(
        self, trial_fn: Any, objective: Any, compressed: bool | None = None
    ) -> None:
        if compressed is not None:
            trial_fn = TrialConvertTree(
                trial_fn, ContractionTreeCompressed if compressed else ContractionTree
            )
        self.trial_fn = trial_fn
        self.objective = objective

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial: dict[str, Any] = self.trial_fn(*args, **kwargs)
        trial["tree"].set_default_objective(self.objective)
        return trial


class TrialTreeMulti:
    """Build the configuration dependencies before evaluating a multi trial."""

    def __init__(
        self,
        trial_fn: Any,
        varmults: Any,
        numconfigs: int,
        *,
        objective: MultiObjective | None = None,
    ) -> None:
        self.fn = trial_fn
        self.labels = tuple(dict.fromkeys(varmults))
        self.objective = (
            objective if objective is not None else MultiObjectiveUniform(numconfigs)
        )
        if self.objective.num_configs != numconfigs:
            raise ValueError("numconfigs conflicts with objective")

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial: dict[str, Any] = self.fn(*args, **kwargs)
        tree = trial["tree"]
        if tree.sliced_inds:
            raise ValueError(
                "Configuration variables and additional slicing cannot be combined"
            )
        trial["tree"] = ContractionTreeMulti.from_path(
            tree.inputs,
            tree.output,
            tree.size_dict,
            path=tree.get_path(),
            sliced_inds=self.labels,
            objective=self.objective,
        )
        for name in ("write", "size", "flops"):
            trial.pop(name, None)
        return trial


class _Refinement:
    """Retain the initial counters once for a chain of refinements."""

    def __init__(self, trial_fn: Any, **opts: Any) -> None:
        self.trial_fn = trial_fn
        self.opts = opts

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial: dict[str, Any] = self.trial_fn(*args, **kwargs)
        tree = trial["tree"]
        for k, v in tree.contract_stats().items():
            trial.setdefault("original_" + k, v)
        self.apply(tree)
        trial.update(tree.contract_stats())
        return trial

    def apply(self, tree: Any) -> None:
        raise NotImplementedError


class SlicedTrialFn(_Refinement):
    def apply(self, tree: Any) -> None:
        tree.slice_(**self.opts)


class SimulatedAnnealingTrialFn(_Refinement):
    def apply(self, tree: Any) -> None:
        tree.simulated_anneal_(**self.opts)


class ReconfTrialFn(_Refinement):
    def __init__(
        self, trial_fn: Any, forested: bool = False, parallel: Any = False, **opts: Any
    ) -> None:
        self.forested = forested
        if forested:
            opts["parallel"] = parallel
        elif parallel:
            raise ValueError("parallel requires forested slicing or reconfiguration")
        super().__init__(trial_fn, **opts)

    def apply(self, tree: Any) -> None:
        if self.forested:
            tree.subtree_reconfigure_forest_(**self.opts)
        else:
            tree.subtree_reconfigure_(**self.opts)
        tree.already_optimized.clear()


class SlicedReconfTrialFn(ReconfTrialFn):
    def apply(self, tree: Any) -> None:
        if self.forested:
            tree.slice_and_reconfigure_forest_(**self.opts)
        else:
            tree.slice_and_reconfigure_(**self.opts)
        tree.already_optimized.clear()


class CompressedReconfTrial(_Refinement):
    def __init__(self, trial_fn: Any, minimize: Any = None, **opts: Any) -> None:
        super().__init__(trial_fn, minimize=minimize, **opts)

    def apply(self, tree: Any) -> None:
        tree.windowed_reconfigure_(**self.opts)
