"""Search for reusable multi-configuration contraction trees.

Derived from ``cotengra/hyperoptimizers/hyper.py`` in cotengra 0.8.3,
Copyright (c) 2018-2025 Johnnie Gray and contributors, licensed under Apache-2.0.
Modifications: rebuild trial trees with explicit variables and an executable
objective instead of mutating the class and calling undefined setters.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from typing import Any

from .hyper import ComputeScore, HyperOptimizer
from .multi import ContractionTreeMulti
from .multi_cost import MultiObjective, MultiObjectiveUniform


class _MultiTrial:
    def __init__(self, fn: Any, labels: Any, objective: MultiObjective) -> None:
        self.fn = fn
        self.labels = labels
        self.objective = objective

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


class HyperMultiOptimizer(HyperOptimizer):
    """Optimize estimated cost for a set of varying tensor indices."""

    multicontraction = True

    def __init__(
        self,
        varmults: Any = (),
        numconfigs: int | None = None,
        *,
        minimize: MultiObjective | None = None,
        **kwargs: Any,
    ) -> None:
        self.varmults = tuple(dict.fromkeys(varmults))
        if minimize is None:
            minimize = MultiObjectiveUniform(1 if numconfigs is None else numconfigs)
        if not isinstance(minimize, MultiObjective):
            raise TypeError("Expected a multi-configuration objective")
        if numconfigs is not None and numconfigs != minimize.num_configs:
            raise ValueError("numconfigs conflicts with objective")
        self.numconfigs = minimize.num_configs
        for option in ("slicing_opts", "slicing_reconf_opts"):
            if kwargs.get(option) not in (None, "auto"):
                raise ValueError("Use varmults for multi-configuration variables")
        super().__init__(minimize=minimize, **kwargs)

    def setup(
        self, inputs: Any, output: Any, size_dict: Any
    ) -> tuple[ComputeScore, tuple[Any, Any, Any]]:
        if not set(self.varmults).issubset(ix for term in inputs for ix in term):
            raise ValueError("Unknown configuration variable")
        fn, args = super().setup(inputs, output, size_dict)
        fn.fn = _MultiTrial(fn.fn, self.varmults, self.objective)
        return fn, args
