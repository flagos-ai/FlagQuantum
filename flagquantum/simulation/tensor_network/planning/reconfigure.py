"""Path presets and dispatch for the native cotengra-compatible planner.

Derived from ``cotengra/presets.py`` and ``cotengra/interface.py`` in
cotengra 0.8.3, Copyright (c) 2018-2025 Johnnie Gray and contributors,
licensed under Apache-2.0. Modifications: presets are restricted to the
native pure-Python optimal/greedy/auto surface, and unsupported
external solvers report explicit errors.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from importlib.util import find_spec
from threading import local
from typing import Any

from .greedy import (
    GreedyOptimizer,
    OptimalOptimizer,
    PathOptimizer,
    edge_path_to_linear,
    get_optimize_optimal,
)
from .hyper import HyperOptimizer
from .reusable import ReusableHyperOptimizer
from .tree import ContractionTree

__all__ = (
    "AutoOptimizer",
    "AutoHQOptimizer",
    "auto_optimize",
    "auto_hq_optimize",
    "OptimalOptimizer",
    "estimate_optimal_hardness",
    "find_path",
    "get_optimize_optimal",
)


def estimate_optimal_hardness(inputs: Any) -> float:
    r"""Estimate the runtime exponent of exact optimal contraction search.

    The runtime is approximately exponential in :math:`n^2 k^{0.5}`, where
    :math:`n` is the number of inputs and :math:`k` is their average degree.
    """
    n = len(inputs)
    k = sum(map(len, inputs)) / n
    return float(n**2 * k**0.5)


class AutoOptimizer(PathOptimizer):
    """Choose exact optimal planning for networks below the configured cutoff.

    Larger networks use the native hyper search with optional per-thread reuse.
    """

    def __init__(
        self,
        optimal_cutoff: float = 250,
        minimize: str = "combo",
        cache: bool = True,
        **hyperoptimizer_kwargs: Any,
    ) -> None:
        self.minimize = minimize
        self.optimal_cutoff = optimal_cutoff
        self._optimize_optimal_fn = get_optimize_optimal()

        self.kwargs = deepcopy(hyperoptimizer_kwargs)
        self.kwargs.setdefault("methods", ("random-greedy",))
        self.kwargs.setdefault("max_repeats", 128)
        self.kwargs.setdefault("max_time", "rate:1e9")
        self.kwargs.setdefault("optlib", "random")
        self.kwargs.setdefault("parallel", "auto")
        for name in ("simulated_annealing_opts", "slicing_opts", "slicing_reconf_opts"):
            self.kwargs.setdefault(name, None)
        reconf = self.kwargs.setdefault("reconf_opts", {})
        if reconf is not None:
            reconf.setdefault("subtree_size", 4)
            reconf.setdefault("maxiter", "auto")
            reconf.setdefault("maxiter_auto_cap", 128)
        self._optimizer_hyper_cls = ReusableHyperOptimizer if cache else HyperOptimizer
        self._local = local()

    def _get_optimizer_hyper_threadsafe(
        self,
    ) -> HyperOptimizer | ReusableHyperOptimizer:
        # An uncached optimizer's incumbent belongs to just one problem.
        if self._optimizer_hyper_cls is HyperOptimizer:
            return HyperOptimizer(minimize=self.minimize, **deepcopy(self.kwargs))
        if not hasattr(self._local, "optimizer"):
            self._local.optimizer = self._optimizer_hyper_cls(
                minimize=self.minimize, **self.kwargs
            )
        optimizer: ReusableHyperOptimizer = self._local.optimizer
        return optimizer

    def search(self, inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
        if estimate_optimal_hardness(inputs) < self.optimal_cutoff:
            ssa_path = self._optimize_optimal_fn(
                inputs,
                output,
                size_dict,
                use_ssa=True,
                minimize=self.minimize,
                **kwargs,
            )
            return ContractionTree.from_path(
                inputs,
                output,
                size_dict,
                ssa_path=ssa_path,
            )
        return self._get_optimizer_hyper_threadsafe().search(
            inputs,
            output,
            size_dict,
            **kwargs,
        )

    def __call__(self, inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
        if estimate_optimal_hardness(inputs) < self.optimal_cutoff:
            return self._optimize_optimal_fn(
                inputs,
                output,
                size_dict,
                use_ssa=False,
                minimize=self.minimize,
                **kwargs,
            )
        return self._get_optimizer_hyper_threadsafe()(
            inputs,
            output,
            size_dict,
            **kwargs,
        )


class AutoHQOptimizer(AutoOptimizer):
    """Use a higher exact cutoff and larger subtrees for reusable paths."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("optimal_cutoff", 650)
        kwargs.setdefault("max_time", "rate:1e8")
        kwargs.setdefault(
            "methods", ("greedy", "kahypar" if find_spec("kahypar") else "labels")
        )
        opts = kwargs.get("reconf_opts", {})
        if opts is not None:
            kwargs["reconf_opts"] = {
                "subtree_size": 8,
                "maxiter_auto_cap": 1024,
                **opts,
            }
        super().__init__(**kwargs)


@lru_cache(maxsize=2)
def _auto(high_quality: bool) -> AutoOptimizer:
    return AutoHQOptimizer() if high_quality else AutoOptimizer()


def auto_optimize(inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
    return _auto(False)(inputs, output, size_dict, **kwargs)


def auto_hq_optimize(inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
    return _auto(True)(inputs, output, size_dict, **kwargs)


def _find_path_explicit_path(inputs, output, size_dict, optimize):
    if isinstance(optimize, list):
        optimize = tuple(optimize)

    if optimize and isinstance(optimize[0], (str, int)):
        optimize = edge_path_to_linear(optimize, inputs)

    return optimize


def _find_path_preset(inputs, output, size_dict, optimize, **kwargs):
    if optimize in ("optimal", "dp", "dynamic-programming"):
        return OptimalOptimizer()(inputs, output, size_dict, **kwargs)
    if optimize == "optimal-outer":
        return OptimalOptimizer(search_outer=True)(
            inputs,
            output,
            size_dict,
            **kwargs,
        )
    if optimize in ("greedy", "eager", "opportunistic"):
        return GreedyOptimizer()(inputs, output, size_dict, **kwargs)
    if optimize == "auto":
        return auto_optimize(inputs, output, size_dict, **kwargs)
    if optimize == "auto-hq":
        return auto_hq_optimize(inputs, output, size_dict, **kwargs)
    if optimize in ("edgesort", "ncon"):
        from .path_edgesort import EdgeSortOptimizer

        return EdgeSortOptimizer()(inputs, output, size_dict, **kwargs)
    if optimize == "random":
        from .path_random import RandomOptimizer

        return RandomOptimizer(**kwargs)(inputs, output, size_dict)
    if optimize == "greedy-span":
        from .path_compressed_greedy import greedy_span

        return greedy_span(inputs, output, size_dict, **kwargs)
    if optimize == "greedy-compressed":
        from .path_compressed_greedy import greedy_compressed

        return greedy_compressed(inputs, output, size_dict, **kwargs)
    if optimize == "random-greedy-128":
        from .search import RandomGreedyOptimizer

        return RandomGreedyOptimizer(max_repeats=128, **kwargs)(
            inputs, output, size_dict
        )
    raise KeyError(
        f"preset {optimize!r} not found and can't check opt_einsum presets "
        "as its not installed."
    )


def find_path(inputs, output, size_dict, optimize="auto", **kwargs):
    """Find a contraction path for a contraction problem.

    ``optimize`` may be a supported preset, an explicit path, an edge
    elimination ordering, a callable/optimizer, or a ``ContractionTree``.
    """
    if isinstance(optimize, str):
        return _find_path_preset(
            inputs,
            output,
            size_dict,
            optimize,
            **kwargs,
        )
    if isinstance(optimize, ContractionTree):
        return optimize.get_path()
    if isinstance(optimize, (tuple, list)):
        return _find_path_explicit_path(
            inputs,
            output,
            size_dict,
            optimize,
        )
    return optimize(inputs, output, size_dict, **kwargs)
