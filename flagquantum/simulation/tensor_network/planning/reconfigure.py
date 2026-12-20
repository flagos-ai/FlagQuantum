"""Path presets and dispatch for the native cotengra-compatible planner.

Derived from ``cotengra/presets.py`` and ``cotengra/interface.py`` in
cotengra 0.8.3, Copyright (c) 2018-2025 Johnnie Gray and contributors,
licensed under Apache-2.0. Modifications: presets are restricted to the
native pure-Python optimal/greedy/auto surface, and unsupported
hyper-optimization and external solvers report explicit errors.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from .greedy import (
    GreedyOptimizer,
    OptimalOptimizer,
    PathOptimizer,
    edge_path_to_linear,
    get_optimize_optimal,
)
from .tree import ContractionTree

__all__ = (
    "AutoOptimizer",
    "OptimalOptimizer",
    "estimate_optimal_hardness",
    "find_path",
    "get_optimize_optimal",
)


def estimate_optimal_hardness(inputs):
    r"""Estimate the runtime exponent of exact optimal contraction search.

    The runtime is approximately exponential in :math:`n^2 k^{0.5}`, where
    :math:`n` is the number of inputs and :math:`k` is their average degree.
    """
    n = len(inputs)
    k = sum(map(len, inputs)) / n
    return n**2 * k**0.5


class AutoOptimizer(PathOptimizer):
    """Choose exact optimal planning for networks below the configured cutoff.

    This native port does not include the external hyper-optimization fallback
    used above the cutoff. Such networks are explicitly rejected.
    """

    def __init__(
        self,
        optimal_cutoff=250,
        minimize="combo",
        cache=True,
        **hyperoptimizer_kwargs,
    ):
        self.minimize = minimize
        self.optimal_cutoff = optimal_cutoff
        self._optimize_optimal_fn = get_optimize_optimal()

        self.kwargs = dict(hyperoptimizer_kwargs)
        self.kwargs.setdefault("methods", ("random-greedy",))
        self.kwargs.setdefault("max_repeats", 128)
        self.kwargs.setdefault("max_time", "rate:1e9")
        self.kwargs.setdefault("optlib", "sses")
        self.kwargs.setdefault("parallel", "auto")
        reconf_opts = self.kwargs.setdefault("reconf_opts", {})
        reconf_opts.setdefault("subtree_size", 4)
        reconf_opts.setdefault("maxiter", "auto")
        reconf_opts.setdefault("maxiter_auto_cap", 128)

        self._optimizer_hyper_cls = None
        self._hyperoptimizers_by_thread = {}

    def _get_optimizer_hyper_threadsafe(self):
        raise NotImplementedError(
            "AutoOptimizer's hyper-optimization fallback is not available "
            "in the native pure-Python planning core."
        )

    def search(self, inputs, output, size_dict, **kwargs):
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
        else:
            return self._get_optimizer_hyper_threadsafe().search(
                inputs,
                output,
                size_dict,
                **kwargs,
            )

    def __call__(self, inputs, output, size_dict, **kwargs):
        if estimate_optimal_hardness(inputs) < self.optimal_cutoff:
            return self._optimize_optimal_fn(
                inputs,
                output,
                size_dict,
                use_ssa=False,
                minimize=self.minimize,
                **kwargs,
            )
        else:
            return self._get_optimizer_hyper_threadsafe()(
                inputs,
                output,
                size_dict,
                **kwargs,
            )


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
        return AutoOptimizer()(inputs, output, size_dict, **kwargs)
    if optimize in ("auto-hq", "edgesort", "ncon"):
        raise NotImplementedError(
            f"Optimizer preset {optimize!r} is not available in the native "
            "pure-Python planning core."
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
