"""Path presets and dispatch for the native cotengra-compatible planner.

Derived from ``cotengra/presets.py`` and ``cotengra/interface.py`` in
cotengra 0.8.3, Copyright (c) 2018-2025 Johnnie Gray and contributors,
licensed under Apache-2.0. Modifications: native optimizer dispatch and lazy opt_einsum integration.
See ``docs/reference/UPSTREAM_SOFTWARE.md``.
"""

from __future__ import annotations

from functools import lru_cache, partial
from threading import local
from typing import Any

from .greedy import (
    GreedyOptimizer,
    OptimalOptimizer,
    PathOptimizer,
    get_optimize_optimal,
)
from .hyper import HyperCompressedOptimizer, HyperOptimizer
from .hyper_defaults import (
    get_default_hq_methods,
    get_default_optlib,
    get_default_optlib_eco,
)
from .oe import get_path_fn, opt_einsum_installed, register_path_fn
from .parallel import copy_search_options
from .pathfinders.compressed_greedy import (
    greedy_compressed,
    greedy_span,
    trial_greedy_compressed,
    trial_greedy_span,
)
from .pathfinders.edgesort import EdgeSortOptimizer
from .pathfinders.random import RandomOptimizer
from .pathfinders.solvers import FlowCutterOptimizer, QuickBBOptimizer
from .reusable import ReusableHyperOptimizer
from .search import RandomGreedyOptimizer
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

        self.kwargs = copy_search_options(hyperoptimizer_kwargs)
        self.kwargs.setdefault("methods", ("random-greedy",))
        self.kwargs.setdefault("max_repeats", 128)
        self.kwargs.setdefault("max_time", "rate:1e9")
        self.kwargs.setdefault("optlib", get_default_optlib_eco())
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
            return HyperOptimizer(
                minimize=self.minimize, **copy_search_options(self.kwargs)
            )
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

    def __call__(
        self,
        inputs: Any,
        output: Any,
        size_dict: Any,
        memory_limit: Any = None,
        **kwargs: Any,
    ) -> Any:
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
        kwargs.setdefault("methods", get_default_hq_methods())
        kwargs.setdefault("optlib", get_default_optlib())
        opts = kwargs.get("reconf_opts", {})
        if opts is not None:
            kwargs["reconf_opts"] = {
                "subtree_size": 8,
                "maxiter_auto_cap": 1024,
                **opts,
            }
        super().__init__(**kwargs)


@lru_cache(maxsize=None)
def get_auto_optimizer() -> AutoOptimizer:
    return AutoOptimizer()


@lru_cache(maxsize=None)
def get_auto_hq_optimizer() -> AutoHQOptimizer:
    return AutoHQOptimizer()


def auto_optimize_tree(inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
    return get_auto_optimizer().search(inputs, output, size_dict, **kwargs)


def auto_optimize_hq_tree(
    inputs: Any, output: Any, size_dict: Any, **kwargs: Any
) -> Any:
    return get_auto_hq_optimizer().search(inputs, output, size_dict, **kwargs)


def auto_optimize(inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
    return get_auto_optimizer()(inputs, output, size_dict, **kwargs)


def auto_hq_optimize(inputs: Any, output: Any, size_dict: Any, **kwargs: Any) -> Any:
    return get_auto_hq_optimizer()(inputs, output, size_dict, **kwargs)


_PRESETS_PATH: dict[str, Any] = {}
_PRESETS_TREE: dict[str, Any] = {}
_COMPRESSED_PRESETS: set[str] = set()
_preset_revision = 0


def preset_revision() -> int:
    return _preset_revision


def register_preset(
    preset: Any,
    optimizer: Any,
    optimizer_tree: Any = None,
    register_opt_einsum: bool | str = "auto",
    compressed: bool = False,
) -> None:
    """Register aliases together and invalidate cached path lookups."""
    global _preset_revision
    names = (preset,) if isinstance(preset, str) else tuple(preset)
    if register_opt_einsum and opt_einsum_installed:

        if optimizer is not None:
            for name in names:
                try:
                    register_path_fn(name, optimizer)
                except KeyError:
                    continue
    for name in names:
        if optimizer is not None:
            _PRESETS_PATH[name] = optimizer
            _PRESETS_TREE.pop(name, None)
        if optimizer_tree is not None:
            _PRESETS_TREE[name] = optimizer_tree
        if compressed:
            _COMPRESSED_PRESETS.add(name)
        else:
            _COMPRESSED_PRESETS.discard(name)
    _preset_revision += 1


def preset_to_optimizer(preset: str) -> Any:
    if preset in _PRESETS_PATH:
        return _PRESETS_PATH[preset]
    if opt_einsum_installed:

        return get_path_fn(preset.removeprefix("opt_einsum:"))
    raise KeyError(
        f"preset {preset!r} not found and can't check opt_einsum presets as its not installed."
    )


def random_greedy_optimize(
    inputs: Any, output: Any, size_dict: Any, memory_limit: Any = None, **opts: Any
) -> Any:
    if memory_limit is not None:
        import warnings

        warnings.warn("random_greedy_optimize ignores memory_limit", stacklevel=2)
    return RandomGreedyOptimizer(**opts)(inputs, output, size_dict)


def _optimizer_path(
    inputs: Any, output: Any, size_dict: Any, *, factory: Any, **kwargs: Any
) -> Any:
    return factory(**kwargs)(inputs, output, size_dict)


def hyper_optimize(
    inputs: Any,
    output: Any,
    size_dict: Any,
    memory_limit: Any = None,
    get: Any = "path",
    **opts: Any,
) -> Any:
    if memory_limit is not None:
        import warnings

        warnings.warn("`memory_limit` is not supported in hyper_optimize, ignoring.")

    optimizer = HyperOptimizer(**opts)
    if get == "path":
        return optimizer(inputs, output, size_dict)
    if get == "tree":
        return optimizer.search(inputs, output, size_dict)
    raise ValueError(f"Unknown get option {get}")


def hyper_compressed_optimize(
    inputs: Any,
    output: Any,
    size_dict: Any,
    get: Any = "path",
    **opts: Any,
) -> Any:
    optimizer = HyperCompressedOptimizer(**opts)

    if get == "path":
        return optimizer(inputs, output, size_dict)
    if get == "tree":
        return optimizer.search(inputs, output, size_dict)
    raise ValueError(f"Unknown get option {get}")


greedy_optimize = GreedyOptimizer()
optimal_optimize = OptimalOptimizer()
optimal_outer_optimize = OptimalOptimizer(search_outer=True)


def _defaults() -> None:
    hyper_presets: dict[str, dict[str, Any]] = {
        "hyper": {},
        "hyper-256": {"max_repeats": 256},
        "hyper-balanced": {"methods": ["kahypar-balanced"], "max_repeats": 16},
        **{
            f"hyper-{m}": {"methods": [m]}
            for m in ("greedy", "labels", "kahypar", "spinglass", "betweenness")
        },
    }
    for preset, options in hyper_presets.items():
        fn = partial(hyper_optimize, **options)
        register_preset(preset, fn, partial(fn, get="tree"), False)
    register_preset(
        "hyper-compressed",
        hyper_compressed_optimize,
        partial(hyper_compressed_optimize, get="tree"),
        False,
        True,
    )

    for names, opt in (
        (("optimal", "dp", "dynamic-programming"), optimal_optimize),
        ("optimal-outer", optimal_outer_optimize),
        (("greedy", "eager", "opportunistic"), greedy_optimize),
        (("edgesort", "ncon"), EdgeSortOptimizer()),
    ):
        register_preset(names, opt, opt.search, False)
    for name, hq in (("auto", False), ("auto-hq", True)):
        register_preset(
            name,
            auto_hq_optimize if hq else auto_optimize,
            auto_optimize_hq_tree if hq else auto_optimize_tree,
            False,
        )
    register_preset("greedy-span", greedy_span, trial_greedy_span, False, True)
    register_preset(
        "greedy-compressed", greedy_compressed, trial_greedy_compressed, False, True
    )
    register_preset(
        "random",
        partial(_optimizer_path, factory=RandomOptimizer),
        register_opt_einsum=False,
    )
    register_preset("random-greedy", random_greedy_optimize, register_opt_einsum=False)
    register_preset(
        "random-greedy-128",
        partial(random_greedy_optimize, max_repeats=128),
        register_opt_einsum=False,
    )
    for prefix, factory in (
        ("flowcutter", FlowCutterOptimizer),
        ("quickbb", QuickBBOptimizer),
    ):
        for seconds in (2, 10, 60):
            register_preset(
                f"{prefix}-{seconds}",
                partial(_optimizer_path, factory=factory, max_time=seconds),
                register_opt_einsum=False,
            )


_defaults()


def _find_path_explicit_path(
    inputs: Any, output: Any, size_dict: Any, optimize: Any
) -> Any:
    if isinstance(optimize, list):
        optimize = tuple(optimize)

    if optimize and isinstance(optimize[0], (str, int)):
        from .greedy import edge_path_to_linear

        optimize = edge_path_to_linear(optimize, inputs)

    return optimize


def find_path(
    inputs: Any, output: Any, size_dict: Any, optimize: Any = "auto", **kwargs: Any
) -> Any:
    """Dispatch presets, trees, explicit paths or optimizer callables."""
    if isinstance(optimize, str):
        optimize = preset_to_optimizer(optimize)
    if isinstance(optimize, ContractionTree):
        return optimize.get_path()
    if isinstance(optimize, (list, tuple)):
        return _find_path_explicit_path(inputs, output, size_dict, optimize)
    return optimize(inputs, output, size_dict, **kwargs)
