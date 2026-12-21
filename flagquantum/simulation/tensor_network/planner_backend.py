"""Backend selection and metadata-only planning bridge for tensor networks.

This module sits between FlagQuantum's tensor-network model objects and the
Torch-free ``planning`` core. ``planning`` never imports ``torch``,
``triton``, or ``cotengra``; this bridge is the only place that selects a
backend or lazily imports the optional external
``cotengra`` reference package.

Three backend sources are resolved in priority order:

1. The explicit ``planner_backend`` argument.
2. The ``FLAGQUANTUM_TN_PLANNER_BACKEND`` environment variable.
3. The built-in ``"native"`` default.

``"native"`` and ``"auto"`` both use native planning. Reference execution
requires explicitly selecting the reference backend.
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .models import TensorNetworkNode
from .path_search import _label_dims
from .planner_metadata import _MIXED_DTYPES as _MIXED_DTYPES
from .planner_metadata import _canonicalize_metadata_nodes, _MetadataNode
from .planning import (
    ContractionTree,
    GreedyOptimizer,
    OptimalOptimizer,
    _accelerate,
)
from .planning import HyperOptimizer as _PlanningHyperOptimizer
from .planning import (
    list_hyper_functions as list_hyper_functions,
)

PLANNER_BACKEND_ENV = "FLAGQUANTUM_TN_PLANNER_BACKEND"
VALID_PLANNER_BACKENDS = ("reference", "native", "auto")
DEFAULT_PLANNER_BACKEND = "native"

_DIRECT_METHODS = (("greedy",), ("optimal",))


def resolve_planner_backend(planner_backend: str | None = None) -> str:
    """Resolve the requested backend without consulting optional packages."""

    if planner_backend is not None:
        if (
            not isinstance(planner_backend, str)
            or planner_backend not in VALID_PLANNER_BACKENDS
        ):
            raise ValueError(
                "planner_backend must be one of "
                f"{', '.join(repr(item) for item in VALID_PLANNER_BACKENDS)}; "
                f"got {planner_backend!r}."
            )
        return planner_backend
    configured = os.environ.get(PLANNER_BACKEND_ENV)
    if configured is None or configured == "":
        return DEFAULT_PLANNER_BACKEND
    if configured not in VALID_PLANNER_BACKENDS:
        raise ValueError(
            f"{PLANNER_BACKEND_ENV} must be one of "
            f"{', '.join(repr(item) for item in VALID_PLANNER_BACKENDS)}; "
            f"got {configured!r}."
        )
    return configured


@dataclass(frozen=True)
class _PlannerBackendResult:
    """Metadata-only search output consumed by ``_cotengra_slicing_plan``."""

    nodes: tuple[_MetadataNode, ...]
    output_labels: tuple[int, ...]
    dynamic_path: tuple[tuple[int, int], ...]
    sliced_labels: tuple[int, ...]
    baseline_cost: int
    element_size: int
    planner_backend: str
    contraction_path_source: str


def _normalize_methods(
    methods: Sequence[str] | str | None,
) -> tuple[str, ...] | None:
    if methods is None:
        return None
    if isinstance(methods, str):
        return (methods,)
    return tuple(methods)


@dataclass(frozen=True)
class _SlicePolicy:
    """Shared slice requests for native and reference contraction trees."""

    target_peak_elements: int
    target_slices: int | None
    minimize: str
    seed: int

    def slice_direct(self, tree: Any, *, allow_outer: bool) -> None:
        if self.target_slices is not None and int(self.target_slices) > 1:
            tree.slice_(
                target_slices=int(self.target_slices),
                allow_outer=allow_outer,
                temperature=0.0,
                minimize=str(self.minimize),
                seed=int(self.seed),
                inplace=True,
            )
        elif tree.max_size() > int(self.target_peak_elements):
            tree.slice_and_reconfigure_(
                target_size=int(self.target_peak_elements),
                allow_outer=allow_outer,
            )

    def slice_hyper(self, tree: Any) -> None:
        if self.target_slices is not None and tree.nslices < int(self.target_slices):
            tree.slice_(
                target_slices=int(self.target_slices),
                temperature=0.0,
                minimize=str(self.minimize),
                seed=int(self.seed),
                inplace=True,
            )

    def slice_internal(
        self, tree: ContractionTree, dims: dict[int, int], output: tuple[int, ...]
    ) -> None:
        # The default is a single greedy search. Only internal indices
        # can be summed by the executor. Explicit drivers retain their
        # reference slicing policy for differential comparisons.
        if math.prod(dims[label] for label in output) > self.target_peak_elements:
            raise ValueError("target_peak_elements is smaller than the output")
        if self.target_slices is not None:
            available = math.prod(dims[ix] for ix in dims.keys() - set(output))
            if not 1 <= int(self.target_slices) <= available:
                raise ValueError(
                    "target_slices must be positive and fit the internal axes"
                )
        if (
            tree.max_size() > self.target_peak_elements or (self.target_slices or 1) > 1
        ) and _accelerate.slice_default(
            tree,
            dims,
            output,
            self.target_peak_elements,
            int(self.target_slices or 1),
            self.minimize,
        ):
            return
        options = dict(
            allow_outer=False,
            temperature=0.0,
            minimize=self.minimize,
            seed=int(self.seed),
            max_repeats=1,
        )
        if tree.max_size() > self.target_peak_elements:
            tree.slice_(target_size=self.target_peak_elements, **options)
        if self.target_slices is not None and tree.nslices < int(self.target_slices):
            # SliceFinder takes a multiplier relative to the current tree.
            extra = (int(self.target_slices) + tree.nslices - 1) // tree.nslices
            tree.slice_(target_slices=extra, **options)


def _load_reference_backend() -> tuple[Any, Any, Any]:
    try:
        import cotengra as ctg
        from cotengra.pathfinders import path_basic as ctg_path_basic
        from cotengra.pathfinders import path_greedy as ctg_path_greedy
    except ImportError as error:
        raise ImportError(
            "cotengra planning requires the optional 'cotengra' package"
        ) from error
    return ctg, ctg_path_basic, ctg_path_greedy


def _reference_search(
    *,
    ctg: Any,
    ctg_path_basic: Any,
    ctg_path_greedy: Any,
    inputs: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
    dims: dict[int, int],
    methods: Sequence[str] | str | None,
    minimize: str,
    max_repeats: int,
    parallel: bool | int | str,
    seed: int,
    target_peak_elements: int,
    target_slices: int | None,
) -> Any:
    policy = _SlicePolicy(target_peak_elements, target_slices, minimize, seed)
    normalized_methods = _normalize_methods(methods)
    if normalized_methods in _DIRECT_METHODS:
        optimizer = (
            ctg.OptimalOptimizer(minimize=minimize, accel=False)
            if normalized_methods == ("optimal",)
            else ctg.GreedyOptimizer(temperature=0.0, accel=False)
        )
        dynamic_path = optimizer(inputs, output, dims)
        tree = ctg.ContractionTree.from_path(
            inputs=inputs,
            output=output,
            size_dict=dims,
            path=dynamic_path,
        )
        policy.slice_direct(tree, allow_outer=normalized_methods != ("optimal",))
        return tree

    optimizer = ctg.HyperOptimizer(
        methods=normalized_methods,
        minimize=str(minimize),
        max_repeats=int(max_repeats),
        parallel=parallel,
        progbar=False,
        simulated_annealing_opts=None,
        slicing_opts=None,
        slicing_reconf_opts={"target_size": int(target_peak_elements)},
        reconf_opts=None,
        optlib="random",
        optlib_opts={"seed": int(seed)},
    )
    original_ssa_greedy = ctg_path_greedy.ssa_greedy_optimize
    ctg_path_greedy.ssa_greedy_optimize = functools.partial(
        ctg_path_basic.optimize_greedy,
        use_ssa=True,
    )
    try:
        tree = optimizer.search(inputs=inputs, output=output, size_dict=dims)
    finally:
        ctg_path_greedy.ssa_greedy_optimize = original_ssa_greedy
    policy.slice_hyper(tree)
    return tree


def _native_search(
    *,
    inputs: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
    dims: dict[int, int],
    methods: Sequence[str] | str | None,
    minimize: str,
    max_repeats: int,
    parallel: bool | int | str,
    seed: int,
    target_peak_elements: int,
    target_slices: int | None,
) -> ContractionTree:
    policy = _SlicePolicy(target_peak_elements, target_slices, minimize, seed)
    normalized_methods = _normalize_methods(methods)
    if normalized_methods is None or normalized_methods in _DIRECT_METHODS:
        optimizer = (
            OptimalOptimizer(minimize=minimize, accel=False)
            if normalized_methods == ("optimal",)
            else GreedyOptimizer(temperature=0.0)
        )
        dynamic_path = optimizer(inputs, output, dims)
        tree = ContractionTree.from_path(
            inputs=inputs,
            output=output,
            size_dict=dims,
            path=dynamic_path,
        )
        if normalized_methods is None:
            policy.slice_internal(tree, dims, output)
        else:
            policy.slice_direct(tree, allow_outer=normalized_methods != ("optimal",))
        return tree

    hyper_optimizer = _PlanningHyperOptimizer(
        methods=normalized_methods,
        minimize=str(minimize),
        max_repeats=int(max_repeats),
        parallel=parallel,
        progbar=False,
        simulated_annealing_opts=None,
        slicing_opts=None,
        reconf_opts=None,
        optlib="random",
        optlib_opts={"seed": int(seed)},
        slicing_reconf_opts={"target_size": int(target_peak_elements)},
    )
    tree = hyper_optimizer.search(
        inputs=inputs,
        output=output,
        size_dict={label: size for label, size in dims.items()},
    )
    policy.slice_hyper(tree)
    return tree


def search_contraction_plan(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    target_peak_elements: int,
    max_repeats: int = 16,
    minimize: str = "write",
    parallel: bool | int | str = False,
    methods: Sequence[str] | str | None = None,
    seed: int = 0,
    target_slices: int | None = None,
    planner_backend: str | None = None,
) -> _PlannerBackendResult:
    """Plan a bounded contraction tree and slicing with the selected backend."""

    if int(target_peak_elements) < 1:
        raise ValueError("target_peak_elements must be positive")
    if int(max_repeats) < 1:
        raise ValueError("max_repeats must be positive")

    normalized_methods = _normalize_methods(methods)
    requested = resolve_planner_backend(planner_backend)
    effective = "native" if requested == "auto" else requested

    reference_modules: tuple[Any, Any, Any] | None = None
    if effective == "reference":
        reference_modules = _load_reference_backend()

    canonical_nodes, canonical_output, element_size = _canonicalize_metadata_nodes(
        nodes, output_labels
    )
    dims = _label_dims(canonical_nodes)
    inputs = tuple(
        tuple(int(label) for label in node.labels) for node in canonical_nodes
    )
    output = tuple(int(label) for label in canonical_output)

    if effective == "native":
        tree: Any = _native_search(
            inputs=inputs,
            output=output,
            dims=dims,
            methods=normalized_methods,
            minimize=minimize,
            max_repeats=max_repeats,
            parallel=parallel,
            seed=seed,
            target_peak_elements=int(target_peak_elements),
            target_slices=target_slices,
        )
        source = "native:planning"
    else:
        assert reference_modules is not None
        ctg, ctg_path_basic, ctg_path_greedy = reference_modules
        tree = _reference_search(
            ctg=ctg,
            ctg_path_basic=ctg_path_basic,
            ctg_path_greedy=ctg_path_greedy,
            inputs=inputs,
            output=output,
            dims=dims,
            methods=normalized_methods,
            minimize=minimize,
            max_repeats=max_repeats,
            parallel=parallel,
            seed=seed,
            target_peak_elements=int(target_peak_elements),
            target_slices=target_slices,
        )
        source = f"cotengra:{getattr(ctg, '__version__', 'unknown')}"

    sliced_labels = tuple(int(label) for label in tree.sliced_inds)
    dynamic_path = tuple((int(step[0]), int(step[1])) for step in tree.get_path())
    baseline_cost = int(tree.unslice_all().total_flops())
    return _PlannerBackendResult(
        nodes=canonical_nodes,
        output_labels=canonical_output,
        dynamic_path=dynamic_path,
        sliced_labels=sliced_labels,
        baseline_cost=baseline_cost,
        element_size=element_size,
        planner_backend=effective,
        contraction_path_source=source,
    )
