"""Backend selection and metadata-only planning bridge for tensor networks.

This module sits between FlagQuantum's tensor-network model objects and the
Torch-free ``planning`` core. ``planning`` never imports ``torch``,
``triton``, or ``cotengra``; this bridge is the only place that selects a
backend, inspects tensor metadata, or lazily imports the optional external
``cotengra`` reference package.

Three backend sources are resolved in priority order:

1. The explicit ``planner_backend`` argument.
2. The ``FLAGQUANTUM_TN_PLANNER_BACKEND`` environment variable.
3. The built-in ``"reference"`` default.

``"native"`` and native-resolved ``"auto"`` never import or require cotengra.
``"auto"`` selects native only when the native capability table covers every
requested option; otherwise it falls back to the reference backend.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .models import TensorNetworkNode
from .path_search import _DryRunTensor, _label_dims
from .planning import ContractionTree, GreedyOptimizer, OptimalOptimizer
from .planning import HyperOptimizer as _PlanningHyperOptimizer
from .planning import hyper as _planning_hyper

PLANNER_BACKEND_ENV = "FLAGQUANTUM_TN_PLANNER_BACKEND"
VALID_PLANNER_BACKENDS = ("reference", "native", "auto")
DEFAULT_PLANNER_BACKEND = "reference"

_DIRECT_METHODS = (("greedy",), ("optimal",))
_NATIVE_HYPER_METHODS = frozenset(("greedy", "random-greedy"))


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

    nodes: tuple[TensorNetworkNode, ...]
    output_labels: tuple[int, ...]
    dynamic_path: tuple[tuple[int, int], ...]
    sliced_labels: tuple[int, ...]
    baseline_cost: int
    element_size: int
    planner_backend: str
    contraction_path_source: str


# PyTorch 2.14.1 dtype promotion for a mixed rank-0 / rank>=1 multiplication.
# The rank-0 operand is treated like a wrapped scalar, so the table is indexed
# by ``[scalar_dtype][tensor_dtype]`` and is commutative in the two operands
# once their ranks are fixed. ``-1`` records the CPU kernel's missing
# ``BComplex32`` multiplication (bfloat16 mixed with a complex operand). Rank-0
# times rank-0 uses ``torch.promote_types`` directly and needs no table.
_MIXED_DTYPE_NAMES = (
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex32",
    "complex64",
    "complex128",
)
_MIXED_PROMOTION_ROWS = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # bool
    (1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # uint8
    (2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int8
    (3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int16
    (4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int32
    (5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),  # int64
    (6, 6, 6, 6, 6, 6, 6, 7, 8, 9, 10, 11, 12),  # float16
    (7, 7, 7, 7, 7, 7, 6, 7, 8, 9, 10, 11, 12),  # bfloat16
    (8, 8, 8, 8, 8, 8, 6, 7, 8, 9, 10, 11, 12),  # float32
    (9, 9, 9, 9, 9, 9, 6, 7, 8, 9, 10, 11, 12),  # float64
    (10, 10, 10, 10, 10, 10, 10, -1, 11, 12, 10, 11, 12),  # complex32
    (11, 11, 11, 11, 11, 11, 10, -1, 11, 12, 10, 11, 12),  # complex64
    (12, 12, 12, 12, 12, 12, 10, -1, 11, 12, 10, 11, 12),  # complex128
)
_MIXED_DTYPES: tuple[torch.dtype, ...] = tuple(
    getattr(torch, name) for name in _MIXED_DTYPE_NAMES if hasattr(torch, name)
)
_MIXED_DTYPE_INDEX = {dtype: index for index, dtype in enumerate(_MIXED_DTYPES)}


def _mul_dtype(
    left_dtype: torch.dtype,
    left_rank: int,
    right_dtype: torch.dtype,
    right_rank: int,
) -> torch.dtype:
    """Return the dtype of a metadata multiplication without allocating."""

    if left_rank == 0 and right_rank == 0:
        return torch.promote_types(left_dtype, right_dtype)
    if left_rank > 0 and right_rank == 0:
        scalar_dtype, tensor_dtype = right_dtype, left_dtype
    elif left_rank == 0 and right_rank > 0:
        scalar_dtype, tensor_dtype = left_dtype, right_dtype
    else:
        raise ValueError(
            "metadata canonicalization only multiplies scalar operands "
            "against scalars or non-scalar tensors"
        )
    scalar_index = _MIXED_DTYPE_INDEX.get(scalar_dtype)
    tensor_index = _MIXED_DTYPE_INDEX.get(tensor_dtype)
    if scalar_index is None or tensor_index is None:
        return torch.promote_types(scalar_dtype, tensor_dtype)
    result_index = _MIXED_PROMOTION_ROWS[scalar_index][tensor_index]
    if result_index < 0:
        raise NotImplementedError(
            '"mul_cpu" not implemented for \'BComplex32\''
        )
    return _MIXED_DTYPES[result_index]


def _metadata_tensor(tensor: Any) -> _DryRunTensor:
    """Read only shape, dtype, and device metadata from a tensor-like object."""

    return _DryRunTensor(
        shape=tuple(int(dimension) for dimension in tensor.shape),
        dtype=tensor.dtype,
        device=tensor.device,
        is_cuda=bool(tensor.is_cuda),
    )


def _canonicalize_metadata_nodes(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
) -> tuple[tuple[TensorNetworkNode, ...], tuple[int, ...], int]:
    """Mirror ``_canonicalize_unit_extent_nodes`` using metadata only.

    The runtime canonicalizer removes size-one axes, multiplies all scalar
    leaves in node order, then absorbs the combined scalar into the first
    non-scalar leaf. This function reproduces the resulting labels, shapes,
    dtypes, and element size without reading storage, allocating tensors, or
    calling PyTorch multiplication.
    """

    dims = _label_dims(nodes)
    normalized: list[TensorNetworkNode] = []
    scalar: _DryRunTensor | None = None
    for node in nodes:
        tensor = _metadata_tensor(node.tensor)
        labels: list[int] = []
        for axis in range(tensor.ndim - 1, -1, -1):
            if int(tensor.shape[axis]) == 1:
                tensor = tensor.select(axis, 0)
            else:
                labels.insert(0, int(node.labels[axis]))
        if tensor.ndim == 0:
            if scalar is None:
                scalar = tensor
            else:
                scalar = _DryRunTensor(
                    shape=(),
                    dtype=_mul_dtype(scalar.dtype, 0, tensor.dtype, 0),
                    device=tensor.device,
                    is_cuda=tensor.is_cuda,
                )
            continue
        normalized.append(
            TensorNetworkNode(
                tensor=tensor,
                labels=tuple(labels),
                name=node.name,
                metadata=node.metadata,
            )
        )
    if not normalized:
        if scalar is None:
            raise ValueError("cannot canonicalize an empty tensor network")
        normalized.append(
            TensorNetworkNode(tensor=scalar, labels=(), name="scalar")
        )
    elif scalar is not None:
        first = normalized[0]
        first_tensor = first.tensor
        assert isinstance(first_tensor, _DryRunTensor)
        promoted = _DryRunTensor(
            shape=first_tensor.shape,
            dtype=_mul_dtype(
                first_tensor.dtype,
                first_tensor.ndim,
                scalar.dtype,
                0,
            ),
            device=first_tensor.device,
            is_cuda=first_tensor.is_cuda,
        )
        normalized[0] = TensorNetworkNode(
            tensor=promoted,
            labels=first.labels,
            name=first.name,
            metadata=first.metadata,
        )
    normalized_output = tuple(
        int(label) for label in output_labels if int(dims[label]) != 1
    )
    element_size = max(
        (int(node.tensor.dtype.itemsize) for node in normalized),
        default=1,
    )
    return tuple(normalized), normalized_output, element_size


def _stats_dict(stats: Any) -> dict[str, int]:
    if isinstance(stats, Mapping):
        return dict(stats)
    return {
        "flops": stats.flops,
        "write": stats.write,
        "size": stats.size,
    }


class _SlicedReconfTrialFn:
    """Apply sliced-and-reconfigured refinement to each native trial."""

    def __init__(
        self,
        trial_fn: Any,
        forested: bool = False,
        parallel: Any = False,
        **opts: Any,
    ) -> None:
        if forested:
            raise NotImplementedError(
                "Forested reconfiguration is not available in the native "
                "pure-Python planning core."
            )
        if not (parallel is False or parallel is None):
            raise NotImplementedError(
                "FlagQuantum's native planner supports only serial "
                "sliced-and-reconfigured refinement."
            )
        self.trial_fn = trial_fn
        self.opts = opts

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        trial = self.trial_fn(*args, **kwargs)
        tree = trial["tree"]
        stats = _stats_dict(tree.contract_stats())
        trial.setdefault("original_flops", stats["flops"])
        trial.setdefault("original_write", stats["write"])
        trial.setdefault("original_size", stats["size"])
        tree.slice_and_reconfigure_(**self.opts)
        tree.already_optimized.clear()
        trial.update(_stats_dict(tree.contract_stats()))
        return trial


class _NativeSlicedHyperOptimizer(_PlanningHyperOptimizer):
    """Private serial HyperOptimizer with sliced-and-reconfigured trials.

    The public native ``HyperOptimizer`` intentionally refuses all refinement
    stages. Stage 4 needs only cotengra's default sliced-reconfigure refinement
    for FlagQuantum's planning entry point, so it is kept private here.
    """

    def __init__(
        self,
        *args: Any,
        target_peak_elements: int,
        **kwargs: Any,
    ) -> None:
        kwargs["slicing_reconf_opts"] = None
        super().__init__(*args, **kwargs)
        self.slicing_reconf_opts = {
            "target_size": int(target_peak_elements)
        }

    def setup(
        self,
        inputs: Sequence[Sequence[Any]],
        output: Sequence[Any],
        size_dict: Mapping[Any, int],
    ) -> tuple[Any, tuple[Any, Any, Any]]:
        trial_fn: Any = _planning_hyper.TrialSetObjective(
            _planning_hyper.base_trial_fn,
            self.objective,
        )
        trial_fn = _SlicedReconfTrialFn(
            trial_fn,
            **self.slicing_reconf_opts,
        )
        trial_fn = _planning_hyper.ComputeScore(
            trial_fn,
            score_fn=self.objective,
            score_compression=self.score_compression,
            on_trial_error=self.on_trial_error,
        )
        return trial_fn, (inputs, output, size_dict)


def _normalize_methods(
    methods: Sequence[str] | str | None,
) -> tuple[str, ...] | None:
    if methods is None:
        return None
    if isinstance(methods, str):
        return (methods,)
    return tuple(methods)


def _native_can_cover(
    *,
    methods: Sequence[str] | str | None,
    parallel: bool | str,
) -> bool:
    """Return whether native planning exactly covers the requested semantics."""

    normalized = _normalize_methods(methods)
    if normalized in _DIRECT_METHODS:
        return True
    if not normalized or any(
        method not in _NATIVE_HYPER_METHODS for method in normalized
    ):
        return False
    # cotengra's "auto" parallelism can create a worker pool, so it is not
    # semantically covered by the serial native planner.
    return parallel is False or parallel is None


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
    parallel: bool | str,
    seed: int,
    target_peak_elements: int,
    target_slices: int | None,
) -> Any:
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
        if target_slices is not None and int(target_slices) > 1:
            tree.slice_(
                target_slices=int(target_slices),
                allow_outer=normalized_methods != ("optimal",),
                temperature=0.0,
                minimize=str(minimize),
                seed=int(seed),
                inplace=True,
            )
        elif tree.max_size() > int(target_peak_elements):
            tree.slice_and_reconfigure_(
                target_size=int(target_peak_elements),
                allow_outer=normalized_methods != ("optimal",),
            )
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
    if target_slices is not None and tree.nslices < int(target_slices):
        tree.slice_(
            target_slices=int(target_slices),
            temperature=0.0,
            minimize=str(minimize),
            seed=int(seed),
            inplace=True,
        )
    return tree


def _native_search(
    *,
    inputs: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
    dims: dict[int, int],
    methods: Sequence[str] | str | None,
    minimize: str,
    max_repeats: int,
    parallel: bool | str,
    seed: int,
    target_peak_elements: int,
    target_slices: int | None,
) -> ContractionTree:
    normalized_methods = _normalize_methods(methods)
    if normalized_methods in _DIRECT_METHODS:
        optimizer = (
            OptimalOptimizer(minimize=minimize, accel=False)
            if normalized_methods == ("optimal",)
            else GreedyOptimizer(temperature=0.0, accel=False)
        )
        dynamic_path = optimizer(inputs, output, dims)
        tree = ContractionTree.from_path(
            inputs=inputs,
            output=output,
            size_dict=dims,
            path=dynamic_path,
        )
        if target_slices is not None and int(target_slices) > 1:
            tree.slice_(
                target_slices=int(target_slices),
                allow_outer=normalized_methods != ("optimal",),
                temperature=0.0,
                minimize=str(minimize),
                seed=int(seed),
                inplace=True,
            )
        elif tree.max_size() > int(target_peak_elements):
            tree.slice_and_reconfigure_(
                target_size=int(target_peak_elements),
                allow_outer=normalized_methods != ("optimal",),
            )
        return tree

    if not (parallel is False or parallel is None):
        raise NotImplementedError(
            "FlagQuantum's native planner backend supports only serial "
            "hyper-optimization with parallel=False; "
            f"got parallel={parallel!r}."
        )
    optimizer = _NativeSlicedHyperOptimizer(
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
        target_peak_elements=int(target_peak_elements),
    )
    tree = optimizer.search(inputs=inputs, output=output, size_dict=dims)
    if target_slices is not None and tree.nslices < int(target_slices):
        tree.slice_(
            target_slices=int(target_slices),
            temperature=0.0,
            minimize=str(minimize),
            seed=int(seed),
            inplace=True,
        )
    return tree


def search_contraction_plan(
    nodes: Sequence[TensorNetworkNode],
    output_labels: Sequence[int],
    *,
    target_peak_elements: int,
    max_repeats: int = 16,
    minimize: str = "write",
    parallel: bool | str = False,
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
    if requested == "auto":
        effective = (
            "native"
            if _native_can_cover(
                methods=normalized_methods, parallel=parallel
            )
            else "reference"
        )
    else:
        effective = requested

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
    dynamic_path = tuple(
        (int(step[0]), int(step[1])) for step in tree.get_path()
    )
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
