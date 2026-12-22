"""Catalog dispatch for MPS truncation diagnostics and frozen projections."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextvars import ContextVar
from functools import lru_cache, partial
from typing import Literal, Protocol, cast, overload

import torch

from ..kernels.catalog import KernelRequest, match_kernel_implementations
from ..kernels.dispatch import (
    _load_cataloged_kernel,
    _load_cataloged_tensor_kernel,
    _opt_in_environment_flag,
    _require_cataloged_kernel,
    _select_cataloged_kernel,
)
from .models import MPSConfig
from .training_policy import _projection_mode, _training_mode

_Stats = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, int, float], list[list[float]]
]


_BalancedSplit = tuple[torch.Tensor, torch.Tensor, float, float]
_DeviceSplit = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _Jacobi(Protocol):
    @overload
    def __call__(self, x: torch.Tensor, rank: int) -> _BalancedSplit | None: ...
    @overload
    def __call__(
        self,
        x: torch.Tensor,
        rank: int,
        *,
        device_report: Literal[True, "routing", "screened"],
        independent_bonds: bool = False,
        shared_jacobi: bool = False,
        sweep_peak: bool = False,
        pair_layout: Literal["swap", "physical"] | None = None,
    ) -> _DeviceSplit | None: ...


_DOUBLE_JACOBI_SCOPE: ContextVar[bool] = ContextVar(
    "mps_double_jacobi_scope", default=False
)


def _jacobi_dtype_enabled(dtype: torch.dtype) -> bool:
    """Keep extended precision opt-in for local balanced forward splits."""
    if dtype != torch.complex128:
        return dtype == torch.complex64
    policy = os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "0")
    return policy in ("1", "roundoff") or (
        policy == "auto" and _DOUBLE_JACOBI_SCOPE.get()
    )


@lru_cache(maxsize=3)
def _jacobi_launcher(dtype: str = "complex64", *, roundoff: bool = False) -> _Jacobi:
    request = KernelRequest(
        semantic_id="mps.factorization.balanced_jacobi.local",
        device="cuda",
        dtype=dtype,
        layout="mps_pair_matrix",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    implementation = _require_cataloged_kernel(
        match_kernel_implementations(request),
        implementation_id="FQKI-TRITON-MPS-014-A",
        description="MPS balanced Jacobi split",
    )
    kernel = _load_cataloged_kernel(implementation)
    return cast(_Jacobi, partial(kernel, roundoff=True) if roundoff else kernel)


def _double_jacobi_launcher() -> _Jacobi:
    if os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE") == "roundoff":
        return _jacobi_launcher("complex128", roundoff=True)
    return _jacobi_launcher("complex128")


_BucketSplit = tuple[torch.Tensor, torch.Tensor, list[tuple[float, float]]]


class _BucketJacobi(Protocol):
    @overload
    def __call__(self, x: torch.Tensor, rank: int) -> _BucketSplit | None: ...
    @overload
    def __call__(
        self, x: torch.Tensor, rank: int, *, device_report: Literal[True]
    ) -> _DeviceSplit | None: ...


@lru_cache(maxsize=2)
def _bucket_jacobi_launcher(dtype: str = "complex64") -> _BucketJacobi:
    request = KernelRequest(
        semantic_id="mps.factorization.balanced_jacobi_bucket.local",
        device="cuda",
        dtype=dtype,
        layout="mps_pair_bucket",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    implementation = _require_cataloged_kernel(
        match_kernel_implementations(request),
        implementation_id="FQKI-TRITON-MPS-015-A",
        description="MPS balanced Jacobi bucket",
    )
    kernel = _load_cataloged_kernel(implementation)
    if dtype == "complex128":
        kernel = partial(kernel, roundoff=True)
    return cast(_BucketJacobi, kernel)


def _try_bucket_jacobi(
    matrix: torch.Tensor,
    config: MPSConfig,
    driver: str | None,
    *,
    sharded: bool = False,
) -> _BucketSplit | None:
    double = matrix.dtype == torch.complex128
    if (
        not matrix.is_cuda
        or matrix.dtype not in (torch.complex64, torch.complex128)
        or (
            double
            and (
                sharded
                or os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE") != "roundoff"
                or not _opt_in_environment_flag("FQ_MPS_DOUBLE_BUCKET")
            )
        )
        or matrix.requires_grad
        or torch.is_grad_enabled()
        or matrix.ndim != 4
        or matrix.shape[1] != 1
        or not 2 <= matrix.shape[0] <= 65535
        or not matrix.numel()
        or driver != "gesvd"
        or config.cutoff != 0
        or config.max_bond is None
        or not 1 <= config.max_bond <= 64
        or max(matrix.shape[-2:]) > (32 if double else 64)
        or (max(matrix.shape[-2:]) > 32 and matrix.shape[0] < 8)
        or (
            not sharded and _training_mode("FQ_TRITON_MPS_JACOBI", matrix.device) != "1"
        )
    ):
        return None
    with torch.profiler.record_function("flagquantum::mps::balanced_jacobi_bucket"):
        solve = (
            _bucket_jacobi_launcher("complex128") if double else _bucket_jacobi_launcher()
        )
        return solve(matrix, min(config.max_bond, *matrix.shape[-2:]))


def _try_narrow_jacobi(
    matrix: torch.Tensor, config: MPSConfig
) -> _BalancedSplit | None:
    """Only for single, untruncated edge splits on the sharded forward path."""
    if (
        matrix.shape not in ((1, 16, 64), (1, 64, 16), (1, 32, 64), (1, 64, 32))
        or not matrix.is_cuda
        or matrix.dtype != torch.complex64
        or matrix.requires_grad
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or config.max_bond != 64
        or config.cutoff != 0
        or config.svd_driver != "gesvd"
        or not config.allow_wide_projection
        or config.limit_shard_projection
        or not _opt_in_environment_flag("FQ_MPS_NARROW_JACOBI")
        or not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
    ):
        return None
    with torch.profiler.record_function("flagquantum::mps::narrow_jacobi"):
        return _jacobi_launcher()(matrix, min(matrix.shape[-2:]))


def _try_jacobi(
    matrix: torch.Tensor, config: MPSConfig, *, sharded: bool = False
) -> _BalancedSplit | None:
    if (
        not matrix.is_cuda
        or not _jacobi_dtype_enabled(matrix.dtype)
        or (sharded and matrix.dtype != torch.complex64)
        or matrix.requires_grad
        or torch.is_grad_enabled()
        or matrix.ndim != 3
        or matrix.shape[0] != 1
        or config.svd_driver != "gesvd"
        or config.cutoff != 0
        or config.max_bond is None
        or not 1 <= config.max_bond <= (64 if sharded else 8)
        or max(matrix.shape[-2:]) > (32 if sharded else 16)
        or not matrix.numel()
        or (
            not sharded and _training_mode("FQ_TRITON_MPS_JACOBI", matrix.device) != "1"
        )
    ):
        return None
    with torch.profiler.record_function("flagquantum::mps::balanced_jacobi"):
        solve = (
            _double_jacobi_launcher()
            if matrix.dtype == torch.complex128
            else _jacobi_launcher()
        )
        return solve(matrix, min(config.max_bond, *matrix.shape[-2:]))


@lru_cache(maxsize=1)
def _stats_launcher() -> _Stats:
    request = KernelRequest(
        semantic_id="mps.factorization.svd_statistics.local",
        device="cuda",
        dtype="complex64",
        layout="mps_svd_factors",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    implementation = _require_cataloged_kernel(
        match_kernel_implementations(request),
        implementation_id="FQKI-TRITON-MPS-011-A",
        description="MPS SVD statistics",
    )
    return cast(_Stats, _load_cataloged_kernel(implementation))


_SHARD_DIAGNOSTICS = {"spectra": 0, "wide_spectra": 0}


def shard_svd_diagnostics() -> dict[str, int]:
    """Read process-local counts of accepted fused factor checks."""
    return _SHARD_DIAGNOSTICS.copy()


def _svd_validator(
    matrix: torch.Tensor,
    config: MPSConfig,
    statistics: list[tuple[int, float | None, float]],
    *,
    sharded: bool = False,
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool] | None:
    """Provide a check that collects diagnostics only after a successful solve."""
    if (
        not matrix.is_cuda
        or matrix.requires_grad
        or matrix.dtype != torch.complex64
        or matrix.ndim not in (3, 4)
        or matrix.shape[-3] != 1
        or matrix.shape[0] > 65535
        or not matrix.numel()
        or max(matrix.shape[-2:]) > 128
        or torch.cuda.is_current_stream_capturing()
        or (config.max_bond is not None and config.max_bond < 1)
    ):
        return None
    wide = max(matrix.shape[-2:]) > 64
    fused_shard = (
        sharded
        and config.cutoff == 0
        and not torch.is_grad_enabled()
        and _opt_in_environment_flag("FQ_MPS_SHARD_SVD_STATS")
    )
    if not fused_shard and (wide or not _opt_in_environment_flag("FQ_MPS_SVD_STATS")):
        return None
    width = min(matrix.shape[-2:])
    limit = min(width, int(config.max_bond)) if config.max_bond is not None else width

    def validate(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor) -> bool:
        with torch.profiler.record_function("flagquantum::mps::svd_statistics"):
            values = _stats_launcher()(u, s, vh, limit, config.cutoff)
        if any(rank == 0 for rank, _, _ in values):
            return False
        if fused_shard:
            _SHARD_DIAGNOSTICS["spectra"] += len(values)
            if wide:
                _SHARD_DIAGNOSTICS["wide_spectra"] += len(values)
        statistics.extend(
            (int(rank), gap if rank < width else None, weight)
            for rank, gap, weight in values
        )
        return True

    return validate


@lru_cache(maxsize=1)
def _projection_launcher() -> Callable[..., torch.Tensor]:
    request = KernelRequest(
        semantic_id="mps.factorization.frozen_projection.local",
        device="cuda",
        dtype="complex64",
        layout="mps_frozen_basis",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    selected = _select_cataloged_kernel(
        request, preferred_id="FQKI-TRITON-MPS-013-A", requires_backward=True
    )
    if selected is None:
        raise RuntimeError("No cataloged frozen-basis projection kernel")
    return _load_cataloged_tensor_kernel(selected)


def _bucket_projection(
    u: torch.Tensor,
    matrices: torch.Tensor,
    config: MPSConfig,
    statistics: list[tuple[int, float | None, float]],
) -> tuple[torch.Tensor, ...] | None:
    """Batch equal ranks and unbind once to avoid per-bond select backward."""
    if (
        not matrices.requires_grad
        or config.truncated_gradient != "projected_stop_subspace"
        or matrices.shape[0] < 2
        or not statistics
    ):
        return None
    rank = statistics[0][0]
    mode = _projection_mode(matrices, rank)
    if mode not in ("torch", "triton") or any(r != rank for r, _, _ in statistics):
        return None
    basis = u.detach()[..., :rank]
    if (
        mode == "triton"
        and matrices.is_cuda
        and matrices.dtype == torch.complex64
        and max(matrices.shape[-2:]) <= 32
        and rank <= 16
        and matrices.shape[0] * matrices.shape[1] <= 65535
        and not torch.cuda.is_current_stream_capturing()
    ):
        projected = _projection_launcher()(basis, matrices)
    else:
        projected = basis.mH @ matrices
    return projected.unbind(0)
