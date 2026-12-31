"""Catalog dispatch for MPS truncation diagnostics and frozen projections."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import lru_cache
from typing import cast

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
from .training_policy import _projection_mode, cuda_stream_is_capturing

_Stats = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, int, float], list[list[float]]
]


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


def _component_bounds(factor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Conjugation preserves finiteness. Read the underlying real components
    # in storage order, avoiding a conjugate copy and a matrix-sized mask.
    if factor.is_conj():
        factor = factor.conj()
    if not factor.is_contiguous() and factor.mT.is_contiguous():
        factor = factor.mT
    return torch.aminmax(torch.view_as_real(factor))


def _single_svd_statistics(
    u: torch.Tensor,
    s: torch.Tensor,
    vh: torch.Tensor,
    limit: int,
    cutoff: float,
) -> tuple[int, float | None, float] | None:
    """Validate a complex singleton split and read its cutoff count together."""
    bounds = (*_component_bounds(u), *torch.aminmax(s), *_component_bounds(vh))
    if cutoff > 0:
        # The dispatch width limit keeps the count exactly representable
        # even when the real component type is float32.
        *values, count = torch.stack((*bounds, (s > cutoff).sum())).tolist()
        rank = max(1, min(int(count), limit))
    else:
        values = torch.stack(bounds).tolist()
        rank = limit
    if not all(map(math.isfinite, values)):
        return None
    if rank == s.shape[-1]:
        return rank, None, 0.0
    gap = (s[0, rank - 1] - s[0, rank]).abs()
    weight = s[0, rank:].square().sum()
    gap_value, weight_value = torch.stack((gap, weight)).tolist()
    return rank, gap_value, weight_value


def _svd_validator(
    matrix: torch.Tensor,
    config: MPSConfig,
    statistics: list[tuple[int, float | None, float]],
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool] | None:
    """Provide a check that collects diagnostics only after a successful solve."""
    if (
        not matrix.is_cuda
        or matrix.requires_grad
        or matrix.dtype not in (torch.complex64, torch.complex128)
        or matrix.ndim not in (3, 4)
        or matrix.shape[-3] != 1
        or matrix.shape[0] > 65535
        or not matrix.numel()
        or (config.max_bond is not None and config.max_bond < 1)
    ):
        return None
    width = min(matrix.shape[-2:])
    use_triton = (
        matrix.dtype == torch.complex64
        and max(matrix.shape[-2:]) <= 2048
        and _opt_in_environment_flag("FQ_MPS_SVD_STATS")
    )
    if not use_triton and (matrix.ndim != 3 or width > 2**24):
        return None
    if cuda_stream_is_capturing(matrix.device):
        return None
    limit = min(width, int(config.max_bond)) if config.max_bond is not None else width

    if not use_triton:

        def validate_single(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor) -> bool:
            row = _single_svd_statistics(u, s, vh, limit, config.cutoff)
            if row is None:
                return False
            statistics.append(row)
            return True

        return validate_single

    def validate(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor) -> bool:
        with torch.profiler.record_function("flagquantum::mps::svd_statistics"):
            values = _stats_launcher()(u, s, vh, limit, config.cutoff)
        if any(rank == 0 for rank, _, _ in values):
            return False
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
        and not cuda_stream_is_capturing(matrices.device)
    ):
        projected = _projection_launcher()(basis, matrices)
    else:
        projected = basis.mH @ matrices
    return projected.unbind(0)
