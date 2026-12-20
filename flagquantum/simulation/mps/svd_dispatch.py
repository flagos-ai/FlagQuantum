"""Catalog dispatch for forward-only, single-sample MPS truncation checks."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import cast

import torch

from ..kernels.catalog import KernelRequest, match_kernel_implementations
from ..kernels.dispatch import (
    _load_cataloged_kernel,
    _opt_in_environment_flag,
    _require_cataloged_kernel,
)
from .models import MPSConfig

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


def _svd_validator(
    matrix: torch.Tensor,
    config: MPSConfig,
    statistics: list[tuple[int, float | None, float]],
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], bool] | None:
    """Provide a check that collects diagnostics only after a successful solve."""
    if (
        not matrix.is_cuda
        or not _opt_in_environment_flag("FQ_MPS_SVD_STATS")
        or matrix.requires_grad
        or matrix.dtype != torch.complex64
        or matrix.ndim not in (3, 4)
        or matrix.shape[-3] != 1
        or matrix.shape[0] > 65535
        or not matrix.numel()
        or max(matrix.shape[-2:]) > 64
        or torch.cuda.is_current_stream_capturing()
        or (config.max_bond is not None and config.max_bond < 1)
    ):
        return None
    width = min(matrix.shape[-2:])
    limit = min(width, int(config.max_bond)) if config.max_bond is not None else width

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
