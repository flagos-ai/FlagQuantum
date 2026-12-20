"""Opt-in exact pair QR with catalog authorization."""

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

_QR = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]


def _allow_pair_qr(config: MPSConfig, wires: int) -> bool:
    """A change of basis must not feed a later truncated split."""
    return (
        config.cutoff <= 0
        and (config.max_bond is None or int(config.max_bond).bit_length() > wires // 2)
        and _opt_in_environment_flag("FQ_TRITON_MPS_QR")
    )


@lru_cache(maxsize=1)
def _qr_launcher() -> _QR:
    request = KernelRequest(
        semantic_id="mps.factorization.reduced_qr.local",
        device="cuda",
        dtype="complex64",
        layout="mps_pair_matrix",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    implementation = _require_cataloged_kernel(
        match_kernel_implementations(request),
        implementation_id="FQKI-TRITON-MPS-009-A",
        description="MPS reduced QR",
    )
    return cast(_QR, _load_cataloged_kernel(implementation))


def _try_pair_qr(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not matrix.is_cuda
        or matrix.dtype != torch.complex64
        or matrix.requires_grad
        or matrix.ndim not in (3, 4)
        or not 0 < matrix.numel() < 2**30
        or max(matrix.shape[-2:]) > 64
        # On A800 a single 64x64 solve is faster in the native solver.
        or (
            max(matrix.shape[-2:]) > 32
            and matrix.numel() == matrix.shape[-2] * matrix.shape[-1]
        )
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    with torch.profiler.record_function("flagquantum::mps::triton_qr"):
        return _qr_launcher()(matrix)
