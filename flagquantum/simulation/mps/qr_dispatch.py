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
from ._profiling import record_function
from .models import MPSConfig
from .qr_validation import _native_qr_only
from .training_policy import cuda_stream_is_capturing

_QR = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]


def _allow_pair_qr(config: MPSConfig, n_qubits: int) -> bool:
    """A change of basis must not feed a later truncated split."""
    return (
        config.cutoff <= 0
        and (
            config.max_bond is None or int(config.max_bond).bit_length() > n_qubits // 2
        )
        and _opt_in_environment_flag("FQ_TRITON_MPS_QR")
    )


def _allow_pair_qr_recovery() -> bool:
    """Allow Triton only to recover a failed native batched QR factorization."""
    return _opt_in_environment_flag("FQ_TRITON_MPS_QR_RECOVERY")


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
        _native_qr_only()
        or not matrix.is_cuda
        or matrix.dtype != torch.complex64
        or matrix.requires_grad
        or matrix.ndim not in (3, 4)
        or cuda_stream_is_capturing(matrix.device)
    ):
        return None
    rows, cols = matrix.shape[-2:]
    if (
        not 0 < matrix.numel() < 2**30
        or max(rows, cols) > 64
        # On A800 only tall/skinny single matrices up to 16x64 benefit from
        # the square-tile Triton kernel. Wider single tiles stay native.
        or (
            matrix.numel() == rows * cols
            and max(rows, cols) > 32
            and min(rows, cols) > 16
        )
    ):
        return None
    with record_function("flagquantum::mps::triton_qr"):
        return _qr_launcher()(matrix)


_GateQR = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None
]


@lru_cache(maxsize=1)
def _gate_qr_launcher() -> _GateQR:
    request = KernelRequest(
        semantic_id="mps.contract.two_site_gate_qr.local",
        device="cuda",
        dtype="complex64",
        layout="mps_two_site",
        direction="forward",
        addressing=("local",),
        providers=("triton",),
    )
    implementation = _require_cataloged_kernel(
        match_kernel_implementations(request),
        implementation_id="FQKI-TRITON-MPS-010-A",
        description="MPS two-site gate QR",
    )
    return cast(_GateQR, _load_cataloged_kernel(implementation))


def _try_gate_qr(
    left: torch.Tensor,
    gate: torch.Tensor,
    right: torch.Tensor,
    config: MPSConfig,
    n_qubits: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Limit the fused path to small, untruncated forward contractions."""
    if (
        _native_qr_only()
        or not left.is_cuda
        or not _opt_in_environment_flag("FQ_TRITON_MPS_GATE_QR")
        or not _opt_in_environment_flag("FQ_TRITON_MPS_TWO_SITE")
        or not _allow_pair_qr(config, n_qubits)
        or left.ndim != 4
    ):
        return None
    batch, outer, physical, bond = left.shape
    if (
        physical != 2
        or outer not in (1, 2, 4, 8, 16)
        or not 1 <= bond <= 32
        or not 0 < batch <= 65535
        or right.shape != (batch, bond, 2, outer)
        or gate.shape not in ((4, 4), (batch, 4, 4))
        or (config.max_bond is not None and 2 * outer > config.max_bond)
        or any(
            x.device != left.device or x.dtype != torch.complex64 or x.requires_grad
            for x in (left, gate, right)
        )
        or cuda_stream_is_capturing(left.device)
    ):
        return None
    with record_function("flagquantum::mps::gate_qr"):
        return _gate_qr_launcher()(left, gate, right)
