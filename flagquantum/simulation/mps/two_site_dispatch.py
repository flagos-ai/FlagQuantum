"""Catalog authorization for fused MPS two-site contractions."""

from __future__ import annotations

from functools import lru_cache

import torch

from flagquantum.simulation.kernels.catalog import (
    KernelImplementation,
    KernelMatchResult,
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.kernels.dispatch import (
    _find_cataloged_operand_kernel,
    _load_cataloged_tensor_kernel,
    _require_cataloged_kernel,
)

_TWO_SITE_IMPLEMENTATION_ID = "FQKI-TRITON-MPS-001-A"
_PROJECTED_IMPLEMENTATION_ID = "FQKI-TRITON-MPS-002-A"


@lru_cache(maxsize=32)
def _mps_two_site_kernel_match(*, device_type: str, dtype: str) -> KernelMatchResult:
    """Match the fused two-site contraction against its catalog contract."""

    return match_kernel_implementations(
        KernelRequest(
            semantic_id="mps.contract.two_site_gate",
            device=device_type,
            dtype=dtype,
            layout="mps_two_site",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


@lru_cache(maxsize=None)
def _require_mps_two_site_kernel(
    *, device_type: str, dtype: str
) -> KernelImplementation:
    """Return the connected implementation or fail closed on catalog drift."""

    return _require_cataloged_kernel(
        _mps_two_site_kernel_match(device_type=device_type, dtype=dtype),
        implementation_id=_TWO_SITE_IMPLEMENTATION_ID,
        description="fused MPS two-site kernel",
    )


def _apply_cataloged_mps_two_site(
    left: torch.Tensor,
    gate: torch.Tensor,
    right: torch.Tensor,
    *,
    implementation: KernelImplementation | None = None,
) -> torch.Tensor:
    """Execute the fused contraction after exact catalog authorization."""

    if implementation is None:
        implementation = _require_mps_two_site_kernel(
            device_type=left.device.type, dtype=str(left.dtype).removeprefix("torch.")
        )
    fused_mps_two_site = _load_cataloged_tensor_kernel(implementation)

    return fused_mps_two_site(left, gate, right)


def _mps_two_site_implementation(
    left: torch.Tensor, gate: torch.Tensor, right: torch.Tensor
) -> KernelImplementation | None:
    return _find_cataloged_operand_kernel(
        (left, gate, right), _mps_two_site_kernel_match, _TWO_SITE_IMPLEMENTATION_ID
    )


@lru_cache(maxsize=32)
def _mps_projected_two_site_kernel_match(
    *, device_type: str, dtype: str
) -> KernelMatchResult:
    """Match the projected two-site contraction against its catalog contract."""

    return match_kernel_implementations(
        KernelRequest(
            semantic_id="mps.contract.two_site_gate_projected",
            device=device_type,
            dtype=dtype,
            layout="projected_range",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


@lru_cache(maxsize=None)
def _require_mps_projected_two_site_kernel(
    *, device_type: str, dtype: str
) -> KernelImplementation:
    """Return the projected implementation or fail closed on catalog drift."""

    return _require_cataloged_kernel(
        _mps_projected_two_site_kernel_match(
            device_type=device_type,
            dtype=dtype,
        ),
        implementation_id=_PROJECTED_IMPLEMENTATION_ID,
        description="projected MPS two-site kernel",
    )


def _apply_cataloged_mps_projected_two_site(
    left: torch.Tensor,
    gate: torch.Tensor,
    right: torch.Tensor,
    projection: torch.Tensor,
    *,
    implementation: KernelImplementation | None = None,
) -> torch.Tensor:
    """Execute the projected contraction after catalog authorization."""

    if implementation is None:
        implementation = _require_mps_projected_two_site_kernel(
            device_type=left.device.type, dtype=str(left.dtype).removeprefix("torch.")
        )
    fused_mps_range_projection = _load_cataloged_tensor_kernel(implementation)

    return fused_mps_range_projection(left, gate, right, projection)


def _mps_projected_two_site_implementation(
    left: torch.Tensor,
    gate: torch.Tensor,
    right: torch.Tensor,
    projection: torch.Tensor,
) -> KernelImplementation | None:
    return _find_cataloged_operand_kernel(
        (left, gate, right, projection),
        _mps_projected_two_site_kernel_match,
        _PROJECTED_IMPLEMENTATION_ID,
    )


__all__ = (
    "_apply_cataloged_mps_projected_two_site",
    "_apply_cataloged_mps_two_site",
    "_mps_projected_two_site_kernel_match",
    "_mps_two_site_kernel_match",
    "_require_mps_projected_two_site_kernel",
    "_require_mps_two_site_kernel",
)
