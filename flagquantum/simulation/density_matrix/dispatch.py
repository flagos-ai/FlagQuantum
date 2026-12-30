"""Catalog authorization for the density-matrix batched matrix product.

The density-matrix simulator contracts a batched operator with a batched
density matrix. That product is the ``numerics.matmul.complex_batched``
semantic, and this module is its first catalog-authorized consumer: the route question is
asked once here, from the operands' own declared device and precision, so the
simulator never spells an execution device itself.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import cast

import torch

from flagquantum.simulation.kernels.catalog import (
    KernelImplementation,
    KernelMatchResult,
    KernelRequest,
    match_kernel_implementations,
)
from flagquantum.simulation.kernels.dispatch import (
    _load_cataloged_kernel,
    _load_cataloged_tensor_kernel,
    _operand_kernel_axis,
    _require_cataloged_kernel,
    _select_cataloged_kernel,
)

_IMPLEMENTATION_ID = "FQKI-TRITON-NUM-001-A"
_SEMANTIC_ID = "numerics.matmul.complex_batched"
_LAYOUT = "batched_matrix"

_STATS = {"cataloged_routes": 0, "reference_routes": 0}


def density_matmul_route_stats() -> dict[str, int]:
    """Return how many dense density-matrix products took each route."""

    return dict(_STATS)


def reset_density_matmul_route_stats() -> None:
    """Reset the route counters so a focused test can observe one call."""

    _STATS["cataloged_routes"] = 0
    _STATS["reference_routes"] = 0


def _density_matmul_kernel_match(
    *,
    device_type: str,
    dtype: str,
) -> KernelMatchResult:
    """Match the batched complex matmul semantic against its catalog contract."""

    return match_kernel_implementations(
        KernelRequest(
            semantic_id=_SEMANTIC_ID,
            device=device_type,
            dtype=dtype,
            layout=_LAYOUT,
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


def _require_density_matmul_kernel(
    *, device_type: str, dtype: str
) -> KernelImplementation:
    """Return the catalog-authorized implementation or fail closed on catalog drift."""

    return _require_cataloged_kernel(
        _density_matmul_kernel_match(device_type=device_type, dtype=dtype),
        implementation_id=_IMPLEMENTATION_ID,
        description="batched complex matrix product kernel",
    )


def _density_matmul_implementation(
    left: torch.Tensor, right: torch.Tensor
) -> KernelImplementation | None:
    """Select the compatible entry for a pair of batched matrices."""

    if left.ndim != 3 or right.ndim != 3:
        return None
    axis = _operand_kernel_axis((left, right))
    if axis is None:
        return None
    device_type, dtype = axis
    needs_backward = torch.is_grad_enabled() and (
        left.requires_grad or right.requires_grad
    )
    return _select_cataloged_kernel(
        KernelRequest(
            semantic_id=_SEMANTIC_ID,
            device=device_type,
            dtype=dtype,
            layout=_LAYOUT,
            direction="forward",
            addressing=("local",),
        ),
        preferred_id=_IMPLEMENTATION_ID,
        requires_backward=needs_backward,
    )


def _density_matmul_declared(left: torch.Tensor, right: torch.Tensor) -> bool:
    return _density_matmul_implementation(left, right) is not None


def _apply_cataloged_density_matmul(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    implementation: KernelImplementation,
) -> torch.Tensor:
    return _load_cataloged_tensor_kernel(implementation)(left, right)


@lru_cache(maxsize=8)
def _local_density_launcher(
    device: str, dtype: str, requires_backward: bool = False
) -> Callable[..., torch.Tensor | None] | None:
    """Resolve once per operand axis. The catalog contains only static metadata."""
    implementation = _select_cataloged_kernel(
        KernelRequest(
            semantic_id="numerics.density.local_sandwich",
            device=device,
            dtype=dtype,
            layout="contiguous_density",
            direction="forward",
            addressing=("local",),
        ),
        preferred_id=(
            "FQKI-TRITON-NUM-003-C"
            if dtype == "complex128"
            else "FQKI-TRITON-NUM-003-A"
        ),
        requires_backward=requires_backward,
    )
    if implementation is None:
        return None
    return cast(
        Callable[..., torch.Tensor | None], _load_cataloged_kernel(implementation)
    )


@lru_cache(maxsize=4)
def _packed_density_launcher(
    requires_backward: bool = False,
    *,
    dtype: str = "complex64",
) -> Callable[..., None] | None:
    implementation = _select_cataloged_kernel(
        KernelRequest(
            semantic_id="numerics.density.local_sandwich",
            device="cuda",
            dtype=dtype,
            layout="packed_hermitian",
            direction="forward",
            addressing=("local",),
        ),
        preferred_id=(
            "FQKI-TRITON-NUM-003-D"
            if dtype == "complex128"
            else "FQKI-TRITON-NUM-003-B"
        ),
        requires_backward=requires_backward,
    )
    if implementation is None:
        return None
    return cast(Callable[..., None], _load_cataloged_kernel(implementation))


def _density_bmm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Contract two batched complex matrices through the authorized route.

    Where the catalog declares no fused implementation for these operands,
    ``torch.bmm`` is the reference route: it is the semantic authority and the
    test oracle, and it must stay runnable with no accelerator toolchain
    installed. Every product is counted, so which route ran is observable.
    """

    if left.is_conj() or left.is_neg():
        left = left.resolve_conj().resolve_neg()
    if right.is_conj() or right.is_neg():
        right = right.resolve_conj().resolve_neg()
    implementation = _density_matmul_implementation(left, right)
    if implementation is not None:
        result = _apply_cataloged_density_matmul(
            left, right, implementation=implementation
        )
        _STATS["cataloged_routes"] += 1
        return result
    _STATS["reference_routes"] += 1
    return torch.bmm(left, right)


__all__ = (
    "_apply_cataloged_density_matmul",
    "_density_bmm",
    "_density_matmul_declared",
    "_density_matmul_kernel_match",
    "_require_density_matmul_kernel",
    "density_matmul_route_stats",
    "reset_density_matmul_route_stats",
)
