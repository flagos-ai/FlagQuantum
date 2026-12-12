"""Catalog authorization for fused MPS environment transfers."""

from __future__ import annotations

import os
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

_TRANSFER_IMPLEMENTATION_ID = "FQKI-TRITON-MPS-004-A"
_CHANNELS_IMPLEMENTATION_ID = "FQKI-TRITON-MPS-005-A"
_MAX_BOND = 32
_MAX_CONTRACTION_WORK = 1 << 22
_MAX_CHANNELS = 32
_MAX_CHANNEL_BOND = 16
_MAX_CHANNEL_CONTRACTION_WORK = 1 << 23
_DISABLED_VALUES = frozenset({"0", "false", "off", "no"})


def _mps_environment_transfer_rollout_enabled() -> bool:
    """Return whether the evidenced MPS-004 default route is enabled."""

    return (
        os.getenv("FQ_TRITON_MPS_ENVIRONMENT", "1").strip().lower()
        not in _DISABLED_VALUES
    )


def _mps_environment_channels_rollout_enabled() -> bool:
    """Return whether the evidenced MPS-005 default route is enabled."""

    return (
        os.getenv("FQ_TRITON_MPS_ENVIRONMENT", "1").strip().lower()
        not in _DISABLED_VALUES
    )


def _mps_environment_kernel_implementation(
    environment: torch.Tensor,
    tensor: torch.Tensor,
) -> KernelImplementation | None:
    """Return the authorized launcher record for an eligible request."""

    if (
        not _mps_environment_transfer_rollout_enabled()
        or environment.ndim != 3
        or tensor.ndim != 4
    ):
        return None
    batch, left_dim, physical_dim, right_dim = tensor.shape
    if physical_dim != 2 or environment.shape != (batch, left_dim, left_dim):
        return None
    contraction_work = batch * left_dim * left_dim * right_dim * right_dim
    if not (
        not environment.requires_grad
        and not tensor.requires_grad
        and environment.is_contiguous()
        and tensor.is_contiguous()
        and not environment.is_conj()
        and not environment.is_neg()
        and not tensor.is_conj()
        and not tensor.is_neg()
        and batch > 0
        and 0 < left_dim <= _MAX_BOND
        and 0 < right_dim <= _MAX_BOND
        and contraction_work <= _MAX_CONTRACTION_WORK
    ):
        return None
    return _find_cataloged_operand_kernel(
        (environment, tensor),
        _mps_environment_kernel_match,
        _TRANSFER_IMPLEMENTATION_ID,
    )


def _mps_environment_kernel_enabled(
    environment: torch.Tensor,
    tensor: torch.Tensor,
) -> bool:
    """Report eligibility without importing a launcher."""
    return _mps_environment_kernel_implementation(environment, tensor) is not None


def _mps_environment_channels_kernel_implementation(
    channels: torch.Tensor,
    tensor: torch.Tensor,
) -> KernelImplementation | None:
    """Return the authorized launcher record for an eligible request."""

    if (
        not _mps_environment_channels_rollout_enabled()
        or channels.ndim != 4
        or tensor.ndim != 4
    ):
        return None
    channel_count, batch, left_dim, environment_width = channels.shape
    tensor_batch, tensor_left, physical_dim, right_dim = tensor.shape
    if (
        physical_dim != 2
        or environment_width != left_dim
        or tensor_batch != batch
        or tensor_left != left_dim
    ):
        return None
    contraction_work = (
        channel_count * batch * left_dim * left_dim * right_dim * right_dim
    )
    if not (
        not channels.requires_grad
        and not tensor.requires_grad
        and channels.is_contiguous()
        and tensor.is_contiguous()
        and not channels.is_conj()
        and not channels.is_neg()
        and not tensor.is_conj()
        and not tensor.is_neg()
        and 0 < channel_count <= _MAX_CHANNELS
        and batch > 0
        and 0 < left_dim <= _MAX_CHANNEL_BOND
        and 0 < right_dim <= _MAX_CHANNEL_BOND
        and contraction_work <= _MAX_CHANNEL_CONTRACTION_WORK
    ):
        return None
    return _find_cataloged_operand_kernel(
        (channels, tensor),
        _mps_environment_channels_kernel_match,
        _CHANNELS_IMPLEMENTATION_ID,
    )


def _mps_environment_channels_kernel_enabled(
    channels: torch.Tensor,
    tensor: torch.Tensor,
) -> bool:
    """Report eligibility without importing a launcher."""
    return _mps_environment_channels_kernel_implementation(channels, tensor) is not None


@lru_cache(maxsize=32)
def _mps_environment_kernel_match(*, device_type: str, dtype: str) -> KernelMatchResult:
    """Match the environment transfer against its catalog contract."""

    return match_kernel_implementations(
        KernelRequest(
            semantic_id="mps.environment.transfer_identity_z",
            device=device_type,
            dtype=dtype,
            layout="mps_environment",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


@lru_cache(maxsize=32)
def _mps_environment_channels_kernel_match(
    *, device_type: str, dtype: str
) -> KernelMatchResult:
    """Match the multi-channel transfer against its catalog contract."""

    return match_kernel_implementations(
        KernelRequest(
            semantic_id="mps.environment.transfer_channels",
            device=device_type,
            dtype=dtype,
            layout="mps_environment_channels",
            direction="forward",
            addressing=("local",),
            providers=("triton",),
        )
    )


def _require_mps_environment_kernel(
    *, device_type: str, dtype: str
) -> KernelImplementation:
    """Return the connected implementation or fail closed on catalog drift."""

    return _require_cataloged_kernel(
        _mps_environment_kernel_match(device_type=device_type, dtype=dtype),
        implementation_id=_TRANSFER_IMPLEMENTATION_ID,
        description="fused MPS environment-transfer kernel",
    )


def _require_mps_environment_channels_kernel(
    *, device_type: str, dtype: str
) -> KernelImplementation:
    """Return the connected MPS-005 implementation or fail closed."""

    return _require_cataloged_kernel(
        _mps_environment_channels_kernel_match(
            device_type=device_type,
            dtype=dtype,
        ),
        implementation_id=_CHANNELS_IMPLEMENTATION_ID,
        description="fused MPS environment-channel kernel",
    )


def _apply_cataloged_mps_environment(
    environment: torch.Tensor,
    tensor: torch.Tensor,
    *,
    insert_z: bool,
    implementation: KernelImplementation | None = None,
) -> torch.Tensor:
    """Execute the fused transfer after exact catalog authorization."""

    if implementation is None:
        implementation = _require_mps_environment_kernel(
            device_type=environment.device.type,
            dtype=str(environment.dtype).removeprefix("torch."),
        )
    fused_mps_environment_transfer = _load_cataloged_tensor_kernel(implementation)

    return fused_mps_environment_transfer(
        environment,
        tensor,
        insert_z=insert_z,
    )


def _apply_cataloged_mps_environment_channels(
    channels: torch.Tensor,
    tensor: torch.Tensor,
    *,
    implementation: KernelImplementation | None = None,
) -> torch.Tensor:
    """Execute MPS-005 after exact catalog authorization."""

    if implementation is None:
        implementation = _require_mps_environment_channels_kernel(
            device_type=channels.device.type,
            dtype=str(channels.dtype).removeprefix("torch."),
        )
    fused_mps_environment_channels = _load_cataloged_tensor_kernel(implementation)

    return fused_mps_environment_channels(channels, tensor)


def _try_apply_cataloged_mps_environment(
    environment: torch.Tensor,
    tensor: torch.Tensor,
    *,
    insert_z: bool,
) -> torch.Tensor | None:
    """Route an evidenced input to MPS-004 or leave it to the reference path."""

    implementation = _mps_environment_kernel_implementation(environment, tensor)
    if implementation is None:
        return None
    return _apply_cataloged_mps_environment(
        environment,
        tensor,
        insert_z=insert_z,
        implementation=implementation,
    )


def _try_apply_cataloged_mps_environment_channels(
    channels: torch.Tensor,
    tensor: torch.Tensor,
) -> torch.Tensor | None:
    """Route an evidenced input to MPS-005 or leave it to the reference path."""

    implementation = _mps_environment_channels_kernel_implementation(channels, tensor)
    if implementation is None:
        return None
    return _apply_cataloged_mps_environment_channels(
        channels, tensor, implementation=implementation
    )


__all__ = (
    "_apply_cataloged_mps_environment",
    "_apply_cataloged_mps_environment_channels",
    "_mps_environment_channels_rollout_enabled",
    "_mps_environment_channels_kernel_enabled",
    "_mps_environment_channels_kernel_match",
    "_mps_environment_transfer_rollout_enabled",
    "_mps_environment_kernel_enabled",
    "_mps_environment_kernel_match",
    "_require_mps_environment_kernel",
    "_require_mps_environment_channels_kernel",
    "_try_apply_cataloged_mps_environment",
    "_try_apply_cataloged_mps_environment_channels",
)
