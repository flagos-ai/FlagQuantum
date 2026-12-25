"""Opt-in local MPS defaults for measured A800 workloads."""

from __future__ import annotations

import os
from importlib.util import find_spec

import torch


def cuda_stream_is_capturing(device: torch.device) -> bool:
    """Check capture on the tensor's device even when a different GPU is current."""
    backend = torch.get_device_module(device)
    with backend.device(device):
        return bool(backend.is_current_stream_capturing())


def _auto_enabled(device: torch.device) -> bool:
    """Keep unmeasured devices and graph capture on their existing paths."""
    return (
        os.getenv("FQ_MPS_AUTO") == "1"
        and device.type == "cuda"
        and not torch.is_inference_mode_enabled()
        and not cuda_stream_is_capturing(device)
        and str(torch.get_device_module(device).get_device_name(device)).startswith(
            "NVIDIA A800"
        )
    )


def _training_mode(name: str, device: torch.device) -> str | None:
    """An explicit per-operation switch always wins, including an opt-out."""
    override = os.getenv(name)
    if override is not None or not _auto_enabled(device):
        return override
    if name == "FQ_MPS_TRAINING_ROTATIONS":
        return "triton" if find_spec("triton") is not None else "torch"
    if name == "FQ_MPS_SVD_STREAMS":
        return "1"
    return None


def mps_svd_driver(device: torch.device) -> str:
    """Resolve the forward factorization driver without enabling it globally."""
    explicit = os.getenv("FQ_MPS_SVD_DRIVER")
    if explicit is not None:
        return explicit.strip()
    return "auto" if _auto_enabled(device) else "gesvd"


def _projection_mode(matrices: torch.Tensor, rank: int) -> str | None:
    """Larger batched GEMMs can perturb the next truncated subspace."""
    explicit = os.getenv("FQ_MPS_SVD_PROJECTION")
    if explicit is not None:
        return explicit
    if (
        matrices.dtype == torch.complex64
        and matrices.shape[1] == 1
        and max(matrices.shape[-2:]) <= 64
        and rank <= 32
        and _auto_enabled(matrices.device)
    ):
        return "torch"
    return None
