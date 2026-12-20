"""Opt-in local MPS defaults for measured A800 workloads."""

from __future__ import annotations

import os
from importlib.util import find_spec

import torch


def _auto_enabled(device: torch.device) -> bool:
    """Keep unmeasured devices and graph capture on their existing paths."""
    return (
        os.getenv("FQ_MPS_AUTO") == "1"
        and device.type == "cuda"
        and not torch.is_inference_mode_enabled()
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.get_device_name(device).startswith("NVIDIA A800")
    )


def _training_mode(name: str, device: torch.device) -> str | None:
    """An explicit per-operation switch always wins, including an opt-out."""
    override = os.getenv(name)
    if override is not None or not _auto_enabled(device):
        return override
    if name == "FQ_MPS_TRAINING_ROTATIONS":
        return "triton" if find_spec("triton") is not None else "torch"
    if name == "FQ_MPS_SVD_PROJECTION":
        return "torch"
    if name == "FQ_MPS_SVD_STREAMS":
        return "1"
    return None
