"""Shared launch geometry and address bounds for flat statevectors."""

from __future__ import annotations

import torch

from . import FLAT_LOCAL_MAX_AMPLITUDES


def _cdiv(n: int, block: int) -> int:
    return (n + block - 1) // block


def _require_flat_local_address(state: torch.Tensor) -> None:
    """Reject a state too large for the kernels' linear addressing contract."""

    if state.numel() > FLAT_LOCAL_MAX_AMPLITUDES:
        raise ValueError(
            "flat local statevector kernels address at most "
            f"{FLAT_LOCAL_MAX_AMPLITUDES} amplitudes, got {state.numel()}"
        )
