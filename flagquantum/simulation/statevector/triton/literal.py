"""Adapters for the literal statevector Triton kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from ...kernels.triton.statevector import literal as _literal

if TYPE_CHECKING:
    from flagquantum.core.ir.circuit import CircuitIR


def prepare_layers(ir: CircuitIR, dt: torch.dtype) -> Callable[[], torch.Tensor]:
    """Prepare literal rotation and CX layers from the provider."""
    return _literal.prepare_layers(ir, dt)


def real_outer(
    left: torch.Tensor, right: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Write a small real sum of products directly to complex storage."""
    return _literal.real_outer(left, right, dtype)
