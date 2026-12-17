"""Validation and layout requirements shared by probability and expectation kernels."""

from __future__ import annotations

import torch


def _validate(state: torch.Tensor) -> None:
    if state.ndim != 2:
        raise ValueError("statevector probabilities require shape [batch, amplitudes]")
    if min(state.shape) <= 0:
        raise ValueError("statevector probability dimensions must be positive")
    if state.dtype not in (torch.complex64, torch.complex128):
        raise ValueError("statevector probabilities require a complex dtype")


def _supported(state: torch.Tensor) -> bool:
    return bool(
        state.is_cuda
        and state.dtype == torch.complex64
        and state.is_contiguous()
        and not state.is_conj()
        and not state.is_neg()
    )
