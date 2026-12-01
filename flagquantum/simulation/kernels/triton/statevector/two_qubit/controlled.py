"""Controlled gates acting on target amplitude pairs."""

from __future__ import annotations

import torch

from .._target_pairs import apply_target_pairs


def apply_ch_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int
) -> torch.Tensor:
    return apply_target_pairs(state, (control_bit, target_bit), "h")


def apply_cy_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int
) -> torch.Tensor:
    """Apply diag(I, Y), preserving control-zero amplitudes exactly."""
    return apply_target_pairs(state, (control_bit, target_bit), "y")


def apply_csx_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int
) -> torch.Tensor:
    return apply_target_pairs(state, (control_bit, target_bit), "sx")


def apply_csxdg_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int
) -> torch.Tensor:
    return apply_target_pairs(state, (control_bit, target_bit), "sxdg")


def apply_crx_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply RX only where control=1, preserving the control-zero amplitudes.

    Bits use LSB numbering and must be distinct. State and angle contracts match
    apply_rx_inplace. This implements diag(I, RX), including its relative phase.
    """
    return apply_target_pairs(state, (control_bit, target_bit), "rx", theta)


def apply_cry_inplace(
    state: torch.Tensor, control_bit: int, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply diag(I, RY), with the same contract as apply_crx_inplace."""
    return apply_target_pairs(state, (control_bit, target_bit), "ry", theta)


__all__ = [
    "apply_ch_inplace",
    "apply_cy_inplace",
    "apply_csx_inplace",
    "apply_csxdg_inplace",
    "apply_crx_inplace",
    "apply_cry_inplace",
]
