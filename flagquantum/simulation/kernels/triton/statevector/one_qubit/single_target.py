"""Single-qubit gates acting on amplitude pairs."""

from __future__ import annotations

import math

import torch

from .._target_pairs import apply_target_pairs


def apply_h_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply H to a contiguous complex64 state, using LSB bit numbering."""
    return apply_target_pairs(state, (target_bit,), "h")


def apply_y_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply Y = [[0, -i], [i, 0]], using LSB bit numbering."""
    return apply_target_pairs(state, (target_bit,), "y")


def apply_sx_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply the principal square root of X, retaining its full phase."""
    return apply_target_pairs(state, (target_bit,), "sx")


def apply_sxdg_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply the adjoint of SX."""
    return apply_target_pairs(state, (target_bit,), "sxdg")


def apply_rx_inplace(
    state: torch.Tensor, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta X/2); theta is a finite scalar or device FP32 tensor.

    Tensor angles have shape (), (1,), or (B,), for shared or per-sample angles.
    The state has shape (N,) or (B, N). Return the same tensor; no autograd.
    """
    return apply_target_pairs(state, (target_bit,), "rx", theta)


def apply_ry_inplace(
    state: torch.Tensor, target_bit: int, theta: float | torch.Tensor
) -> torch.Tensor:
    """Apply exp(-i theta Y/2), with the same contract as apply_rx_inplace."""
    return apply_target_pairs(state, (target_bit,), "ry", theta)


def apply_u2_inplace(
    state: torch.Tensor,
    target_bit: int,
    phi: float | torch.Tensor,
    lbd: float | torch.Tensor,
) -> torch.Tensor:
    """Apply U2(phi, lambda) = U3(pi/2, phi, lambda)."""
    return apply_target_pairs(state, (target_bit,), "u3", math.pi / 2, phi, lbd)


def apply_u3_inplace(
    state: torch.Tensor,
    target_bit: int,
    theta: float | torch.Tensor,
    phi: float | torch.Tensor,
    lbd: float | torch.Tensor,
) -> torch.Tensor:
    """Apply U3(theta, phi, lambda), including the phase convention of its matrix.

    Each angle independently follows the scalar/(1,)/(B,) FP32 contract of RX.
    This also handles U3 instructions emitted by FlagQuantum's compiler.
    """
    return apply_target_pairs(state, (target_bit,), "u3", theta, phi, lbd)


__all__ = [
    "apply_h_inplace",
    "apply_y_inplace",
    "apply_sx_inplace",
    "apply_sxdg_inplace",
    "apply_rx_inplace",
    "apply_ry_inplace",
    "apply_u2_inplace",
    "apply_u3_inplace",
]
