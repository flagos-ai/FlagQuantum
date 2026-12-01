"""Identity and Pauli X."""

from __future__ import annotations

import torch

from .._exchange import exchange_pairs
from .._validation import validate_inplace_state


def apply_i_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Validate an identity operation and return the state without a launch."""
    validate_inplace_state(state, (target_bit,))
    return state


def apply_x_inplace(state: torch.Tensor, target_bit: int) -> torch.Tensor:
    """Apply X by swapping target-zero/one amplitudes; bit 0 is the LSB."""
    return exchange_pairs(state, (target_bit,))


__all__ = ["apply_i_inplace", "apply_x_inplace"]
