"""Toffoli and controlled SWAP."""

from __future__ import annotations

import torch

from .._exchange import exchange_pairs


def apply_ccx_inplace(
    state: torch.Tensor,
    first_control_bit: int,
    second_control_bit: int,
    target_bit: int,
) -> torch.Tensor:
    """Apply X only where both distinct control bits are one (Toffoli)."""
    return exchange_pairs(state, (target_bit,), (first_control_bit, second_control_bit))


def apply_cswap_inplace(
    state: torch.Tensor, control_bit: int, first_bit: int, second_bit: int
) -> torch.Tensor:
    """Swap two target bits only where the distinct control bit is one (Fredkin)."""
    return exchange_pairs(state, (first_bit, second_bit), (control_bit,))


__all__ = ["apply_ccx_inplace", "apply_cswap_inplace"]
