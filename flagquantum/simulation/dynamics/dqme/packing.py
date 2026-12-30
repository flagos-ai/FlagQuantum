"""Real coordinates for Hermitian auxiliary density operators."""

from __future__ import annotations

import torch


class HermitianPacking:
    """Keep real entries on and above the diagonal and imaginary entries below."""

    def __init__(self, reference: torch.Tensor) -> None:
        indices = torch.arange(reference.shape[-1], device=reference.device)
        self.upper = indices[:, None] <= indices
        self.diagonal = indices[:, None] == indices

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(self.upper, x.real, x.imag)

    def max_abs(self, x: torch.Tensor) -> torch.Tensor:
        """Measure complex entries, including both packed off-diagonal components."""
        return self.unpack(x).abs().amax()

    def unpack(self, x: torch.Tensor) -> torch.Tensor:
        real = torch.where(self.upper, x, x.mT)
        imag = torch.where(self.upper, -x.mT, x).masked_fill(self.diagonal, 0)
        return torch.complex(real, imag)
