"""Canonical MPS sweeps and pure-state truncation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from flagquantum.errors import CapabilityError


def canonicalize(sites: list[torch.Tensor], start: int, stop: int) -> None:
    """Make both environments isometric before computing Schmidt weights."""
    for i in range(start):
        x, y = sites[i : i + 2]
        q, r = torch.linalg.qr(x.flatten(1, 2))
        sites[i] = q.reshape(*x.shape[:3], -1)
        sites[i + 1] = (r @ y.flatten(2)).reshape(y.size(0), -1, *y.shape[2:])
    for i in range(len(sites) - 1, stop - 1, -1):
        x, y = sites[i - 1 : i + 1]
        q, r = torch.linalg.qr(y.flatten(2).mH)
        sites[i] = q.mH.reshape(y.size(0), -1, *y.shape[2:])
        sites[i - 1] = (x.flatten(1, 2) @ r.mH).reshape(*x.shape[:3], -1)


@dataclass
class Truncation:
    """Accumulate trace distances by the triangle inequality along each trajectory."""

    cap: int | None
    tolerance: float | None
    bounds: torch.Tensor
    discarded: torch.Tensor
    cuts: int = 0

    def split(self, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, rows, cols = matrix.shape
        limit = min(rows, cols, self.cap or rows)
        if matrix.is_meta:
            return matrix.new_empty(batch, rows, limit), matrix.new_empty(
                batch, limit, cols
            )
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        weights = s.double().square()
        tails = weights.flip(1).cumsum(1).flip(1)
        tails = torch.cat((tails / tails[:, :1], torch.zeros_like(tails[:, :1])), dim=1)
        # Reserve half of the remaining budget for later gates and routing.
        share = torch.zeros_like(self.bounds)
        if self.tolerance is not None:
            share = ((self.tolerance - self.bounds) / 2).square()
        needed = (tails[:, 1:] > share[:, None]).sum(1) + 1
        rank = min(limit, int(needed.max()))
        loss = tails[:, rank]
        self.bounds = (self.bounds + loss.sqrt()).clamp_max(1)
        self.discarded += loss
        if not torch.isfinite(self.bounds).all() or (
            self.tolerance is not None and self.bounds.max() > self.tolerance
        ):
            raise CapabilityError(
                "MPS trace distance bound exceeds max_trace_distance. Increase max_bond or the memory budget"
            )
        self.cuts += int(bool(loss.any()))
        kept = s[:, :rank]
        normalized = kept / torch.linalg.vector_norm(kept, dim=1, keepdim=True)
        return u[:, :, :rank].contiguous(), normalized.unsqueeze(2) * vh[:, :rank]
