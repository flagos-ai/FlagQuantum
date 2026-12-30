"""Exact two-level halo packing by fermionic occupation parity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .evolution import Problem
    from .shard import Partition


def preserves_parity(p: Problem) -> bool:
    """Require exact structural zeros, including in the initial density."""
    if (
        not p.fermionic
        or p.initial.shape != (2, 2)
        or p.initial_blocks is not None
        or p.require_gradients
        or p.drives
        or p.collapse
        or p.rk_tolerance is not None
    ):
        return False
    operators = (p.initial, p.hamiltonian, *p.couplings)
    checks = []
    for op, odd in zip(operators, (False, False, *p.fermionic), strict=True):
        if not isinstance(op, torch.Tensor) or op.shape != (2, 2) or op.requires_grad:
            return False
        # Diagonal H and even couplings preserve the pattern. Both an odd
        # operator and its adjoint flip it, just as a binary link flips parity.
        checks.append((op.diagonal() if odd else op.flip(1).diagonal()) == 0)
    return not any(v.requires_grad for v in p.coefficients) and bool(
        torch.cat(checks).all()
    )


@dataclass(frozen=True)
class ParityHalo:
    send: torch.Tensor
    receive: torch.Tensor

    @classmethod
    def build(cls, p: Problem, part: Partition) -> ParityHalo:
        """Infer parity from local links without enumerating remote occupations."""
        n = part.size
        if not n:
            empty = torch.empty(0, dtype=torch.long, device=p.initial.device)
            return cls(empty, empty)
        groups = list(zip(p.fermionic, part.domain.edges, strict=True))
        # Each occupied binary digit contributes exactly one lower link.
        children = torch.cat([edges[:, 1] for odd, edges in groups if odd])
        parity = torch.bincount(children[children < n], minlength=n) % 2
        remote = parity.new_zeros(part.domain.total - n)
        for odd, edges in groups:
            for source, target in ((0, 1), (1, 0)):
                cross = edges[:, source] >= n
                owned = edges[cross, target]
                outside = edges[cross, source] - n
                # All local neighbors agree on each remote row's parity.
                remote.index_fill_(0, outside[parity[owned] != int(odd)], 1)

        def entries(rows: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
            # Even rows carry (00,11), odd rows carry (01,10).
            return (
                torch.stack((4 * rows + bits, 4 * rows + 3 - bits), 1)
                .flatten()
                .to(p.initial.device)
            )

        rows = torch.tensor(part.indices, dtype=torch.long, device="cpu")
        return cls(
            entries(rows, parity[rows]),
            entries(torch.arange(len(remote), device="cpu"), remote),
        )

    def pack(self, state: torch.Tensor) -> torch.Tensor:
        return state.flatten().index_select(0, self.send).reshape(-1, 2)

    def unpack(self, payload: torch.Tensor) -> torch.Tensor:
        result = payload.new_zeros(4 * len(payload))
        return result.index_copy_(0, self.receive, payload.flatten()).view(-1, 2, 2)
