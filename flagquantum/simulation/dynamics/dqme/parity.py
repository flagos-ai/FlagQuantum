"""Exact two-level hierarchy evolution by fermionic occupation parity."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .evolution import Problem
    from .generator import Generator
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
class ParityLayout:
    bits: torch.Tensor

    @classmethod
    def tiers(cls, p: Problem) -> ParityLayout:
        """Match the tier, binary degree and bosonic multiset order of graded edges."""
        f = p.fermion_modes
        b = sum(p.mode_counts) - f
        runs = []
        for depth in range(p.max_tier + 1 if b else min(f, p.max_tier) + 1):
            for k in range(0 if b else depth, min(depth, f) + 1):
                count = math.comb(f, k) * (
                    math.comb(b + depth - k - 1, depth - k) if b else 1
                )
                runs.append(torch.full((count,), bool(k % 2), device="cpu"))
        return cls(torch.cat(runs).to(p.initial.device))

    @classmethod
    def build(cls, p: Problem, part: Partition) -> ParityLayout:
        """Infer parity from local links without enumerating remote occupations."""
        n = part.size
        if not n:
            return cls(torch.empty(0, dtype=torch.bool, device=p.initial.device))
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

        return cls(torch.cat((parity, remote)).bool().to(p.initial.device))

    def unpack(self, state: torch.Tensor) -> torch.Tensor:
        """Restore a checkpoint in the public density-matrix representation."""
        diag = torch.diag_embed(state)
        return torch.where(self.bits[:, None, None], diag.flip(-1), diag)


Reduction = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class ParityAction:
    """Store one complex value per physical row, in column row XOR parity."""

    def __init__(self, gen: Generator, layout: ParityLayout):
        self.layout = layout
        owned = gen.domain.owned if gen.domain is not None else len(gen.decay)
        assert isinstance(gen.h, torch.Tensor)
        h = gen.h.diagonal()
        energy = -1j * (h - h.flip(0))
        self.free = layout.bits[:owned, None] * energy - gen.decay[:owned, None]
        self.terms: list[tuple[bool, torch.Tensor, torch.Tensor, Reduction]] = []
        for term in gen.graded:
            op = term.operator
            assert isinstance(op, torch.Tensor)
            # Left multiplication flips the source row for an odd operator.
            # The right factor is selected by the source column instead.
            left = (op.flip(1) if term.odd else op).diagonal().contiguous()
            right = torch.where(layout.bits[:, None], left.flip(0), left)
            reduce: Reduction = term.reduce
            if term.csr is not None:
                # Retain only sorted links, not the original edge tables.
                from ...kernels.triton.numerics.dqme import accumulate

                offsets, sources, weights, rows = term.csr
                reduce = partial(
                    accumulate,
                    offsets=offsets,
                    sources=sources,
                    weights=weights,
                    rows=rows,
                )
            self.terms.append((term.odd, left, right, reduce))

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        return self.local_derivative(state)

    def local_derivative(
        self, owned: torch.Tensor, finish: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor:
        out = (owned * self.free).unsqueeze(1)
        full = owned if finish is None else torch.cat((owned, finish()))
        flipped = full.flip(1)
        for odd, left, right, reduce in self.terms:
            lhs = (flipped if odd else full) * left
            rhs = full * right
            out = reduce(out, lhs.unsqueeze(1), rhs.unsqueeze(1))
        return out.squeeze(1)
