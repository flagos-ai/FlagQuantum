"""Matrix-free action of the total-tier projected bosonic DQME-SQ generator."""

from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement
from typing import TypeAlias

import torch

from flagquantum.simulation.numerics.matrix_free.hamiltonian import PauliSum

Operator: TypeAlias = torch.Tensor | PauliSum


class Generator:
    """Store only edges between adjacent tiers. Node zero is the vacuum.

    Each node is a sorted tuple of occupied mode IDs with repetitions. In the
    factorial-normalized basis the two directions share a sqrt(n_k) factor.
    A diagonal rescaling replaces zeta by a positive scale s. Parent sources
    then use eta/s and eta_bar*/s, avoiding division by a vanishing zeta.
    """

    def __init__(
        self,
        h: Operator,
        q: Operator,
        coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        max_tier: int,
    ) -> None:
        self.h, self.q = h, q
        eta, right, gamma = coefficients
        indices: dict[tuple[int, ...], int] = {}
        edges: list[tuple[int, int, int, int]] = []
        for tier in range(max_tier + 1):
            for node in combinations_with_replacement(range(len(gamma)), tier):
                child = len(indices)
                indices[node] = child
                for mode, count in Counter(node).items():
                    i = node.index(mode)
                    parent = indices[node[:i] + node[i + 1 :]]
                    edges.append((parent, child, mode, count))

        links = torch.tensor(edges, device=gamma.device, dtype=torch.long)
        parent, child, mode, count = links.unbind(1)
        self.parent, self.child = parent.contiguous(), child.contiguous()
        self.decay = gamma.new_zeros(len(indices)).index_add(
            0, self.child, gamma[mode] * count
        )
        magnitude = (eta.abs() + right.abs()) / 2
        scale = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)).sqrt()
        root = count.to(gamma.real.dtype).sqrt()
        self.up = (-1j * root * scale[mode])[:, None, None]
        self.left = (-1j * root * (eta / scale)[mode])[:, None, None]
        self.right = (1j * root * (right / scale)[mode])[:, None, None]

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        """Fold physical batches into PauliSum's single leading axis."""
        d = state.size(-1)
        flat = state.reshape(-1, d, d)
        free = (
            self.h.commutator(flat)
            if isinstance(self.h, PauliSum)
            else self.h @ flat - flat @ self.h
        )
        blocks = state.reshape(len(self.decay), -1, d * d)
        left = (self.q @ flat).reshape_as(blocks)
        right = (flat @ self.q).reshape_as(blocks)
        out = -1j * free.reshape_as(blocks) - self.decay[:, None, None] * blocks
        out = out.index_add(
            0, self.parent, self.up * (left - right).index_select(0, self.child)
        )
        source = self.left * left.index_select(
            0, self.parent
        ) + self.right * right.index_select(0, self.parent)
        return out.index_add(0, self.child, source).reshape_as(state)
