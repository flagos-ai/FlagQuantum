"""Matrix-free action of the total-tier projected bosonic DQME-SQ generator."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import TypeAlias

import torch

from flagquantum.simulation.numerics.matrix_free.hamiltonian import PauliSum

Operator: TypeAlias = torch.Tensor | PauliSum


@dataclass(frozen=True)
class Edges:
    """Adjacent-tier links driven by a single system operator."""

    operator: Operator
    parent: torch.Tensor
    child: torch.Tensor
    up: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor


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
        couplings: tuple[Operator, ...],
        mode_counts: tuple[int, ...],
        coefficients: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        max_tier: int,
        collapse: tuple[torch.Tensor, ...] = (),
    ) -> None:
        self.h = h
        self.liouvillian = None
        if collapse:
            from ..lindblad.generator import Liouvillian

            self.liouvillian = Liouvillian(
                h, collapse, hilbert_dimension=collapse[0].size(-1)
            )
        eta, right, gamma = coefficients
        indices: dict[tuple[int, ...], int] = {}
        owners = [i for i, n in enumerate(mode_counts) for _ in range(n)]
        edges: list[list[tuple[int, int, int, int]]] = [[] for _ in couplings]
        for tier in range(max_tier + 1):
            for node in combinations_with_replacement(range(len(gamma)), tier):
                child = len(indices)
                indices[node] = child
                for mode, count in Counter(node).items():
                    i = node.index(mode)
                    parent = indices[node[:i] + node[i + 1 :]]
                    edges[owners[mode]].append((parent, child, mode, count))

        magnitude = (eta.abs() + right.abs()) / 2
        scale = torch.where(magnitude > 0, magnitude, torch.ones_like(magnitude)).sqrt()
        self.decay = gamma.new_zeros(len(indices))
        self.groups: list[Edges] = []
        for operator, group in zip(couplings, edges, strict=True):
            links = torch.tensor(group, device=gamma.device, dtype=torch.long)
            parent, child, mode, count = links.unbind(1)
            self.decay = self.decay.index_add(0, child, gamma[mode] * count)
            root = count.to(gamma.real.dtype).sqrt()
            self.groups.append(
                Edges(
                    operator,
                    parent.contiguous(),
                    child.contiguous(),
                    (-1j * root * scale[mode])[:, None, None],
                    (-1j * root * (eta[mode] / scale[mode]))[:, None, None],
                    (1j * root * (right[mode] / scale[mode]))[:, None, None],
                )
            )

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        """Fold physical batches into PauliSum's single leading axis."""
        d = state.size(-1)
        flat = state.reshape(-1, d, d)
        if self.liouvillian is not None:
            free = self.liouvillian.derivative(flat)
        else:
            free = -1j * (
                self.h.commutator(flat)
                if isinstance(self.h, PauliSum)
                else self.h @ flat - flat @ self.h
            )
        blocks = state.reshape(len(self.decay), -1, d * d)
        out = free.reshape_as(blocks) - self.decay[:, None, None] * blocks
        for group in self.groups:
            left = (group.operator @ flat).reshape_as(blocks)
            right = (flat @ group.operator).reshape_as(blocks)
            out = out.index_add(
                0, group.parent, group.up * (left - right).index_select(0, group.child)
            )
            source = group.left * left.index_select(
                0, group.parent
            ) + group.right * right.index_select(0, group.parent)
            out = out.index_add(0, group.child, source)
        return out.reshape_as(state)
