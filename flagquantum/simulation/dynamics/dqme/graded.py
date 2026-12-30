"""Binary and unrestricted occupations for fermionic and mixed DQME-SQ.

Use the occupation form of Li et al., arXiv:2401.17255, Eq. (20).
A positive diagonal rescaling of each auxiliary mode avoids division by
zero when a particle or hole residue vanishes.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .generator import Operator


def block_count(bosons: int, fermions: int, tier: int) -> int:
    """Choose the occupied binary modes, then fill any remaining capacity."""
    return sum(
        math.comb(fermions, k) * math.comb(bosons + tier - k, bosons)
        for k in range(min(fermions, tier) + 1)
    )


def edge_count(bosons: int, fermions: int, tier: int) -> int:
    """For a binary link its parent must have the selected mode vacant."""
    return bosons * block_count(bosons, fermions, tier - 1) + fermions * block_count(
        bosons, fermions - 1, tier - 1
    )


@dataclass(frozen=True)
class Transfer:
    operator: Operator
    target: torch.Tensor
    source: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor

    def add(self, out: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
        left = (self.operator @ flat).reshape_as(out)
        right = (flat @ self.operator).reshape_as(out)
        update = self.left * left.index_select(
            0, self.source
        ) + self.right * right.index_select(0, self.source)
        return out.index_add(0, self.target, update)


def transfers(
    couplings: tuple[Operator, ...],
    counts: tuple[int, ...],
    statistics: tuple[bool, ...],
    tier: int,
    eta: torch.Tensor,
    right: torch.Tensor,
    gamma: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[torch.Tensor, list[Transfer]]:
    """Emit paired transfers in a single global ordering of fermionic modes."""
    bosons: list[int] = []
    fermions: list[int] = []
    channels: list[tuple[int, bool]] = []
    for owner, (n, odd) in enumerate(zip(counts, statistics, strict=True)):
        for j in range(n):
            (fermions if odd else bosons).append(len(channels))
            channels.append((owner, odd and j < n // 2))
    # A node consists of a sorted multiset of bosons followed by a sorted
    # subset of fermions. Only the latter contribute exchange signs.
    links: dict[tuple[int, bool], list[tuple[int, int, int, int, int, int]]] = {}
    previous: dict[tuple[int, ...], int] = {(): 0}
    child = 0
    limit = tier if bosons else min(tier, len(fermions))
    for depth in range(1, limit + 1):
        current = {}
        for k in range(min(depth, len(fermions)) + 1):
            if not bosons and k != depth:
                continue
            for occupied in combinations(fermions, k):
                for even in combinations_with_replacement(bosons, depth - k):
                    node = even + occupied
                    child += 1
                    if depth < tier:
                        current[node] = child
                    for mode, count in Counter(node).items():
                        pos = node.index(mode)
                        parent = previous[node[:pos] + node[pos + 1 :]]
                        odd = pos >= len(even)
                        sign = -1 if odd and (depth - pos - 1) % 2 else 1
                        parity = -1 if odd and (k - 1) % 2 else 1
                        links.setdefault(channels[mode], []).append(
                            (parent, child, mode, count, sign, parity)
                        )
        previous = current
    decay = gamma.new_zeros(child + 1)
    groups = []
    for (owner, plus), edges in links.items():
        data = torch.tensor(edges, dtype=torch.long, device=gamma.device)
        parent_index, child_index, indices, occupation, signs, parities = (
            data.T.contiguous().unbind()
        )
        decay = decay.index_add(0, child_index, gamma[indices] * occupation)
        op = couplings[owner]
        up_op = down_op = op
        if statistics[owner]:
            assert isinstance(op, torch.Tensor)
            if plus:
                down_op = op.mH
            else:
                up_op = op.mH
        factor = -1j * occupation.to(gamma.real.dtype).sqrt() * signs
        up = factor * scale[indices]
        down = factor / scale[indices]
        groups.append(
            Transfer(
                up_op,
                parent_index,
                child_index,
                up[:, None, None],
                (-up * parities)[:, None, None],
            )
        )
        groups.append(
            Transfer(
                down_op,
                child_index,
                parent_index,
                (down * eta[indices])[:, None, None],
                (-down * right[indices] * parities)[:, None, None],
            )
        )
    return decay, groups
