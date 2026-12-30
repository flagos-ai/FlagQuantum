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
    from .generator import Domain, Operator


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

    csr: tuple[torch.Tensor, ...] | None = None

    projection: torch.Tensor | None = None
    odd: bool = False

    def fuse(self, blocks: int, initial: torch.Tensor) -> Transfer:
        """Group all incoming links by destination for FlagQuantum's CSR kernel."""
        order = self.target.argsort(stable=True)
        rows = self.target[order]
        offsets = torch.searchsorted(rows, torch.arange(blocks + 1, device=rows.device))
        weights = torch.stack((self.left.flatten(), self.right.flatten()), 1)[order]
        projection = None
        d = initial.size(-1)
        if d <= 4:
            basis = torch.eye(
                d * d, dtype=initial.dtype, device=initial.device
            ).reshape(-1, d, d)
            projection = torch.cat(
                (
                    (self.operator @ basis).flatten(1),
                    (basis @ self.operator).flatten(1),
                ),
                1,
            )
        return Transfer(
            self.operator,
            self.target,
            self.source,
            self.left,
            self.right,
            (offsets, self.source[order], weights, rows),
            projection,
            self.odd,
        )

    def project(self, flat: torch.Tensor) -> torch.Tensor:
        """Apply the packed left and right coupling maps."""
        assert self.projection is not None
        if self.csr is None:
            return flat @ self.projection
        from ...kernels.triton.numerics.dqme import project

        return project(flat, self.projection)

    def add(
        self,
        out: torch.Tensor,
        flat: torch.Tensor,
        *,
        rows: int | None = None,
        interior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = (len(out) if rows is None else rows, *out.shape[1:])
        if self.projection is not None:
            products = self.project(flat.flatten(1))
            if interior is None:
                left, right = (x.reshape(shape) for x in products.chunk(2, dim=-1))
            else:
                # Join left and right separately. The two contiguous outputs
                # feed CSR directly without a second pair of layout copies.
                left, right = (
                    torch.cat((a, b)).reshape(shape)
                    for a, b in zip(
                        interior.chunk(2, dim=-1),
                        products.chunk(2, dim=-1),
                        strict=True,
                    )
                )
        else:
            left = (self.operator @ flat).reshape(shape)
            right = (flat @ self.operator).reshape(shape)
        return self.reduce(out, left, right)

    def reduce(
        self, out: torch.Tensor, left: torch.Tensor, right: torch.Tensor
    ) -> torch.Tensor:
        """Accumulate incoming links for full or parity-restricted products."""
        if self.csr is not None:
            from ...kernels.triton.numerics.dqme import accumulate

            return accumulate(out, left, right, *self.csr)
        update = self.left * left.index_select(
            0, self.source
        ) + self.right * right.index_select(0, self.source)
        return out.index_add(0, self.target, update)


def _dense_edges(
    counts: tuple[int, ...], statistics: tuple[bool, ...], tier: int
) -> tuple[int, list[torch.Tensor]]:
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
    return child + 1, [
        torch.tensor(links.get(key, []), dtype=torch.long, device="cpu").reshape(-1, 6)
        for key in dict.fromkeys(channels)
    ]


def transfers(
    couplings: tuple[Operator, ...],
    counts: tuple[int, ...],
    statistics: tuple[bool, ...],
    tier: int,
    eta: torch.Tensor,
    right: torch.Tensor,
    gamma: torch.Tensor,
    scale: torch.Tensor,
    domain: Domain | None = None,
) -> tuple[torch.Tensor, list[Transfer]]:
    """Lower a tier-ordered hierarchy or an owned prefix interval to identical transfers."""
    if domain is None:
        total, edges = _dense_edges(counts, statistics, tier)
        owned = total
    else:
        total, owned = domain.total, domain.owned
        edges = []
        offset = 0
        for links, n, odd in zip(domain.edges, counts, statistics, strict=True):
            if odd:
                plus_mask = links[:, 2] < offset + n // 2
                edges.extend((links[plus_mask], links[~plus_mask]))
            else:
                edges.append(links)
            offset += n
    decay = gamma.new_zeros(total)
    groups: dict[tuple[int, bool], list[Transfer]] = {}
    channels = [
        (owner, plus)
        for owner, odd in enumerate(statistics)
        for plus in ((True, False) if odd else (False,))
    ]
    for (owner, plus), links in zip(channels, edges, strict=True):
        # The partition puts remote children first and remote parents last.
        end = (
            len(links) - int((links[:, 0] >= owned).sum())
            if domain is not None
            else len(links)
        )
        start = int((links[:, 1] >= owned).sum()) if domain is not None else 0
        data = links.to(gamma.device)
        parent_index, child_index, indices, occupation, signs, parities = (
            data.T.contiguous().unbind()
        )
        decay = decay.index_add(
            0, child_index[start:], (gamma[indices] * occupation)[start:]
        )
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
        groups.setdefault((owner, statistics[owner] and not plus), []).append(
            Transfer(
                up_op,
                parent_index[:end],
                child_index[:end],
                up[:end, None, None],
                (-up * parities)[:end, None, None],
            )
        )
        groups.setdefault((owner, plus), []).append(
            Transfer(
                down_op,
                child_index[start:],
                parent_index[start:],
                (down * eta[indices])[start:, None, None],
                (-down * right[indices] * parities)[start:, None, None],
            )
        )
    # Particle and hole transfers can share each physical matrix product.
    return decay, [
        Transfer(
            items[0].operator,
            torch.cat([x.target for x in items]),
            torch.cat([x.source for x in items]),
            torch.cat([x.left for x in items]),
            torch.cat([x.right for x in items]),
            odd=statistics[owner],
        )
        for (owner, _), items in groups.items()
    ]
