"""Distributed residual norm, with one QR per output charge."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import torch

from .u1_mpo import _FLOW, Bit, Channel, Edge, Environment
from .u1_routes import Shape, balance, route
from .u1_storage import SweepStorage


@dataclass
class _Group:
    rows: dict[int, int] = field(default_factory=dict)
    cols: dict[Channel, int] = field(default_factory=dict)
    terms: list[tuple[Channel, Bit, int, Channel, complex]] = field(
        default_factory=list
    )

    @property
    def shape(self) -> Shape:
        return sum(self.rows.values()), sum(self.cols.values())

    def compress(
        self, previous: Environment, site: dict[Bit, torch.Tensor], reverse: bool
    ) -> Environment:
        """Accumulate directly into the QR input to avoid a second block copy."""
        matrix = next(iter(previous.values())).new_zeros(self.shape)
        views = {}
        for p, row in zip(
            self.rows, torch.split(matrix, list(self.rows.values())), strict=True
        ):
            for key, block in zip(
                self.cols,
                torch.split(row, list(self.cols.values()), dim=1),
                strict=True,
            ):
                views[p, key] = block
        for src, bit, p, dst, weight in self.terms:
            ket = site[bit]
            views[p, dst].addmm_(previous[src], ket.T if reverse else ket, alpha=weight)
        upper = (
            matrix
            if matrix.shape[0] <= matrix.shape[1]
            else torch.linalg.qr(matrix, mode="r").R
        )
        return dict(
            zip(
                self.cols,
                torch.split(upper, list(self.cols.values()), dim=1),
                strict=True,
            )
        )


def _half(
    storage: SweepStorage, energy: float, indices: range, reverse: bool
) -> Environment:
    """Fold a half chain into orthonormal physical rows and channel columns."""
    mesh = storage.mesh
    first = ("done", storage.state.n_particles) if reverse else ("start", 0)
    layout: dict[Channel, Shape] = {first: (1, 1)}
    owners = {first: 0}
    carry: Environment = {first: mesh.like.new_ones(1, 1)} if mesh.rank == 0 else {}
    for i in indices:
        core = storage.cores[i]
        if i == 0:
            core = core + tuple(Edge("start", "done", p, p, -energy) for p in (0, 1))
        groups: dict[int, _Group] = defaultdict(_Group)
        for (q, p), shape in storage.sites[i].items():
            width = shape[0 if reverse else 1]
            for edge in core:
                left, right = (edge.left, q), (edge.right, q + p)
                src, dst = (right, left) if reverse else (left, right)
                if edge.ket != p or src not in layout:
                    continue
                group = groups[dst[1] + _FLOW[dst[0]]]
                group.rows[edge.bra] = layout[src][0]
                group.cols[dst] = width
                group.terms.append((src, (q, p), edge.bra, dst, edge.weight))
        # Match the two halves by output charge at the cut even when
        # their row counts and reachable channel sets differ.
        assigned = (
            {m: m % mesh.size for m in groups}
            if i == indices[-1]
            else balance({m: g.shape for m, g in groups.items()}, mesh.size)
        )
        channels: dict[Channel, set[int]] = defaultdict(set)
        bits: dict[Bit, set[int]] = defaultdict(set)
        for m, g in groups.items():
            for source, bit, _, _, _ in g.terms:
                channels[source].add(assigned[m])
                bits[bit].add(assigned[m])
        previous = route(mesh, carry, layout, owners, channels, "residual")
        carry = {}
        site = route(
            mesh,
            storage.state.blocks[i],
            storage.sites[i],
            storage.owners[i],
            bits,
            "residual",
        )
        layout = {}
        owners = {}
        for m, g in groups.items():
            if assigned[m] == mesh.rank:
                carry.update(g.compress(previous, site, reverse))
            for key, w in g.cols.items():
                layout[key] = (min(g.shape), w)
                owners[key] = assigned[m]
        del previous, site
    return carry


def residual_norm_squared(storage: SweepStorage, energy: float) -> float:
    """Measure the residual directly in left and right orthonormal bases."""
    n = storage.state.n_qubits
    cut = n // 2
    left = _half(storage, energy, range(cut), False)
    right = _half(storage, energy, range(n - 1, cut - 1, -1), True)
    common: dict[int, list[Channel]] = defaultdict(list)
    for key in left:
        if key in right:
            common[key[1] + _FLOW[key[0]]].append(key)
    squared = storage.mesh.like.real.new_zeros(())
    for keys in common.values():
        # Sum channels before squaring. The ket networks meet by transpose,
        # without conjugation. Bound the temporary product to 1024 rows.
        height = left[keys[0]].size(0)
        for start in range(0, height, 1024):
            block = storage.mesh.like.new_zeros(
                min(1024, height - start), right[keys[0]].size(0)
            )
            for key in keys:
                block.addmm_(left[key][start : start + 1024], right[key].T)
            squared.add_(block.norm().square())
    return float(storage.mesh.sum(squared))
