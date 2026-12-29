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
        self, previous: Environment, site: dict[Bit, torch.Tensor]
    ) -> Environment:
        """Accumulate directly into the QR input to avoid a second block copy."""
        matrix = next(iter(previous.values())).new_zeros(self.shape)
        views = {}
        for p, row in zip(
            self.rows, matrix.split(list(self.rows.values())), strict=True
        ):
            for key, block in zip(
                self.cols, row.split(list(self.cols.values()), dim=1), strict=True
            ):
                views[p, key] = block
        for src, bit, p, dst, weight in self.terms:
            views[p, dst].addmm_(previous[src], site[bit], alpha=weight)
        upper = (
            matrix
            if matrix.shape[0] <= matrix.shape[1]
            else torch.linalg.qr(matrix, mode="r").R
        )
        return dict(
            zip(self.cols, upper.split(list(self.cols.values()), dim=1), strict=True)
        )


def residual_norm_squared(storage: SweepStorage, energy: float) -> float:
    """Propagate (H-E) through the sharded state before restoring its sites."""
    mesh = storage.mesh
    first = ("start", 0)
    layout: dict[Channel, Shape] = {first: (1, 1)}
    owners = {first: 0}
    carry: Environment = {first: mesh.like.new_ones(1, 1)} if mesh.rank == 0 else {}
    for i, core in enumerate(storage.cores):
        if i == 0:
            core = core + tuple(Edge("start", "done", p, p, -energy) for p in (0, 1))
        groups: dict[int, _Group] = defaultdict(_Group)
        for (q, p), (_, width) in storage.sites[i].items():
            for edge in core:
                src = (edge.left, q)
                if edge.ket != p or src not in layout:
                    continue
                if i + 1 == len(storage.cores) and edge.right != "done":
                    continue
                dst = (edge.right, q + p)
                group = groups[q + p + _FLOW[edge.right]]
                group.rows[edge.bra] = layout[src][0]
                group.cols[dst] = width
                group.terms.append((src, (q, p), edge.bra, dst, edge.weight))
        assigned = balance({m: g.shape for m, g in groups.items()}, mesh.size)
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
                carry.update(g.compress(previous, site))
            for key, w in g.cols.items():
                layout[key] = (min(g.shape), w)
                owners[key] = assigned[m]
        del previous, site
    result = carry.get(("done", storage.state.n_particles))
    squared = (
        mesh.like.real.new_zeros(()) if result is None else result.abs().square().sum()
    )
    return float(mesh.sum(squared))
