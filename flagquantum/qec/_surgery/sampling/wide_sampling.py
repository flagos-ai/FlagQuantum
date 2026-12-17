"""Certified leading-order proposals for distance-nine and eleven lanes."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.certification.fourth_order import _elementary, _projection
from flagquantum.qec._surgery.sampling.paths import _END, _START, _distances

if TYPE_CHECKING:
    import stim

    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec.dem.graph import DecodingGraph

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]


def _certified_order(lane: _Row, maximum: int) -> int:
    """Extend a successful triple proof using its actual cuts and cost probes.

    For at most t projected edges, t * high < (t + 1) * low bounds
    the correction by t edges. Every component of the symmetric difference
    touching the commit then has at most 2t edges. Neither a different
    boundary label nor an unseen detector can be reached within that span.
    The same replacement argument as for triples applies after each cut.
    """
    for t in range(maximum, 3, -1):
        if any(
            c["boundary_distance"] is not None and c["boundary_distance"] <= 2 * t
            for c in lane["components"]
        ):
            continue
        if all(
            (w["gap"] is None or w["gap"] > 2 * t)
            and t * w["max_cost"] < (t + 1) * w["min_cost"] * (1 - 1e-12)
            for w in lane["windows"]
        ):
            return t
    return 3


class _WideLaw:
    """Partition t+1 faults into forced flips, residual and corrected sets.

    With fewer than t+1 distinct visible edges, at most t odd edges
    remain. A subset of a shortest (2t+1)-edge path has a t-edge
    complement with identical syndrome and opposite logical parity.
    Store reachability between vertices to count each selected subset
    once, regardless of the number of paths completing it.
    """

    def __init__(
        self,
        edges: list[tuple[int, int]],
        ids: _Ids,
        odds: _Weights,
        order: int,
        left: dict[int, int],
        right: dict[int, int],
    ):
        self.order = order
        self.ids = ids
        visible = ids >= 0
        self.indices = np.flatnonzero(visible)
        weights = odds[visible]
        self.prob = weights / weights.sum()
        mass = np.bincount(ids[visible], weights=weights, minlength=len(edges))
        length = 2 * order - 1
        # Index zero is a sentinel for edges outside the shortest-path DAG.
        vertices = (v for v in left if left[v] + right[v] == length)
        nodes = {v: i for i, v in enumerate(vertices, start=1)}
        size = len(nodes) + 1
        self.start = np.zeros(len(edges), dtype=np.int64)
        self.end = np.zeros_like(self.start)
        self.steps = np.full_like(self.start, length)
        outgoing: dict[int, list[int]] = defaultdict(list)
        for i, (u, v) in enumerate(edges):
            if u not in nodes or v not in nodes:
                continue
            if left[u] > left[v]:
                u, v = v, u
            if left[u] + 1 == left[v]:
                self.start[i], self.end[i] = nodes[u], nodes[v]
                self.steps[i] = left[u]
                outgoing[nodes[u]].append(nodes[v])
        self.reach = np.eye(size, dtype=bool)
        self.reach[0, 0] = False
        for u in sorted(nodes, key=left.__getitem__, reverse=True):
            for v in outgoing[nodes[u]]:
                self.reach[nodes[u]] |= self.reach[v]
        suffix = mass
        for _ in range(order - 1):
            starts = np.bincount(self.start, weights=suffix, minlength=size)
            suffix = mass * np.einsum("ij,j->i", self.reach, starts)[self.end]
        flip = float(suffix.sum())
        active = _elementary(mass, order)
        total = _elementary(odds, order)
        self.shares = np.array([flip, active - flip, total - active]) / total
        self.acceptance = (
            math.factorial(order) * (active - flip) / float(weights.sum()) ** order
        )

    def _chain(self, projected: _Ids) -> NDArray[np.bool_]:
        ordered = np.take_along_axis(
            projected, np.argsort(self.steps[projected], axis=1), axis=1
        )
        return self.reach[self.end[ordered[:, :-1]], self.start[ordered[:, 1:]]].all(
            axis=1
        )

    def other(self, n: int, rng: np.random.Generator) -> _Ids:
        # IID odds draws conditioned on distinct edges give each unordered
        # subset the same factorial multiplicity, even for parallel mechanisms.
        result = np.empty((n, self.order), dtype=np.int64)
        done = 0
        while done < n:
            size = max(32, min(65536, math.ceil((n - done) / self.acceptance)))
            candidates = rng.choice(self.indices, (size, self.order), p=self.prob)
            projected = self.ids[candidates]
            keep = (np.diff(np.sort(projected, axis=1), axis=1) > 0).all(axis=1)
            keep &= ~self._chain(projected)
            accepted = candidates[keep][: n - done]
            result[done : done + len(accepted)] = accepted
            done += len(accepted)
        return result


def _build_wide(
    graph: DecodingGraph, model: stim.DetectorErrorModel, p: _Weights, order: int
) -> _WideLaw | None:
    projection = _projection(graph, model)
    if projection is None:
        return None
    edges, ids = projection
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    left = _distances(adj, _START)
    if left.get(_END) != 2 * order - 1:
        return None
    right = _distances(adj, _END)
    # Bound the boolean reachability matrix to 16 MiB.
    if sum(left[v] + right[v] == left[_END] for v in left) >= 4096:
        return None
    rates = p[: len(ids)]
    odds = rates / (1 - rates)
    law = _WideLaw(edges, ids, odds / odds.sum(), order, left, right)
    if not np.all(law.shares > 0) or not law.acceptance > 0.01:
        return None
    return law
