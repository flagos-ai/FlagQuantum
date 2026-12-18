"""Conditional draws of four independent mechanisms for one checked Z bit."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.cache.eight_cache import _proofs
from flagquantum.qec._surgery.certification.eight_edge import _Eight, _transitions
from flagquantum.qec._surgery.certification.four_anchor import _Anchor
from flagquantum.qec._surgery.certification.four_bound import _cost_bound, _Support
from flagquantum.qec._surgery.sampling.paths import _END, _START, _distances

if TYPE_CHECKING:
    import stim

    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec.dem.graph import DecodingGraph

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]


def _elementary(weights: _Weights, order: int = 4) -> float:
    """Sum products over subsets of the specified size."""
    sums = np.ones(len(weights) + 1)
    for _ in range(order):
        sums = np.r_[0.0, np.cumsum(weights * sums[:-1])]
    return float(sums[-1])


def _projection(
    graph: DecodingGraph, model: stim.DetectorErrorModel
) -> tuple[list[tuple[int, int]], _Ids] | None:
    """After certification, retain the sole component carrying observable 1."""
    n = graph.num_detectors
    internal: dict[int, dict[int, int]] = defaultdict(dict)
    boundary = {}
    sources = set()
    for edge in graph.edges:
        u, v = edge.detectors
        bit = int(1 in edge.observables)
        if bit:
            sources.add(u)
        if v == n:
            boundary[u] = bit
        else:
            internal[u][v] = internal[v][u] = bit
    if not sources:
        return None
    root = min(sources)
    parity = {root: 0}
    stack = [root]
    while stack:
        u = stack.pop()
        for v, bit in internal[u].items():
            if v not in parity:
                parity[v] = parity[u] ^ bit
                stack.append(v)
    if not sources.issubset(parity):
        return None
    edges: dict[tuple[int, int], int] = {}
    ids = []
    for op in model:
        if op.type != "error":
            continue
        nodes = sorted(
            t.val
            for t in op.targets_copy()
            if t.is_relative_detector_id() and t.val in parity
        )
        if not nodes or not op.args_copy()[0]:
            ids.append(-1)
            continue
        u = nodes[0]
        v = (
            nodes[1]
            if len(nodes) == 2
            else (_START if boundary[u] ^ parity[u] else _END)
        )
        ids.append(edges.setdefault((u, v), len(edges)))
    return list(edges), np.asarray(ids, dtype=np.int64)


def _successors(edges: list[tuple[int, int]]) -> tuple[_Ids, NDArray[np.bool_]] | None:
    """Strict order on edges that can occur together on a shortest path."""
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    left = _distances(adj, _START)
    if left.get(_END) != 7:
        return None
    right = _distances(adj, _END)
    steps = np.full(len(edges), 7, dtype=np.int64)
    outgoing: dict[int, list[int]] = defaultdict(list)
    destinations = {}
    for i, (u, v) in enumerate(edges):
        if left.get(u, 8) > left.get(v, 8):
            u, v = v, u
        if left.get(u, 8) + 1 + right.get(v, 8) == 7:
            steps[i] = left[u]
            outgoing[u].append(i)
            destinations[i] = v
    after = np.zeros((len(edges), len(edges)), dtype=bool)
    for i in sorted(destinations, key=lambda i: -steps[i]):
        for j in outgoing[destinations[i]]:
            after[i, j] = True
            after[i] |= after[j]
    return steps, after


class _Four:
    """Partition the fourth order after a successful triple certificate.

    Ignore projections with fewer than four odd edges. If an edge is
    still wholly unseen when the earliest one is committed, at most three
    are visible. The certificate applies up to the first commit touching
    an error or correction. That commit removes at least one edge without
    increasing the count, so the remaining trajectory is also certified.

    On a seven-edge shortest path the detector vertices are at most five
    hops apart. The certified gap exceeds six, so any four selected path
    edges lie in the same visible block at their first commit. Their
    three-edge complement has identical syndrome and opposite logical
    parity. The triple proof therefore forces a flip on this entire class.
    """

    def __init__(
        self,
        edges: list[tuple[int, int]],
        ids: _Ids,
        odds: _Weights,
        windows: list[_Row],
        order: tuple[_Ids, NDArray[np.bool_]],
        split_eight: bool = False,
    ):
        self.edges = edges
        self.steps, self.after = order
        self.ids = ids
        valid = ids >= 0
        edge_weight = np.bincount(ids[valid], weights=odds[valid], minlength=len(edges))
        # Count ordered chains of selected edges, never the number of ways
        # to fill their missing steps. Each eligible subset occurs once.
        suffix = edge_weight
        for _ in range(3):
            suffix = edge_weight * np.einsum("ij,j->i", self.after, suffix)
        chain = float(suffix.sum())
        self.first = np.array([u for u, _ in edges])
        self.blocks = []
        active = proposal = 0.0
        for w in windows:
            left, stop, right = w["left"], w["stop"], w["right"]
            visible = (self.first >= left) & (self.first < right)
            later = visible & (self.first >= stop)
            # The first commit containing a selected endpoint owns this set.
            active += _elementary(edge_weight[visible]) - _elementary(
                edge_weight[later]
            )
            indices = np.flatnonzero(valid & visible[ids])
            weights = odds[indices]
            if len(indices):
                block = float(weights.sum()) ** 4
                self.blocks.append((indices, weights / weights.sum(), stop, block))
                proposal += block
        total = _elementary(odds)
        self.shares = np.array([chain, active - chain, total - active]) / total
        self.acceptance = 24 * (active - chain) / proposal if proposal else 0.0

        self.support: _Support | _Anchor | None = None
        self.margins: list[float] = []
        self.eight: _Eight | None = None
        if split_eight and len(edges) <= 2048:
            transitions = _transitions(edges)
            if transitions is not None:
                eight = _Eight(transitions, ids, odds)
                residual = active - chain - eight.weight
                if eight.weight > 0 and 24 * residual > 0.01 * proposal:
                    self.eight = eight
                    self.shares = (
                        np.array([chain, residual, total - active, eight.weight])
                        / total
                    )
                    self.acceptance = 24 * residual / proposal

    def with_eight_proof(self, graph: DecodingGraph, windows: list[_Row]) -> _Four:
        """Bind a certificate without changing the cached base distribution."""
        if self.support is None or self.eight is None:
            return self
        eight = copy(self.eight)
        fraction = _proofs.apply(graph, self.edges, windows, eight)
        if eight.residual is None:
            return self
        law = copy(self)
        law.eight = eight
        law.shares = self.shares.copy()
        law.shares[2] += law.shares[3] * (1 - fraction)
        law.shares[3] *= fraction
        return law

    def restrict(
        self,
        graph: DecodingGraph,
        edges: list[tuple[int, int]],
        windows: list[_Row],
        total: float,
        refine: bool | Literal["pair", "direct"] = False,
    ) -> None:
        if self.eight is None:
            return
        margins = _cost_bound(graph, edges, windows)
        if margins is None:
            return
        support: _Support | _Anchor = _Support(edges, windows, self.eight)
        remaining = support.weight / total - self.shares[0] - self.shares[3]
        acceptance = self.acceptance * remaining / self.shares[1]
        if not (0 < remaining < self.shares[1] and acceptance > 0.01):
            return
        if refine:
            for paired in (False, True) if refine in ("pair", "direct") else (False,):
                candidate = _Anchor(
                    edges, windows, self.eight, paired=paired, direct=refine == "direct"
                )
                residual = candidate.weight / total - self.shares[0] - self.shares[3]
                rate = residual * total / candidate.proposal[-1]
                if not (0 < residual < remaining and rate > 0.01):
                    break
                support = candidate
                remaining, acceptance = residual, rate
                if candidate.direct is not None:
                    acceptance = residual * total / candidate.weight
                # A later edge must see at least the owner's right cut.
                if np.any(np.diff(candidate.end) < 0):
                    break
        self.support = support
        self.margins = margins
        self.acceptance = float(acceptance)
        self.shares[2] += self.shares[1] - remaining
        self.shares[1] = remaining

    def other(self, n: int, rng: np.random.Generator) -> _Ids:
        # Drawing four IID odds-weighted mechanisms in a window gives
        # 4! identical permutations for each accepted unordered set.
        block_weights = np.array([block[3] for block in self.blocks])
        result = np.empty((n, 4), dtype=np.int64)
        done = 0
        while done < n:
            size = min(4 * n, max(16, int((n - done) * 1.1 / self.acceptance)))
            if isinstance(self.support, _Anchor):
                candidates = self.support.propose(size, rng)
                projected = self.ids[candidates]
                keep = np.ones(len(projected), dtype=bool)
            else:
                block = rng.choice(
                    len(self.blocks), size, p=block_weights / block_weights.sum()
                )
                candidates = np.empty((size, 4), dtype=np.int64)
                for i, (indices, weights, _, _) in enumerate(self.blocks):
                    rows = np.flatnonzero(block == i)
                    if len(rows):
                        candidates[rows] = rng.choice(
                            indices, (len(rows), 4), p=weights
                        )
                projected = self.ids[candidates]
                stops = np.array([b[2] for b in self.blocks])
                keep = self.first[projected].min(axis=1) < stops[block]
                keep &= (np.diff(np.sort(projected, axis=1), axis=1) > 0).all(axis=1)
                if self.support is not None:
                    keep &= self.support.contains(projected)
                    candidates = candidates[keep]
                    projected = projected[keep]
                    keep = np.ones(len(projected), dtype=bool)
            ordered = np.take_along_axis(
                projected, np.argsort(self.steps[projected], axis=1), axis=1
            )
            keep &= ~self.after[ordered[:, :-1], ordered[:, 1:]].all(axis=1)
            if self.eight is not None:
                keep &= ~self.eight.contains(projected)
            accepted = candidates[keep][: n - done]
            result[done : done + len(accepted)] = accepted
            done += len(accepted)
        return result


def _build_four(
    graph: DecodingGraph,
    model: stim.DetectorErrorModel,
    p: _Weights,
    windows: list[_Row],
    split_eight: bool = False,
    bound_four: bool = False,
    refine_four: bool | Literal["pair", "direct"] = False,
    bound_eight: bool = False,
) -> _Four | None:
    projection = _projection(graph, model)
    if projection is None:
        return None
    edges, ids = projection
    # Bound the quadratic reachability table. Larger cases use ordinary draws.
    if len(edges) > 4096:
        return None
    order = _successors(edges)
    if order is None:
        return None
    rates = p[: len(ids)]
    odds = rates / (1 - rates)
    law = _Four(edges, ids, odds / odds.sum(), windows, order, split_eight)
    if not np.all(law.shares > 0) or not law.acceptance > 0.01:
        return None
    if bound_four:
        law.restrict(graph, edges, windows, _elementary(odds / odds.sum()), refine_four)
    return law.with_eight_proof(graph, windows) if bound_eight else law
