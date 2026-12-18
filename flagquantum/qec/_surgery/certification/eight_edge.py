"""Unique four-edge subsets on length-eight paths, excluding shortest subsets."""

from __future__ import annotations

from collections import defaultdict
from typing import cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.sampling.paths import _END, _START, _distances

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]


def _transitions(edges: list[tuple[int, int]]) -> tuple[_Ids, _Ids, int] | None:
    """Return a deterministic transition per selected edge and prefix state.

    Require every vertex to lie on a shortest path. An eight-step walk then
    advances seven layers and takes one sideways step. Keep the cheapest
    connector between selections. After selecting a sideways edge retain
    both possible destinations when either orientation works.
    """
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    left = _distances(adj, _START)
    right = _distances(adj, _END)
    if any(left.get(u, 9) + right.get(u, 9) != 7 for u in adj):
        return None
    vertices = sorted(adj, key=left.__getitem__)
    n = len(vertices)
    index = {v: i for i, v in enumerate(vertices)}
    a, b = np.array([(index[u], index[v]) for u, v in edges]).T
    u, v = np.minimum(a, b), np.maximum(a, b)
    level = np.array([left[x] for x in vertices])
    flat = level[u] == level[v]
    if not flat.any():
        return None
    rank = 2 * level[u] + (~flat)
    # Reachability with zero or at most one sideways step.
    forward = np.eye(n, dtype=bool)
    for i in reversed(range(n)):
        for x in adj[vertices[i]]:
            if level[index[x]] > level[i]:
                forward[i] |= forward[index[x]]
    extra = forward.copy()
    for i in reversed(range(n)):
        for x in adj[vertices[i]]:
            j = index[x]
            if level[j] > level[i]:
                extra[i] |= extra[j]
            elif level[j] == level[i]:
                extra[i] |= forward[j]

    # States [0,n) can still use a sideways step. States [n,2n)
    # have used it. Each remaining state represents one ambiguous edge.
    # The final row is the absorbing invalid state (indexed by -1).
    table = np.full((2 * n + int(flat.sum()) + 1, len(edges)), -1, dtype=np.int64)
    for k in np.flatnonzero(~flat):
        src, dst = u[k], v[k]
        table[:n, k] = np.where(
            forward[:, src], dst, np.where(extra[:, src], n + dst, -1)
        )
        table[n : 2 * n, k] = np.where(forward[:, src], n + dst, -1)
    for state, k in enumerate(np.flatnonzero(flat), 2 * n):
        x, y = u[k], v[k]
        table[:n, k] = np.where(
            forward[:, x],
            np.where(forward[:, y], state, n + y),
            np.where(forward[:, y], n + x, -1),
        )
        table[state] = np.maximum(table[n + x], table[n + y])
    return table, rank, n


class _Eight:
    """Sum and sample products of odds over accepted four-edge words."""

    def __init__(self, transitions: tuple[_Ids, _Ids, int], ids: _Ids, odds: _Weights):
        self.table, self.rank, self.n = transitions
        self.valid = np.flatnonzero(ids >= 0)
        self.valid = self.valid[np.argsort(ids[self.valid])]
        weights = odds[self.valid]
        grouped = ids[self.valid]
        totals = np.bincount(grouped, weights=weights, minlength=len(self.rank))
        self.offsets = np.r_[0, np.bincount(grouped, minlength=len(totals)).cumsum()]
        self.mechanism_cdf = np.empty_like(weights)
        for i, total in enumerate(totals):
            if total:
                sl = slice(self.offsets[i], self.offsets[i + 1])
                self.mechanism_cdf[sl] = np.cumsum(weights[sl]) / total
                self.mechanism_cdf[self.offsets[i + 1] - 1] = 1
        # Terminal states must have spent the extra step. A cheaper
        # completion would already belong to the seven-edge class.
        suffix = (np.arange(len(self.table)) >= self.n).astype(float)
        suffix[-1] = 0
        self.suffixes = []
        for _ in range(4):
            self.suffixes.append(suffix)
            suffix = suffix[self.table] @ totals
        self.weight = float(suffix[0])
        self.totals = totals
        self.proof_token: object | None = None
        self.residual: NDArray[np.uint16] | None = None
        self.cdf: _Weights | None = None

    def terminal(self, projected: _Ids) -> _Ids:
        """Return the cheapest completion state, or -1 if over eight steps."""
        ordered = np.take_along_axis(
            projected, np.argsort(self.rank[projected], axis=1), axis=1
        )
        state = np.zeros(len(ordered), dtype=np.int64)
        for k in ordered.T:
            state = self.table[state, k]
        return state

    def contains(self, projected: _Ids) -> NDArray[np.bool_]:
        return self.terminal(projected) >= self.n

    def draw(self, n: int, rng: np.random.Generator) -> _Ids:
        if self.residual is not None and self.cdf is not None:
            total = self.cdf[-1]
            targets = np.minimum(rng.random(n) * total, np.nextafter(total, 0.0))
            rows = np.searchsorted(self.cdf, targets, side="right")
            return self.resolve(self.residual[rows].astype(np.int64), rng)
        state = np.zeros(n, dtype=np.int64)
        result = np.empty((n, 4), dtype=np.int64)
        for col, suffix in enumerate(reversed(self.suffixes)):
            # Each row samples the next edge by its odds times the mass
            # of all allowed suffixes, then resolves parallel mechanisms.
            for s in np.unique(state):
                rows = np.flatnonzero(state == s)
                cdf = np.cumsum(self.totals * suffix[self.table[s]])
                cdf /= cdf[-1]
                edge = np.searchsorted(cdf, rng.random(len(rows)), side="right")
                result[rows, col] = edge
            state = self.table[state, result[:, col]]
        return self.resolve(result, rng)

    def resolve(self, result: _Ids, rng: np.random.Generator) -> _Ids:
        """Draw parallel mechanisms conditional on the projected edges."""
        low = self.offsets[result]
        high = self.offsets[result + 1] - 1
        uniforms = rng.random(result.shape)
        while np.any(low < high):
            mid = (low + high) // 2
            advance = self.mechanism_cdf[mid] <= uniforms
            low = np.where(advance, mid + 1, low)
            high = np.where(advance, high, mid)
        return cast(_Ids, self.valid[low])
