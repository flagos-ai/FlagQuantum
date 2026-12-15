"""Prove correction of four selected edges on eight-edge logical paths."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.four_bound import _pairs
from flagquantum.qec._surgery.paths import _END, _START, _distances
from flagquantum.qec._surgery.triples import _CostCache

if TYPE_CHECKING:
    from collections.abc import Iterator

    from flagquantum.qec._surgery.eight import _Eight
    from flagquantum.qec._surgery.vm import _Row
    from flagquantum.qec.dem.graph import DecodingGraph

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]
_Edges = list[tuple[int, int]]
_LIMIT = 16_000_000


def _words(eight: _Eight) -> Iterator[_Ids]:
    """Expand only prefixes that can still finish outside the shortest class."""
    table = eight.table
    suffix = (np.arange(len(table)) >= eight.n).astype(float)
    suffix[-1] = 0
    choices = []
    for _ in range(4):
        mask = suffix[table] > 0
        states, ids = np.nonzero(mask)
        offsets = np.r_[0, np.bincount(states, minlength=len(table)).cumsum()]
        choices.append((offsets, ids))
        suffix = suffix[table].sum(axis=1)
    if suffix[0] > _LIMIT:
        return

    def expand(prefix: _Ids, state: _Ids) -> Iterator[_Ids]:
        depth = prefix.shape[1]
        if depth == 4:
            yield prefix
            return
        offsets, ids = choices[3 - depth]
        start = offsets[state]
        counts = offsets[state + 1] - start
        ends = counts.cumsum()
        width = int(ends[-1])
        for base in range(0, width, 65536):
            pos = np.arange(base, min(base + 65536, width))
            parent = np.searchsorted(ends, pos, side="right")
            edge = ids[start[parent] + pos - ends[parent] + counts[parent]]
            yield from expand(
                np.column_stack((prefix[parent], edge)), table[state[parent], edge]
            )

    yield from expand(np.empty((1, 0), dtype=np.int64), np.zeros(1, dtype=np.int64))


def _costs(
    graph: DecodingGraph, edges: _Edges, windows: list[_Row]
) -> tuple[_Weights, _Weights]:
    """Bracket every edge by its probed single-syndrome costs across windows."""
    cache = _CostCache(graph, bool(windows and windows[0].get("backend") == "native"))
    first, second = np.asarray(edges).T
    low = np.full(len(edges), np.inf)
    high = np.zeros(len(edges))
    for w in windows:
        left, right = w["left"], w["right"]
        compiled = cache.get(left, w["stop"], right)
        visible = np.flatnonzero((left <= first) & (first < right))
        for start in range(0, len(visible), 256):
            ids = visible[start : start + 256]
            bits = np.zeros((len(ids), compiled.detectors), dtype=np.uint8)
            bits[np.arange(len(ids)), first[ids] - left] = 1
            internal = (second[ids] >= left) & (second[ids] < right)
            bits[np.flatnonzero(internal), second[ids[internal]] - left] = 1
            _, cost = compiled.decode(bits, return_weights=True)
            low[ids] = np.minimum(low[ids], cost)
            high[ids] = np.maximum(high[ids], cost)
    return low, high


class _Proof:
    """A strict cost separation rules out a logical correction at first commit."""

    def __init__(
        self, edges: _Edges, low: _Weights, high: _Weights, escape: NDArray[np.bool_]
    ):
        from scipy.sparse.csgraph import shortest_path

        adj: dict[int, set[int]] = {}
        for x, y in edges:
            adj.setdefault(x, set()).add(y)
            adj.setdefault(y, set()).add(x)
        level = _distances(adj, _START)
        index = {u: i for i, u in enumerate(adj)}
        self.start, self.end = index[_START], index[_END]
        self.first = np.array([x for x, _ in edges])
        x, y = np.array(
            [
                (index[a], index[b]) if level[a] <= level[b] else (index[b], index[a])
                for a, b in edges
            ]
        ).T
        flat = np.array([level[a] == level[b] for a, b in edges])
        self.orientations = ((x, y), (np.where(flat, y, x), np.where(flat, x, y)))
        costs = np.zeros((len(adj), len(adj)))
        costs[x, y] = costs[y, x] = low
        self.adj = costs > 0
        self.distance = shortest_path(costs, directed=False)
        self.high = high
        self.escape = escape

    def corrected(self, words: _Ids) -> NDArray[np.bool_]:
        # All advancing edges have fixed orientation. The unique possible
        # sideways edge must be tested in both directions. Distances may
        # use arbitrary shortcuts, so they underestimate any completion.
        first = self.first[words]
        unique = (first == first.min(axis=1)[:, None]).sum(axis=1) == 1
        temporal = self.escape[words[:, 0, None], words[:, 1:]].all(axis=1)
        safe = unique & ~temporal
        triangle = np.zeros(len(words), dtype=bool)
        limit = self.high[words].sum(axis=1) * (1 + 1e-12)
        for src, dst in self.orientations:
            u, v = src[words], dst[words]
            cost = (
                self.distance[self.start, u[:, 0]] + self.distance[v[:, -1], self.end]
            )
            for i in range(3):
                cost += self.distance[v[:, i], u[:, i + 1]]
                triangle |= (v[:, i] == u[:, i + 1]) & self.adj[u[:, i], v[:, i + 1]]
            safe &= cost > limit
        # Two sides of a triangle can always be replaced by the third,
        # preserving detector and logical parity and leaving at most three.
        return safe | triangle


def _certify_eight(
    graph: DecodingGraph, edges: _Edges, windows: list[_Row], eight: _Eight
) -> float:
    """Install an odds-weighted residual sampler and return its mass fraction."""
    low, high = _costs(graph, edges, windows)
    if not np.all((low > 0) & (high >= low) & np.isfinite(high)):
        return 1.0
    escape = _pairs(edges, windows, eight, trace_paths=True, temporal_only=True)
    proof = _Proof(edges, low, high, escape)
    blocks = []
    masses = []
    checked = []
    for words in _words(eight):
        values = eight.totals[words].prod(axis=1)
        checked.append(float(values.sum()))
        keep = ~proof.corrected(words)
        if keep.any():
            blocks.append(words[keep].astype(np.uint16))
            masses.append(float(values[keep].sum()))
    residual = math.fsum(masses)
    if not 0 < residual < eight.weight or not math.isclose(
        math.fsum(checked), eight.weight, rel_tol=1e-10
    ):
        return 1.0
    eight.residual = np.concatenate(blocks)
    eight.cdf = _cdf(eight, eight.residual)
    return residual / eight.weight


def _cdf(eight: _Eight, words: NDArray[np.uint16]) -> _Weights:
    """Use the same summation order for compiled and persisted selections."""
    cdf = np.empty(len(words))
    for start in range(0, len(cdf), 65536):
        part = slice(start, start + 65536)
        cdf[part] = eight.totals[words[part]].prod(axis=1)
    np.cumsum(cdf, out=cdf)
    return cdf
