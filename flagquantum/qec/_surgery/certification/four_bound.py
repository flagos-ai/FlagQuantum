"""Conservative support for a first streaming decision on four errors."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.certification.triples import _CostCache
from flagquantum.qec._surgery.sampling.paths import _distances

if TYPE_CHECKING:
    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec._surgery.certification.eight_edge import _Eight
    from flagquantum.qec.dem.graph import DecodingGraph

_Mask = NDArray[np.bool_]
_Ids = NDArray[np.int64]
_Edges = list[tuple[int, int]]


def _cost_bound(
    graph: DecodingGraph, edges: _Edges, windows: list[_Row]
) -> list[float] | None:
    """Check every possible correction edge in the readout component."""
    n = graph.num_detectors
    nodes = {v for edge in edges for v in edge if v >= 0}
    physical = {(u, n if v < 0 else v) for u, v in edges}
    if physical != {
        e.detectors
        for e in graph.edges
        if e.detectors[0] in nodes or e.detectors[1] in nodes
    }:
        return None
    cache = _CostCache(graph, bool(windows and windows[0].get("backend") == "native"))
    margins = []
    for w in windows:
        left = w["left"]
        compiled = cache.get(left, w["stop"], w["right"])
        internal = [
            (u, v)
            for u, v, _ in compiled.decode.__self__.edges()
            if v is not None and u + left in nodes
        ]
        if not internal:
            return None
        low = w["min_cost"]
        minimum = float("inf")
        for start in range(0, len(internal), 256):
            pairs = np.asarray(internal[start : start + 256])
            bits = np.zeros((len(pairs), compiled.detectors), dtype=np.uint8)
            bits[np.arange(len(pairs))[:, None], pairs] = 1
            _, weights = compiled.decode(bits, return_weights=True)
            minimum = min(minimum, float(weights.min()))
        # A simple trail has at most two terminal edges. Even five
        # correction edges must include at least three internal edges.
        limit = 4 * w["max_cost"]
        margin = 3 * minimum + 2 * low - limit
        if not margin > 1e-12 * limit:
            return None
        margins.append(margin)
    return margins


def _pairs(
    edges: _Edges,
    windows: list[_Row],
    eight: _Eight,
    *,
    trace_paths: bool = False,
    temporal_only: bool = False,
) -> _Mask:
    """Cover both logical trails and trails escaping to unseen detectors."""
    # Two selections in either order with a completion in at most eight steps.
    possible = eight.table[eight.table[0]] >= 0
    possible |= possible.T
    if temporal_only:
        possible.fill(False)
    for w in windows:
        if w["gap"] != 7:
            continue
        left, stop, right = w["left"], w["stop"], w["right"]
        adj: dict[int, set[int]] = defaultdict(set)
        for u, v in edges:
            if left <= u < right and v >= 0:
                end = min(v, right)
                adj[u].add(end)
                adj[end].add(u)
        depth = _distances(adj, right)
        # A trail touching a commit and reaching the cut needs seven
        # steps plus one physical port. Its port must be at the commit.
        for port, (root, v) in enumerate(edges):
            if v >= 0 or not left <= root < stop or depth.get(root) != 7:
                continue
            distance = _distances(adj, root)
            candidates = [port]
            for i, (x, y) in enumerate(edges):
                if not left <= x < right or y < 0:
                    continue
                y = min(y, right)
                if (
                    distance.get(x, 9) + depth.get(y, 9) == 6
                    or distance.get(y, 9) + depth.get(x, 9) == 6
                ):
                    candidates.append(i)
            if not trace_paths:
                possible[np.ix_(candidates, candidates)] = True
                continue
            # A shortest escape decreases depth at every step. Two
            # branches at the same depth cannot both be selected.
            reachable: dict[int, set[int]] = defaultdict(set)
            for i in sorted(
                candidates[1:],
                key=lambda j: max(depth[edges[j][0]], depth[min(edges[j][1], right)]),
            ):
                x, y = edges[i]
                y = min(y, right)
                if depth[x] < depth[y]:
                    x, y = y, x
                suffix = list(reachable[y])
                possible[i, suffix] = True
                possible[suffix, i] = True
                reachable[x].add(i)
                reachable[x].update(suffix)
            possible[port, candidates] = True
            possible[candidates, port] = True
    return cast(_Mask, possible)


def _support_mass(
    first: _Ids, weight: NDArray[np.float64], windows: list[_Row], pairs: _Mask
) -> float:
    """Sum four-edge chains once in detector order in the owning window."""
    order = np.argsort(first, kind="stable")
    total = 0.0
    for w in windows:
        ids = order[(first[order] >= w["left"]) & (first[order] < w["right"])]
        if len(ids) < 4:
            continue
        values = weight[ids]
        starts = first[ids]
        follow = np.triu(pairs[np.ix_(ids, ids)], 1)
        same = np.triu(starts[:, None] == starts, 1)
        # With a repeated first detector the committed syndrome may
        # cancel. Keep every suffix, even when no short trail covers it.
        suffix = values
        unrestricted = values
        for _ in range(2):
            suffix = values * np.einsum("ij,j->i", follow, suffix)
            unrestricted = values * np.r_[np.cumsum(unrestricted[:0:-1])[::-1], 0.0]
        tails = np.einsum("ij,j->i", same, unrestricted)
        tails += np.einsum("ij,j->i", follow & ~same, suffix)
        total += float(np.sum(values * (starts < w["stop"]) * tails))
    return total


class _Support:
    """Outside this cover a nonempty first commit leaves at most three errors.

    Split the visible error/correction difference into simple cycles and
    terminal paths. Switching any such piece preserves the syndrome.
    Local optimality and the cost bounds preclude more correction edges
    than errors on a piece. A logical or escaping piece touching the
    commit must therefore use all four errors and have length at most
    eight. Otherwise switch just the pieces touching the commit, keeping
    the logical frame. A committed correction removes at least one edge.
    If none is committed at the first affected detector, at least two
    errors start there and the repeated-detector rule retains the set.
    """

    def __init__(self, edges: _Edges, windows: list[_Row], eight: _Eight):
        self.first = np.array([u for u, _ in edges])
        self.pairs = _pairs(edges, windows, eight)
        self.weight = _support_mass(self.first, eight.totals, windows, self.pairs)

    def contains(self, projected: _Ids) -> _Mask:
        key = self.first[projected] * len(self.first) + projected
        ordered = np.take_along_axis(projected, np.argsort(key, axis=1), axis=1)
        repeated = self.first[ordered[:, 0]] == self.first[ordered[:, 1]]
        result: _Mask = repeated | self.pairs[ordered[:, :-1], ordered[:, 1:]].all(
            axis=1
        )
        return result
