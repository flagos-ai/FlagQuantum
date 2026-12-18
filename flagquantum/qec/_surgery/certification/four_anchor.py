"""Window-local path and syndrome tests for fourth-order replay."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.certification.four_bound import _pairs
from flagquantum.qec._surgery.certification.four_direct import _LIMIT, _Direct

if TYPE_CHECKING:
    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec._surgery.certification.eight_edge import _Eight

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]


def _after(values: _Weights) -> _Weights:
    """Row-wise weight strictly to the right of each column."""
    result = np.zeros_like(values)
    result[:, :-1] = np.cumsum(values[:, :0:-1], axis=1)[:, ::-1]
    return result


class _Anchor:
    """Cover four-error trails and potentially silent first commits.

    Sort edges by first detector, breaking ties by edge index. On a
    short trail all other edges are compatible with the first edge in
    the window containing the first committed correction or error.
    In paired mode the last two edges must also be compatible with
    the second edge. All pairs on a common short trail pass these
    checks. Otherwise a failure requires zero syndrome on the commit.
    Then a,b start together. If c,d start apart, the first
    remaining committed endpoint of a,b must be the start of c, or
    both must lie outside the commit. Distinct projected edges sharing
    a start cannot have the same physical second endpoint.
    """

    def __init__(
        self,
        edges: list[tuple[int, int]],
        windows: list[_Row],
        eight: _Eight,
        *,
        paired: bool = False,
        direct: bool = False,
    ):
        self.paired = paired
        first, second = np.asarray(edges, dtype=np.int64).T
        self.order = np.argsort(first, kind="stable")
        self.rank = np.argsort(self.order)
        self.first = first[self.order]
        self.stop = np.zeros_like(first)
        weight = eight.totals[self.order]
        size = len(edges)
        # A correction may touch the commit before the first error does.
        # Include cuts from every window in which the anchor is visible.
        self.links = _pairs(edges, windows, eight, trace_paths=True)[
            np.ix_(self.order, self.order)
        ]
        end = np.zeros_like(first)
        for w in windows:
            left, stop, right = w["left"], w["stop"], w["right"]
            rows = np.flatnonzero((left <= self.first) & (self.first < stop))
            self.stop[rows] = stop
            end[rows] = np.searchsorted(self.first, right)
        self.other = np.where(second[self.order] < 0, self.stop, second[self.order])
        col = np.arange(size)
        later = (col[:, None] < col) & (col < end[:, None])
        self.end = end
        self.links &= later
        a, b = np.nonzero(later & (self.first[:, None] == self.first))
        index = (
            _Direct(size, len(a))
            if paired and direct and size * len(a) <= _LIMIT
            else None
        )
        values = self.links * weight
        if paired:
            # For each a, restrict b,c,d to its neighbors. For every b,
            # sum increasing pairs c,d that are also neighbors of b.
            self.weight = 0.0
            for i, row in enumerate(self.links):
                ids = np.flatnonzero(row)
                if len(ids) < 3:
                    continue
                common = self.links[np.ix_(ids, ids)] * weight[ids]
                pairs = (common * _after(common)).sum(axis=1)
                if index is not None and not index.add(i, ids, common, pairs):
                    index = None
                self.weight += float(weight[i] * np.sum(weight[ids] * pairs))
        else:
            # Each anchored triple is counted once in increasing order.
            triples = values * _after(values * _after(values))
            self.weight = float(weight @ triples.sum(axis=1))
            del triples
        self.cdf = np.cumsum(values, axis=1, out=values)
        stars = weight * self.cdf[:, -1] ** 3 / 6

        self.a, self.b = a, b
        # Count silent candidates outside the anchored class. For fixed
        # a,b,c, either every later d is eligible or only ties with c.
        self.full = np.cumsum(weight * later, axis=1)
        repeated = weight[a] * weight[b] * self.full[b, -1] ** 2 / 2
        ends = np.searchsorted(self.first, self.first, side="right") - 1
        for start in range(0, len(a), 128):
            x, y = a[start : start + 128], b[start : start + 128]
            valid = later[y] * weight
            compatible = self.links[x, y, None] & self.links[x]
            if paired:
                compatible &= self.links[y]
            complete = self._unrestricted(x[:, None], y[:, None], col)
            last = _after(valid)
            matched = _after(valid * compatible)
            # Exclude suffixes already counted by the anchor. At a tie
            # stop the suffix sum at the end of the current detector.
            last -= np.where(complete, 0.0, last[:, ends])
            matched -= np.where(complete, 0.0, matched[:, ends])
            if index is not None:
                sl = slice(start, start + len(x))
                # Use the actual fourth-edge CDF endpoints for each c.
                # Subtracting two independently rounded suffix masses
                # could otherwise give an empty choice positive weight.
                outside = np.cumsum(valid * ~compatible, axis=1)
                index.excluded[sl] = outside
                full = self.full[y]
                upper = np.where(complete, self.end[x, None] - 1, ends)
                free = np.take_along_axis(full, upper, axis=1) - full
                restricted = np.take_along_axis(outside, upper, axis=1) - outside
                index.silent[sl] = np.cumsum(
                    valid * np.where(compatible, restricted, free), axis=1
                )
            self.weight += float(
                (weight[x] * weight[y])
                @ np.sum(valid * (last - compatible * matched), axis=1)
            )
        # IID suffixes have six or two permutations. Reject duplicates
        # and count the intersection only through the anchored proposal.
        self.proposal = np.cumsum(np.r_[stars, repeated])
        self.eight = eight
        self.direct = None
        if index is not None and self.weight > 0:
            index.finish(self, weight)
            if np.isclose(index.cdf[-1], self.weight, rtol=1e-10, atol=0):
                self.direct = index

    def _unrestricted(self, a: _Ids, b: _Ids, c: _Ids) -> NDArray[np.bool_]:
        stop = self.stop[a]
        return cast(
            NDArray[np.bool_],
            np.minimum(np.minimum(self.other[a], self.other[b]), stop)
            == np.minimum(self.first[c], stop),
        )

    def contains(self, projected: _Ids) -> NDArray[np.bool_]:
        a, b, c, d = np.sort(self.rank[projected], axis=1).T
        star = self.links[a, b] & self.links[a, c] & self.links[a, d]
        if self.paired:
            star &= self.links[b, c] & self.links[b, d]
        silent = (self.first[a] == self.first[b]) & (
            (self.first[c] == self.first[d]) | self._unrestricted(a, b, c)
        )
        return cast(NDArray[np.bool_], (star | silent) & (d < self.end[a]))

    def propose(self, n: int, rng: np.random.Generator) -> _Ids:
        """Draw from the cover, allowing rejections before mechanism lookup."""
        if self.direct is not None:
            return self.direct.draw(self, n, rng)
        # Clamp rounded products below the last nonempty CDF bin.
        total = self.proposal[-1]
        target = np.minimum(rng.random(n) * total, np.nextafter(total, 0.0))
        k = np.searchsorted(self.proposal, target, side="right")
        size = len(self.first)
        repeat = k >= size
        row = k.copy()
        row[repeat] = self.b[k[repeat] - size]
        out = np.empty((n, 4), dtype=np.int64)
        out[:, 0] = row
        out[repeat, 0] = self.a[k[repeat] - size]
        out[repeat, 1] = row[repeat]
        for mask, cdf, width in ((~repeat, self.cdf, 3), (repeat, self.full, 2)):
            rows = row[mask, None]
            totals = cdf[rows, -1]
            targets = np.minimum(
                rng.random((len(rows), width)) * totals, np.nextafter(totals, 0.0)
            )
            low = np.zeros_like(targets, dtype=np.int64)
            high = np.full_like(low, size - 1)
            while np.any(low < high):
                mid = (low + high) // 2
                advance = cdf[rows, mid] <= targets
                low = np.where(advance, mid + 1, low)
                high = np.where(advance, high, mid)
            out[mask, -width:] = np.sort(low, axis=1)
        a, b, c, d = out.T
        keep = (a < b) & (b < c) & (c < d)
        star = self.links[a, b] & self.links[a, c] & self.links[a, d]
        suffix = (self.first[c] == self.first[d]) | self._unrestricted(a, b, c)
        keep &= ~repeat | (~star & suffix)
        if self.paired:
            # Keep ownership with the original proposal, including silent
            # sets that lose their star under the stronger pair test.
            silent = (self.first[a] == self.first[b]) & suffix
            keep &= silent | (self.links[b, c] & self.links[b, d])
        return self.eight.resolve(self.order[out[keep]], rng)
