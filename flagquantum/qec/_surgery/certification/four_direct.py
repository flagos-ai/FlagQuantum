"""Conditional draws from the paired fourth-order cover."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from flagquantum.qec._surgery.certification.four_anchor import _Anchor

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]
_LIMIT = 8_000_000


def _select(cdf: _Weights, start: _Ids, end: _Ids, rng: np.random.Generator) -> _Ids:
    """Invert independent slices of a flat array of row-local cumulative sums."""
    total = cdf[end - 1]
    target = np.minimum(rng.random(len(start)) * total, np.nextafter(total, 0.0))
    return _search(cdf, start, end, target)


def _search(cdf: _Weights, start: _Ids, end: _Ids, target: _Weights) -> _Ids:
    lo, hi = start, end - 1
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        advance = cdf[mid] <= target
        lo = np.where(advance, mid + 1, lo)
        hi = np.where(advance, hi, mid)
    return lo


class _Direct:
    """Index compatible suffixes sparsely and silent suffixes by repeated pair."""

    def __init__(self, size: int, repeated: int):
        capacity = min(_LIMIT, size**3 // 6)
        self.ids = np.empty(capacity, dtype=np.uint16)
        self.third = np.empty(capacity)
        self.fourth = np.empty(capacity)
        self.used = 0
        self.leading: list[_Ids] = []
        self.blocks: list[tuple[_Ids, _Ids, _Weights]] = []
        self.silent = np.empty((repeated, size))
        self.excluded = np.empty_like(self.silent)

    def add(self, i: int, ids: _Ids, common: _Weights, pairs: _Weights) -> bool:
        """Store only rows with at least two positive common successors."""
        rows = np.flatnonzero(pairs > 0)
        if not len(rows):
            return True
        values = common[rows]
        r, col = np.nonzero(values)
        end = self.used + len(r)
        if end > len(self.ids):
            return False
        sl = slice(self.used, end)
        self.ids[sl] = ids[col]
        fourth = np.cumsum(values, axis=1)
        self.fourth[sl] = fourth[r, col]
        third = np.cumsum(values * (fourth[:, -1:] - fourth), axis=1)
        self.third[sl] = third[r, col]
        self.used = end
        self.leading.append(np.full(len(rows), i, dtype=np.int64))
        self.blocks.append((ids[rows], np.bincount(r), third[:, -1].copy()))
        return True

    def finish(self, anchor: _Anchor, weights: _Weights) -> None:
        """Choose a,b by their odds times the mass of eligible suffixes."""
        self.a = np.concatenate([*self.leading, anchor.a])
        self.b = np.concatenate([*(b for b, _, _ in self.blocks), anchor.b])
        lengths = np.concatenate(
            [np.empty(0, dtype=np.int64), *(n for _, n, _ in self.blocks)]
        )
        self.offsets = np.r_[0, lengths.cumsum()]
        suffix = np.concatenate([*(v for _, _, v in self.blocks), self.silent[:, -1]])
        self.cdf = np.cumsum(weights[self.a] * weights[self.b] * suffix)
        self.blocks.clear()
        self.leading.clear()
        self.ends = np.searchsorted(anchor.first, anchor.first, side="right")

    def draw(self, anchor: _Anchor, n: int, rng: np.random.Generator) -> _Ids:
        target = np.minimum(
            rng.random(n) * self.cdf[-1], np.nextafter(self.cdf[-1], 0.0)
        )
        k = np.searchsorted(self.cdf, target, side="right")
        a, b = self.a[k], self.b[k]
        c, d = np.empty_like(k), np.empty_like(k)
        split = len(self.offsets) - 1
        path = k < split
        rows = k[path]
        start, end = self.offsets[rows], self.offsets[rows + 1]
        pos = _select(self.third, start, end, rng)
        c[path] = self.ids[pos]
        d[path] = self.ids[_suffix(self.fourth, pos, end, rng)]
        if not path.all():
            x, y = a[~path], b[~path]
            size = len(anchor.first)
            start = (k[~path] - split) * size
            z = _select(self.silent.ravel(), start, start + size, rng) - start
            c[~path] = z
            # A compatible prefix must exclude common successors to
            # avoid duplicating a selection already owned by a path.
            overlap = anchor.links[x, y] & anchor.links[x, z] & anchor.links[y, z]
            stop = np.where(anchor._unrestricted(x, y, z), anchor.end[x], self.ends[z])
            last = np.empty_like(z)
            for mask, table, base in (
                (overlap, self.excluded, start),
                (~overlap, anchor.full, y * size),
            ):
                last[mask] = (
                    _suffix(
                        table.ravel(),
                        base[mask] + z[mask],
                        base[mask] + stop[mask],
                        rng,
                    )
                    - base[mask]
                )
            d[~path] = last
        return anchor.eight.resolve(anchor.order[np.column_stack((a, b, c, d))], rng)


def _suffix(cdf: _Weights, pos: _Ids, end: _Ids, rng: np.random.Generator) -> _Ids:
    """Draw strictly after pos, conditioning on the upper limit end."""
    lower, upper = cdf[pos], cdf[end - 1]
    if np.any(upper <= lower):
        raise ArithmeticError("empty conditional suffix")
    u = lower + rng.random(len(pos)) * (upper - lower)
    return _search(cdf, pos + 1, end, np.minimum(u, np.nextafter(upper, lower)))
