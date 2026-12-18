"""Conditional sixth-order sampling with certified projected subgroups."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.certification.fifth_order import _Five
from flagquantum.qec._surgery.certification.fourth_order import _elementary

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]


def _suffix(weights: _Weights, count: int) -> _Weights:
    """Negated suffix CDFs for increasing, distinct mechanism indices."""
    row = np.ones(len(weights) + 1)
    rows = []
    for _ in range(count):
        row = np.r_[np.cumsum((weights * row[1:])[::-1])[::-1], 0.0]
        row /= row[0]
        rows.append(-row)
    return np.stack(rows[::-1])


def _subset(table: _Weights, n: int, rng: np.random.Generator) -> _Ids:
    start = np.zeros(n, dtype=np.int64)
    columns = []
    for row in table:
        value = (1 - rng.random(n)) * row[start]
        index = np.searchsorted(row, value, side="right") - 1
        columns.append(index)
        start = index + 1
    return np.stack(columns, axis=1)


class _Six:
    """Partition by visible mechanism count before sampling the residual.

    Up to three visible mechanisms are certified. With four or five visible
    mechanisms the existing projections apply. Invisible extensions are
    disjoint subsets, so multiply by their elementary symmetric sums.
    Keep all six-visible cases stochastic, including repeated edges.
    """

    def __init__(self, five: _Five):
        self.five = five
        visible, hidden = five.visible_p, five.hidden_p
        odds = np.concatenate((visible, hidden))
        total = _elementary(odds, 6)
        pairs = _elementary(hidden, 2)
        lifted = _elementary(odds) * pairs * five.four.shares
        singles = hidden.sum()
        self.mix = np.array(
            [
                _elementary(visible, 6),
                five.mix[0] * singles,
                lifted[1],
                lifted[3],
            ]
        )
        flip = five.path * singles + lifted[0]
        residual = self.mix.sum()
        self.shares = np.array([flip, residual, total - flip - residual]) / total
        self.visible = _suffix(visible, 6)
        self.hidden = _suffix(hidden, 2) if pairs else None

    def other(self, n: int, rng: np.random.Generator) -> _Ids:
        kind = rng.choice(4, n, p=self.mix / self.mix.sum())
        result = np.empty((n, 6), dtype=np.int64)
        five = self.five
        rows = np.flatnonzero(kind == 0)
        result[rows] = five.visible[_subset(self.visible, len(rows), rng)]
        rows = np.flatnonzero(kind == 1)
        if len(rows):
            five.fill_visible(result[:, :5], rows, rng)
            result[rows, 5] = rng.choice(
                five.hidden, len(rows), p=five.hidden_p / five.hidden_p.sum()
            )
        for k, draw in enumerate((five.four.other, five.eight.draw), 2):
            rows = np.flatnonzero(kind == k)
            if len(rows):
                assert self.hidden is not None
                result[rows, :4] = draw(len(rows), rng)
                result[rows, 4:] = five.hidden[_subset(self.hidden, len(rows), rng)]
        return result
