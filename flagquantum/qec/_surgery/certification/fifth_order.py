"""Conditional sampling after five independent mechanism activations."""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec._surgery.certification.fourth_order import _elementary

if TYPE_CHECKING:
    from flagquantum.qec._surgery.certification.eight_edge import _Eight
    from flagquantum.qec._surgery.certification.fourth_order import _Four

_Ids = NDArray[np.int64]
_Weights = NDArray[np.float64]


class _Five:
    """Resolve all but one conditional stratum before replay.

    Four odd edges require exactly one invisible mechanism. Five odd
    edges must be distinct. Five on a common seven- or eight-edge path
    have a complement of at most three with opposite logical parity.
    All other projections with fewer than four odd edges are corrected.
    """

    def __init__(self, four: _Four, eight: _Eight, odds: _Weights, total: float):
        self.four = four
        self.eight = eight
        self.visible = np.flatnonzero(four.ids >= 0)
        self.hidden = np.flatnonzero((four.ids < 0) & (odds > 0))
        self.visible_p = odds[self.visible]
        self.hidden_p = odds[self.hidden]
        # Every valid terminal state can finish along a shortest suffix.
        # Count selected sets once even when both path lengths are possible.
        suffix = np.ones(len(eight.table))
        suffix[-1] = 0
        for _ in range(5):
            suffix = suffix[eight.table] @ eight.totals
        self.path = float(suffix[0])
        distinct = _elementary(eight.totals, 5)
        self.acceptance = 120 * (distinct - self.path) / self.visible_p.sum() ** 5
        self._total = total
        self._lift = _elementary(odds) * self.hidden_p.sum()
        self._set_weights(distinct - self.path)

    def _set_weights(self, visible: float) -> None:
        # Invisible mechanisms cannot repeat any of the four visible ones.
        # Resolve the exact and sampled pieces using the fourth-order law.
        lifted = self._lift * self.four.shares
        self.mix = np.array([visible, lifted[1], lifted[3]])
        flip = self.path + lifted[0]
        residual = self.mix.sum()
        self.shares = (
            np.array([flip, residual, self._total - flip - residual]) / self._total
        )

    def with_eight_proof(self, four: _Four) -> _Five:
        """Reuse the visible paths and reweight only the lifted distribution."""
        assert four.eight is not None
        law = copy(self)
        law.four = four
        law.eight = four.eight
        law._set_weights(self.mix[0])
        return law

    def other(self, n: int, rng: np.random.Generator) -> _Ids:
        # Mixing in proportion to conditional mass gives one IID binomial
        # sample, including the ties on lifted eight-edge paths.
        kind = rng.choice(3, n, p=self.mix / self.mix.sum())
        result = np.empty((n, 5), dtype=np.int64)
        for i, draw in enumerate((self.four.other, self.eight.draw), 1):
            rows = np.flatnonzero(kind == i)
            if len(rows):
                result[rows, :4] = draw(len(rows), rng)
                result[rows, 4] = rng.choice(
                    self.hidden, len(rows), p=self.hidden_p / self.hidden_p.sum()
                )
        self.fill_visible(result, np.flatnonzero(kind == 0), rng)
        return result

    def fill_visible(self, result: _Ids, rows: _Ids, rng: np.random.Generator) -> None:
        n = len(result)
        probs = self.visible_p / self.visible_p.sum()
        while len(rows):
            size = min(4 * n, max(16, int(1.1 * len(rows) / self.acceptance)))
            ids = rng.choice(self.visible, (size, 5), p=probs)
            projected = self.four.ids[ids]
            distinct = (np.diff(np.sort(projected, axis=1), axis=1) > 0).all(axis=1)
            # All 5! permutations have equal probability.
            keep = distinct & (self.eight.terminal(projected) < 0)
            accepted = ids[keep][: len(rows)]
            result[rows[: len(accepted)]] = accepted
            rows = rows[len(accepted) :]


def _build_five(four: _Four, p: _Weights) -> _Five | None:
    if four.eight is None or four.support is None:
        return None
    rates = p[: len(four.ids)]
    odds = rates / (1 - rates)
    odds /= odds.sum()
    total = _elementary(odds, 5)
    if not total > 0:
        return None
    law = _Five(four, four.eight, odds, total)
    if not np.all(law.shares > 0) or not law.acceptance > 0.01:
        return None
    return law
