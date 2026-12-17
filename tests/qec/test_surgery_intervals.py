"""Fault-count intervals and coverage checks."""

import itertools
import math

import pytest

pytest.importorskip("numpy")

import numpy as np

from flagquantum.qec._surgery.estimation import strata
from flagquantum.qec._surgery.estimation.replay import _interval

pytestmark = pytest.mark.unit

stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def test_overflow_mass_and_intervals() -> None:
    p = np.array([0.0, 0.01, 0.03, 0.2, 0.9])
    mass, tail = strata._masses(p, 2)
    ref = np.zeros(4)
    for bits in itertools.product([0, 1], repeat=len(p)):
        ref[min(sum(bits), 3)] += np.where(bits, p, 1 - p).prod()
    np.testing.assert_allclose([*mass, tail], ref)
    _, tiny = strata._masses(np.full(4, 1e-7), 3)
    assert tiny == pytest.approx(1e-28, abs=1e-40)
    assert _interval(0, 30, 0.05) == pytest.approx((0, 1 - 0.025 ** (1 / 30)))
    assert _interval(30, 30, 0.05) == pytest.approx((0.025 ** (1 / 30), 1))


@pytest.mark.parametrize(("n", "alpha"), [(472, 0.005), (32, 0.0005), (648, 0.0045)])
def test_fixed_budget_rare_hit_limits(n: int, alpha: float) -> None:
    """Verify zero and single hit tails independently of the beta quantile."""
    zero = _interval(0, n, alpha)
    one = _interval(1, n, alpha)
    assert zero[0] == 0 < one[0] < zero[1] < one[1] < 1
    assert math.exp(n * math.log1p(-zero[1])) == pytest.approx(alpha / 2, rel=1e-11)
    assert -math.expm1(n * math.log1p(-one[0])) == pytest.approx(alpha / 2, rel=1e-11)
    upper = one[1]
    left_tail = (1 + (n - 1) * upper) * math.exp((n - 1) * math.log1p(-upper))
    assert left_tail == pytest.approx(alpha / 2, rel=1e-11)
    for hits, (lo, hi) in enumerate((zero, one)):
        opposite = _interval(n - hits, n, alpha)
        assert opposite == pytest.approx((1 - hi, 1 - lo), abs=1e-14)


@pytest.mark.parametrize(("n", "limit"), [(140, 6), (140, 12), (422, 30), (422, 44)])
def test_binomial_gate_inversion(n: int, limit: int) -> None:
    """Check inclusive count thresholds and the complementary miss convention."""
    alpha = 0.04
    _, upper = _interval(limit, n, alpha)
    lower, _ = _interval(limit + 1, n, alpha)

    def accepted(p: float) -> float:
        return math.fsum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(limit + 1)
        )

    assert accepted(upper) == pytest.approx(alpha / 2, abs=1e-13)
    assert accepted(lower) == pytest.approx(1 - alpha / 2, abs=1e-13)
    assert _interval(n - limit, n, alpha)[0] == pytest.approx(1 - upper, abs=1e-14)
    assert _interval(n - limit - 1, n, alpha)[1] == pytest.approx(1 - lower, abs=1e-14)


@pytest.mark.parametrize("cohorts", [1, 2])
def test_simultaneous_pilot_limits_at_extreme_counts(cohorts: int) -> None:
    """Charge both tails in each of six rates per independent pilot budget."""
    alpha = 0.05 / (6 * cohorts)
    for n in (10 * 512, 128 * 648, 128 * 6478):
        zero = _interval(0, n, alpha)
        full = _interval(n, n, alpha)
        expected = -math.expm1(math.log(alpha / 2) / n)
        assert zero[0] == 0 and full[1] == 1
        assert zero[1] == pytest.approx(expected, rel=1e-11, abs=1e-16)
        assert full[0] == pytest.approx(1 - expected, abs=1e-14)
        one = _interval(1, n, alpha)
        assert 0 < one[0] < zero[1] < one[1]
        assert -math.expm1(n * math.log1p(-one[0])) == pytest.approx(
            alpha / 2, rel=1e-11
        )


@pytest.mark.parametrize(
    ("n", "p"), [(560, 0.0098), (1688, 0.954), (25912, 0.48), (2592, 0.0)]
)
def test_repeated_review_tail_budget(n: int, p: float) -> None:
    """Invert each discrete tail and charge it across six rates and eight looks."""
    from scipy.stats import binom

    alpha = 0.04 / (6 * 8)
    low = int(binom.ppf(alpha / 2, n, p))
    high = int(binom.isf(alpha / 2, n, p))
    assert _interval(low, n, alpha)[1] >= p
    assert _interval(high, n, alpha)[0] <= p
    if low:
        assert _interval(low - 1, n, alpha)[1] < p
    if high < n:
        assert _interval(high + 1, n, alpha)[0] > p
    risk = binom.cdf(low - 1, n, p) + binom.sf(high, n, p)
    assert 6 * 8 * risk <= 0.04


@pytest.mark.parametrize("p", [0.05, 0.5, 0.95])
def test_overlapping_prefix_interval_budget(p: float) -> None:
    """Enumerate first exits without treating cumulative counts as independent."""
    batch = 5
    looks = 4
    alpha = 0.04 / looks
    limits = [
        [_interval(k, n, alpha) for k in range(n + 1)]
        for n in range(batch, batch * looks + 1, batch)
    ]
    mass = [
        math.comb(batch, k) * p**k * (1 - p) ** (batch - k) for k in range(batch + 1)
    ]
    exits = np.zeros(looks)
    for path in itertools.product(range(batch + 1), repeat=looks):
        probability = math.prod(mass[k] for k in path)
        for i, count in enumerate(itertools.accumulate(path)):
            lo, hi = limits[i][count]
            if not lo <= p <= hi:
                exits[i] += probability
                break
    assert np.all(exits <= alpha + 1e-12)
    assert 0 < exits.sum() <= 0.04 + 1e-12


def test_weighted_binomial_bounds_at_tail_breakpoints() -> None:
    """Check both one-sided limits before combining unequal stratum weights."""
    sizes = (5, 8, 19)
    alphas = (0.002, 0.004, 0.034)
    weights = np.array([0.12, 0.18, 0.70])
    ends = []
    for n, alpha in zip(sizes, alphas, strict=True):
        limits = np.array([_interval(k, n, alpha) for k in range(n + 1)])
        assert np.all(np.diff(limits, axis=0) > 0)
        for p in np.unique(limits):
            mass = np.array(
                [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
            )
            # The closed interval includes its endpoints. The adjacent
            # open ranges may lose an outcome at the breakpoint.
            if p > 0:
                assert mass[limits[:, 0] >= p].sum() <= alpha / 2 + 1e-12
            if p < 1:
                assert mass[limits[:, 1] <= p].sum() <= alpha / 2 + 1e-12
        ends.append(limits)

    counts = np.array(list(itertools.product(*(range(n + 1) for n in sizes))))
    bounds = sum(
        w * limits[k] for w, limits, k in zip(weights, ends, counts.T, strict=True)
    )
    for rates in ((0.0, 1.0, 0.0), (1e-7, 0.96, 0.5), (0.01, 0.99, 1.0)):
        target = weights @ rates
        probabilities = np.ones(len(counts))
        for k, n, p in zip(counts.T, sizes, rates, strict=True):
            probabilities *= (
                np.array([math.comb(n, i) for i in k]) * p**k * (1 - p) ** (n - k)
            )
        assert math.isclose(float(probabilities.sum()), 1.0)
        covered = (bounds[:, 0] <= target) & (target <= bounds[:, 1])
        assert probabilities[covered].sum() >= 1 - sum(alphas) - 1e-12
