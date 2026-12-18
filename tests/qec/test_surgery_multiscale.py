"""Check multiscale odds spending, inversion and checkpoint continuity."""

import math
from pathlib import Path

import pytest

from flagquantum.experimental import qec
from flagquantum.qec._surgery.estimation.sequential import (
    _tilt_costs,
    _tilt_grid,
    _tilted_sequence,
)
from tests.qec.test_surgery_checkpoint import _options, _plan

pytestmark = pytest.mark.unit


def test_preassigned_spending_survives_extensions() -> None:
    grid = _tilt_grid(128)
    alpha = 0.01
    previous = {}
    for n in (1, 128, 4096, 10**8, 2**53 - 1):
        tests = dict(_tilt_costs(grid, n, alpha, True))
        weights = {t: 2 * math.exp(-n * cost) / alpha for t, cost in tests.items()}
        for t, weight in previous.items():
            assert weights[t] == pytest.approx(weight)
        j = len(weights) - len(grid)
        assert math.fsum(weights.values()) + 0.4 == pytest.approx(1 - 0.12 / (j + 1))
        assert min(weights) <= 4 / math.sqrt(n)
        previous = weights
    assert len(previous) > len(grid)


@pytest.mark.parametrize("n", [256, 10**6, 10**12, 2**53 - 1])
def test_inversion_and_endpoint_bets(n: int) -> None:
    alpha = 0.05
    grid = _tilt_grid(256)
    for hits in (0, 1, n // 3, n - 1, n):
        lo, hi = _tilted_sequence(hits, n, alpha, grid, multiscale=True)
        assert 0 <= lo <= hits / n <= hi <= 1
        # Independently check that the endpoints are just outside the
        # accepted region, and that the empirical mean is inside.
        for sign, bound in ((1, lo), (-1, hi)):
            if bound in (0, 1) or hits in (0, n):
                continue
            excess = max(
                sign * t * (hits / n) - math.log1p(bound * math.expm1(sign * t)) - cost
                for t, cost in _tilt_costs(grid, n, alpha, True)
            )
            assert -1e-14 <= excess <= 1e-10
        if hits == 0:
            assert hi == pytest.approx(
                -math.expm1(-math.log(5 / alpha) / n), rel=2e-14, abs=0
            )
        if hits == n:
            assert lo == pytest.approx(math.exp(-math.log(5 / alpha) / n))


def test_shrinks_past_initial_grid_floor() -> None:
    grid = _tilt_grid(256)
    n = 10**12
    lo, hi = _tilted_sequence(n // 2, n, 0.05, grid)
    lower, upper = _tilted_sequence(n // 2, n, 0.05, grid, multiscale=True)
    assert upper - lower < 1e-5 < 0.01 < hi - lo


def test_checkpoint_and_forecast(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    plan = _plan()
    opts = dict(_options(), checkpoint=path)
    first = qec.estimate_surgery_stratified(plan, tilted="multiscale", **opts)
    assert first["interval_method"] == "multiscale_odds_cs"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="incompatible configuration"):
        qec.estimate_surgery_stratified(plan, tilted=True, **opts)
    assert before == path.read_bytes()
    forecast = qec.forecast_surgery_budget(path, target_width=0.001)
    assert forecast == qec.forecast_surgery_budget(first, target_width=0.001)
    assert forecast["status"] == "projected"
    assert forecast["projected_floor"] == first["tail_mass"]
    assert forecast["projected_width"] <= 0.001
    assert qec.forecast_surgery_budget(path)["status"] == "budget_limit"
    extended = qec.estimate_surgery_stratified(
        plan, tilted="multiscale", extra_shots=8192, **opts
    )
    assert extended["stages"][: len(first["stages"])] == first["stages"]
    assert (
        qec.estimate_surgery_stratified(plan, tilted="multiscale", **opts) == extended
    )
    assert qec.forecast_surgery_budget(
        path, target_width=0.005
    ) == qec.forecast_surgery_budget(extended, target_width=0.005)


def test_requires_explicit_mode_and_stages() -> None:
    plan = _plan()
    with pytest.raises(ValueError, match="tilted must"):
        qec.estimate_surgery_stratified(plan, tilted="auto", **_options())
    with pytest.raises(ValueError, match="tilted requires"):
        qec.estimate_surgery_stratified(
            plan, tilted="multiscale", **dict(_options(), target_width=None)
        )


@pytest.mark.parametrize("p", [0.01, 0.25, 0.5, 0.99])
def test_probability_of_any_miss_across_looks(p: float) -> None:
    """Propagate only Bernoulli paths that have never missed the true rate."""
    grid = _tilt_grid(8)
    alpha = 0.05
    alive = [1.0]
    for n in range(1, 129):
        following = [0.0] * (n + 1)
        for h, mass in enumerate(alive):
            following[h] += mass * (1 - p)
            following[h + 1] += mass * p
        for h, mass in enumerate(following):
            if mass:
                lo, hi = _tilted_sequence(h, n, alpha, grid, multiscale=True)
                if not lo <= p <= hi:
                    following[h] = 0.0
        alive = following
    assert 1 - alpha <= math.fsum(alive) < 1
