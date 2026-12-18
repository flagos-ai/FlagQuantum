"""Automatic proposal selection and full-trajectory importance weights."""

import json
import math

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.sampling import importance as imp

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _plan(n: int = 2, d: int = 3) -> dict:
    c = fq.Circuit(1)
    for _ in range(n):
        c.h(0)
    return qec.compile_surgery_execution(
        c,
        qec.optimize_surgery_resources(
            c,
            distances=(d,),
            parallelism=(1,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )


def test_joint_likelihood_with_guard() -> None:
    # The second lane executes only when the first mechanism fires.
    shares = np.array([0.25, 0.75])
    factors = (3.0, 14.0)
    mass = failures = 0.0
    for bits in [(0,), (1, 0), (1, 1)]:

        def probability(r: float, bits: tuple[int, ...] = bits) -> float:
            p = [r * x / (1 - x + r * x) for x in (0.02, 0.07)]
            return math.prod(p[i] if b else 1 - p[i] for i, b in enumerate(bits))

        target = probability(1.0)
        proposal = 0.1 * target + 0.9 * sum(
            a * probability(r) for a, r in zip(shares, factors, strict=True)
        )
        ratios = np.zeros((1, len(factors)))
        for i, b in enumerate(bits):
            for j, r in enumerate(factors):
                ratios[0, j] += b * math.log(r) - math.log1p((r - 1) * (0.02, 0.07)[i])
        w = imp._weights(imp._mixture(ratios, shares), 0.1)[0]
        assert proposal * w == pytest.approx(target)
        mass += proposal * w
        if len(bits) == 2 and bits[1]:
            failures += proposal * w
    assert mass == pytest.approx(1)
    assert failures == pytest.approx(0.02 * 0.07)


def test_extreme_ratios_and_no_failure_fallback() -> None:
    shares = np.full(3, 1 / 3)
    log = imp._mixture(np.array([[-1e6, -1e6, -1e6], [1e6, 1.0, 0.0]]), shares)
    np.testing.assert_allclose(imp._weights(log, 0.25), [4, 0])
    np.testing.assert_allclose(imp._adapt(np.zeros(3), 0.0), shares)
    mass = np.array([2.0, 0.0, 0.0])
    low = imp._adapt(mass, 1)
    high = imp._adapt(mass, 1000)
    assert high[0] > low[0] > 1 / 3
    assert high.min() >= 0.2 / 3 and high.sum() == pytest.approx(1)


def test_pilot_is_excluded(monkeypatch: pytest.MonkeyPatch) -> None:
    seeds = []

    def draw(self, plan, law, rng, nominal, shares):
        seeds.append(self.seed)
        self.tilted = np.ones(self.shots, dtype=np.int64)
        self.log_ratio = np.tile([2.0, -2.0], (self.shots, 1))
        return np.full((self.shots, 1), len(seeds) == 1, dtype=np.uint8), np.ones(
            self.shots
        )

    monkeypatch.setattr(imp._WeightedVM, "sample", draw)
    r = qec.estimate_surgery_importance(
        _plan(),
        expected="0",
        noise=0.001,
        odds_multiplier=(4.0, 10.0),
        pilot_shots=8,
        shots=11,
        batch_shots=8,
    )
    assert len(set(seeds)) == 3
    assert r["pilot"]["proposal_failures"] == 8
    assert r["mixture_shares"][0] > 0.5
    assert r["total_shots"] == 19 and r["shots"] == 11
    assert r["failure_rate"] == 0 and r["max_failure_share"] is None
    assert r["upper"] == pytest.approx(min(1, (1 - 0.025 ** (1 / 11)) / 0.1))


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_adaptive_replay_and_budget(backend: str) -> None:
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    plan = _plan()
    options = dict(
        expected="0",
        noise=1e-6,
        shots=4097,
        pilot_shots=1025,
        seed=2027,
        matching_backend=backend,
    )
    r = qec.estimate_surgery_importance(plan, **options)
    assert json.loads(json.dumps(r)) == qec.estimate_surgery_importance(plan, **options)
    assert r["total_shots"] == 5122
    assert len(r["multipliers"]) == 4 and sum(r["mixture_shares"]) == pytest.approx(1)
    assert (
        sum(r["component_shots"]) == 4097 and sum(r["pilot"]["component_shots"]) == 1025
    )
    assert 0 < r["failure_rate"] < 1e-6
    assert 0 < r["max_failure_share"] < 1
    assert all(x > 0 for x in r["component_shots"])
    assert r["failure_effective_sample_size"] > 1


def test_longer_circuits_reduce_tilt() -> None:
    def factors(n: int) -> list[float]:
        return qec.estimate_surgery_importance(
            _plan(n), expected="0", noise=1e-6, shots=10, pilot_shots=0
        )["multipliers"]

    assert max(factors(16)) < max(factors(2)) / 4


def test_explicit_grid_and_no_noise() -> None:
    plan = _plan()
    r = qec.estimate_surgery_importance(
        plan, expected="0", noise=0.001, odds_multiplier=(2.0, 5.0), shots=64
    )
    assert r["pilot"] is None and r["mixture_shares"] == [0.5, 0.5]
    r = qec.estimate_surgery_importance(plan, expected="0", noise=0, shots=65)
    assert r["total_shots"] == 65 and r["mean_weight"] == 1
    assert r["multipliers"] == [1.0] and r["failure_rate"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(odds_multiplier=()),
        dict(odds_multiplier=(3, 3.0)),
        dict(odds_multiplier=(True, 3)),
        dict(odds_multiplier=(1, float("nan"))),
        dict(pilot_shots=-1),
        dict(pilot_shots=True),
        dict(odds_multiplier=3, pilot_shots=10),
    ],
)
def test_bad_settings(bad: dict) -> None:
    with pytest.raises(ValueError):
        qec.estimate_surgery_importance(_plan(), expected="0", noise=0.001, **bad)
