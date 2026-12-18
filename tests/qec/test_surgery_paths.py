"""Shortest logical walks and conditional count sampling."""

import itertools
import json
import math

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.sampling import importance as imp
from flagquantum.qec._surgery.sampling.paths import _END, _START, _Count, _shortest

pytestmark = pytest.mark.unit
stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _plan(c: fq.Circuit, d: int = 3) -> dict:
    return qec.compile_surgery_execution(
        c,
        qec.optimize_surgery_resources(
            c,
            distances=(d,),
            parallelism=(2,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )


def test_walk_marginalizes_parallel_and_hidden_edges():
    edges = {
        (_START, 0): [0, 1],
        (_START, 1): [2],
        (0, 2): [3],
        (1, 2): [4],
        (2, _END): [5],
    }
    p = np.arange(1, 8) * 0.015
    path = _shortest(edges, p)
    assert path is not None
    bits = np.array(list(itertools.product((0, 1), repeat=len(p))), dtype=np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    target = np.where(bits, p, 1 - p).prod(axis=1)
    expected = np.zeros(len(bits))
    for first in range(3):
        for a, b in itertools.combinations((first, 3 + int(first == 2), 5), 2):
            rows = (bits[:, a] & bits[:, b]).astype(bool) & (
                bits[:, :6].sum(axis=1) == 2
            )
            expected[rows] += (
                p[first] / p[:3].sum() / 3 * np.where(bits[rows, 6], p[6], 1 - p[6])
            )
    np.testing.assert_allclose(target * np.exp(path.log_ratio(packed)), expected)
    assert expected.sum() == pytest.approx(1)
    path.force(packed, np.random.default_rng(42))
    assert np.isfinite(path.log_ratio(packed)).all()
    np.testing.assert_array_equal((packed[:, 0] >> 6) & 1, bits[:, 6])
    assert _shortest({(_START, 0): [0]}, p) is None


def test_fixed_count_distribution():
    p = np.array([0, 0.05, 0.12, 0.3, 0.65])
    law = _Count(p, 2)
    pairs = list(itertools.combinations(range(len(p)), 2))
    probs = np.array(
        [
            math.prod(x if i in pair else 1 - x for i, x in enumerate(p))
            for pair in pairs
        ]
    )
    assert math.exp(law.log_mass) == pytest.approx(probs.sum())
    packed = np.full((40000, 1), 255, dtype=np.uint8)
    law.force(packed, np.random.default_rng(303))
    counts = np.bincount(packed[:, 0], minlength=32)
    observed = np.array([counts[2**i + 2**j] for i, j in pairs])
    assert observed.sum() == len(packed)
    np.testing.assert_allclose(observed / len(packed), probs / probs.sum(), atol=0.009)


def test_ninth_order_conditional_masks_and_overflow() -> None:
    """Resolve a rare ninth-order event across two bytes without losing the tail."""
    from flagquantum.qec._surgery.estimation.strata import _masses

    p = np.zeros(16)
    active = [0, 1, 2, 4, 6, 7, 8, 10, 11, 13, 15]
    p[active] = np.arange(1, 12) * 1e-8
    mass, tail = _masses(p, 9)
    law = _Count(p, 9)
    expected = np.zeros(1 << 16)
    overflow = []
    for k in range(9, 12):
        for subset in itertools.combinations(active, k):
            weight = math.prod(x if i in subset else 1 - x for i, x in enumerate(p))
            if k == 9:
                expected[sum(1 << i for i in subset)] = weight
            else:
                overflow.append(weight)
    assert math.isclose(mass[9], expected.sum(), rel_tol=1e-12)
    assert math.isclose(math.exp(law.log_mass), mass[9], rel_tol=1e-12)
    assert math.isclose(tail, math.fsum(overflow), rel_tol=1e-12)

    packed = np.full((60000, 2), 255, dtype=np.uint8)
    law.force(packed, np.random.default_rng(17009))
    masks = packed[:, 0].astype(np.int64) + 256 * packed[:, 1].astype(np.int64)
    counts = np.bincount(masks, minlength=len(expected))
    probs = expected / expected.sum()
    sigma = np.sqrt(probs * (1 - probs) / len(packed))
    assert np.all(np.abs(counts / len(packed) - probs) <= 6 * sigma)


@pytest.mark.parametrize("d", [3, 5])
def test_walk_replay_and_budget(d):
    plan = _plan(fq.Circuit(1).h(0).h(0), d)

    def run():
        return qec.estimate_surgery_importance(
            plan,
            expected="0",
            noise=1e-6,
            path_fraction=0.9,
            shots=1024,
            batch_shots=256,
            pilot_shots=128,
        )

    r = run()
    assert r == json.loads(json.dumps(run(), allow_nan=False))
    assert r["total_shots"] == 1152
    for part in (r, r["pilot"]):
        assert part["path_lengths"] == [d]
        assert (
            part["component_shots"][-1]
            == part["directed_shots"]
            == part["path_shots"]
            > 0
        )
        assert sum(part["component_shots"]) == part["shots"]
        assert part["underflowed_weights"] == 0
    assert r["proposal_failures"] > 0


@pytest.mark.parametrize("backend", ["native", "pymatching"])
def test_guarded_lanes(backend):
    plan = _plan(fq.Circuit(2).h(0).t(0).tdg(0).h(0).h(1).h(1))
    r = qec.estimate_surgery_importance(
        plan,
        expected="00",
        noise=1e-5,
        path_fraction=0.5,
        odds_multiplier=1,
        shots=512,
        matching_backend=backend,
    )
    assert 0 < r["directed_shots"] <= r["path_shots"]
    assert abs(r["mean_weight"] - 1) < 0.2


def test_no_path_is_nominal(monkeypatch):
    monkeypatch.setattr(
        imp._Directed, "__init__", lambda self, *args: setattr(self, "paths", [])
    )
    r = qec.estimate_surgery_importance(
        _plan(fq.Circuit(1).h(0).h(0)),
        expected="0",
        noise=1e-5,
        path_fraction=0.9,
        odds_multiplier=1,
        shots=128,
    )
    assert r["path_shots"] > 0 and r["directed_shots"] == 0
    assert r["mean_weight"] == pytest.approx(1)


@pytest.mark.parametrize("value", [True, -0.1, 1, float("nan"), None])
def test_invalid_fraction(value):
    with pytest.raises(ValueError, match="path_fraction"):
        qec.estimate_surgery_importance(
            _plan(fq.Circuit(1).h(0)), expected="0", noise=0.001, path_fraction=value
        )


def test_guarded_partition_marginalizes_over_every_lane():
    plan = _plan(fq.Circuit(2).h(0).t(0).tdg(0).h(0).h(1).h(1))
    state = imp._Readout(plan, 64, 133, 64)
    vm = imp._WeightedVM(
        plan, 64, 133, 0.001, 9, 3, False, faults=(), trace=False, hybrid=state
    )
    selected = np.zeros(64, dtype=int)
    masks = []

    class Law:
        directed = None

        def __init__(self, program):
            self.graph = program.graph

        def draw(self, mask, rng, chosen):
            masks.append(chosen)
            n = len(mask)
            return (
                np.zeros((n, self.graph.num_detectors), dtype=np.uint8),
                np.zeros((n, self.graph.num_observables), dtype=np.uint8),
                np.tile([0.0, math.log(2)], (n, 1)),
            )

    enqueue = vm._enqueue

    def record(local, wires, rows, inject):
        before = vm.path_log[rows].copy()
        job = enqueue(local, wires, rows, inject)
        selected[rows] += masks.pop()
        contribution = np.exp(vm.path_log[rows]) - np.exp(before)
        np.testing.assert_allclose(
            contribution,
            2
            * len(wires)
            * (local[-1]["end"] - local[0]["start"])
            / (2 * plan["cycles"]),
        )
        return job

    vm._enqueue = record
    _, weights = vm.sample(plan, Law, np.random.default_rng(55), 0.1, path_fraction=0.6)
    np.testing.assert_array_equal(selected, vm.path_draw)
    np.testing.assert_allclose(weights, 1 / (0.1 + 0.9 * (0.4 + 0.6 * 2)))


def test_strategy_fit_keeps_support_and_scales_second_moments() -> None:
    prior = np.array([0.1, 0.18, 0.72])
    np.testing.assert_array_equal(imp._fit_strategies(prior, np.zeros(3), 0), prior)
    mass = np.array([0.0, 4.0, 1.0])
    fitted = imp._fit_strategies(prior, mass, 8)
    # Equal products of prior and second moment give equal incremental shares.
    np.testing.assert_allclose(fitted, 0.7 * prior + 0.3 * np.array([0, 0.5, 0.5]))
    np.testing.assert_allclose(fitted, imp._fit_strategies(prior, mass * 1e-100, 8))
    assert np.all(imp._fit_strategies(prior, mass, 1e6) >= 0.4 * prior)


def test_auto_pilot_and_frozen_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    calls = []

    def sample(self, plan, law, rng, nominal, shares, path_fraction, count_share):
        calls.append((self.seed, path_fraction, count_share))
        n = self.shots
        self.tilted = np.ones(n, dtype=int)
        self.log_ratio = np.zeros(n)
        self.path_log = np.tile([-np.inf, 0.0], (n, 1))
        self.path_draw = np.zeros(n, dtype=bool)
        self.directed_shots = 0
        self.path_lengths = {3}
        return np.full((n, 1), int(len(calls) == 1), dtype=np.uint8), np.ones(n)

    monkeypatch.setattr(imp._WeightedVM, "sample", sample)
    result = qec.estimate_surgery_importance(
        plan,
        expected="0",
        noise=1e-6,
        odds_multiplier=1,
        path_fraction="auto",
        shots=16,
        pilot_shots=8,
        batch_shots=8,
    )
    assert len(calls) == len({c[0] for c in calls}) == 3
    assert calls[0][1:] == pytest.approx((0.9, 0.8))
    assert calls[1][1:] == calls[2][1:] and calls[1][2] > 0.8
    assert result["pilot"]["off_walk_failures"] == 8
    assert result["pilot"]["off_walk_failure_share"] == 1
    assert result["failure_rate"] == result["off_walk_failures"] == 0
    assert result["off_walk_failure_share"] is None


@pytest.mark.parametrize("d", [3, 7])
def test_auto_strategy_replay(d: int) -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), d)

    def run():
        return qec.estimate_surgery_importance(
            plan,
            expected="0",
            noise=1e-6,
            path_fraction="auto",
            shots=256,
            pilot_shots=128,
            batch_shots=64,
        )

    r = run()
    assert r == json.loads(json.dumps(run(), allow_nan=False))
    assert r["pilot"]["strategy_shares"] == pytest.approx(
        dict(global_odds=0.1, walk=0.18, count=0.72)
    )
    assert r["path_lengths"] == [d]
    assert sum(r["mixture_shares"]) == pytest.approx(1)
    shares = r["strategy_shares"]
    assert min(shares.values()) > 0 and sum(shares.values()) == pytest.approx(1)
    assert r["path_fraction"] == pytest.approx(shares["walk"] + shares["count"])
    assert r["total_shots"] == 384
    assert 0 <= r["off_walk_failures"] <= r["proposal_failures"]


@pytest.mark.parametrize("backend", ["native", "pymatching"])
def test_auto_prior_matches_fixed_guarded_likelihood(backend: str) -> None:
    plan = _plan(fq.Circuit(2).h(0).t(0).tdg(0).h(0).h(1).h(1))
    opts = dict(
        expected="00",
        noise=1e-4,
        odds_multiplier=(3.0, 10.0),
        shots=96,
        pilot_shots=0,
        matching_backend=backend,
    )
    fixed = qec.estimate_surgery_importance(plan, path_fraction=0.9, **opts)
    auto = qec.estimate_surgery_importance(plan, path_fraction="auto", **opts)
    for key in (
        "component_shots",
        "proposal_failures",
        "failure_rate",
        "mean_weight",
        "standard_error",
    ):
        assert auto[key] == pytest.approx(fixed[key])
    assert auto["pilot"] is None


@pytest.mark.parametrize("noise,nominal", [(0, 0.1), (0.001, 1.0)])
def test_auto_inactive(noise: float, nominal: float) -> None:
    r = qec.estimate_surgery_importance(
        _plan(fq.Circuit(1).h(0).h(0)),
        expected="0",
        noise=noise,
        nominal_fraction=nominal,
        path_fraction="auto",
        shots=16,
    )
    assert r["pilot"] is None and r["path_shots"] == 0
    assert r["mean_weight"] == pytest.approx(1)
