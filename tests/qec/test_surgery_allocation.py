"""Fault-count allocation and coverage checks."""

import itertools
import math
import sys

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.estimation import strata
from tests.qec._surgery_plan import _plan

pytestmark = pytest.mark.unit

# Patch model construction where the lane replay looks it up.
_lane_module = sys.modules[strata._Layout.__module__]
stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def test_adaptive_pilot_is_charged_and_excluded_from_inference() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    opts = dict(expected="0", noise=0.001, batch_shots=37, seed=92)
    result = qec.estimate_surgery_stratified(
        plan, shots_by_order=(1, 96, 160), adaptive=True, **opts
    )
    assert result["adaptive"] and result["pilot_shots"] == 8
    assert result["total_shots"] == 257
    assert [r["order"] for r in result["allocation"]] == [1, 2]
    assert all(
        r["pilot_shots"] == 4 and r["subgroup"] is None for r in result["allocation"]
    )
    counts = tuple(r["shots"] for r in result["strata"])
    assert sum(counts) == 249 and counts[0] == 1
    assert counts[1] > counts[2] > 0
    fixed = qec.estimate_surgery_stratified(plan, shots_by_order=counts, **opts)
    assert fixed["strata"] == result["strata"]
    assert fixed["lower"] == result["lower"] and fixed["upper"] == result["upper"]
    assert "allocation" not in fixed


@pytest.mark.parametrize(("pool", "pilot"), [(63, 0), (64, 2), (127, 2), (128, 4)])
def test_adaptive_pilot_budget_boundaries(pool: int, pilot: int) -> None:
    """At each pilot threshold charge both groups and replay only inference."""
    plan = _plan(fq.Circuit(1).h(0))
    opts = dict(expected="1", noise=1e-5, batch_shots=17, seed=251)
    result = qec.estimate_surgery_stratified(
        plan, shots_by_order=(pool // 2, pool - pool // 2), adaptive=True, **opts
    )
    assert result["total_shots"] == pool
    assert result["pilot_shots"] == pilot
    assert [g["pilot_shots"] for g in result["allocation"]] == (
        [pilot // 2] * 2 if pilot else []
    )
    counts = tuple(s["shots"] for s in result["strata"])
    assert sum(counts) == pool - pilot
    replay = qec.estimate_surgery_stratified(plan, shots_by_order=counts, **opts)
    assert result["strata"] == replay["strata"]
    assert (result["lower"], result["upper"]) == (replay["lower"], replay["upper"])


def test_adaptive_intrinsic_randomness_and_pooled_budget() -> None:
    plan = _plan(fq.Circuit(1).h(0))
    opts = dict(expected="1", noise=1e-5, adaptive=True, batch_shots=63)
    first = qec.estimate_surgery_stratified(plan, shots_by_order=(64, 960), **opts)
    second = qec.estimate_surgery_stratified(plan, shots_by_order=(960, 64), **opts)
    assert first["allocation"] == second["allocation"]
    assert first["strata"] == second["strata"]
    assert first["allocation"][0]["order"] == 0
    assert first["pilot_shots"] == 32 and first["total_shots"] == 1024
    assert first["lower"] < 0.5 < first["upper"]


def test_adaptive_directed_subgroups_and_pauli_reference() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0).x(0), 7)
    opts = dict(
        noise=1e-6,
        shots_by_order=(1, 16, 16, 16, 1024, 256, 128),
        direct_five=True,
        adaptive=True,
        batch_shots=64,
    )
    r = qec.estimate_surgery_stratified(plan, expected="1", **opts)
    assert r["adaptive"] and r["directed_five"]
    assert r["total_shots"] == 1409 and r["pilot_shots"] == 44
    assert [g["subgroup"] for g in r["allocation"]] == [
        "other_visible",
        "length_eight",
        "residual",
        None,
    ]
    assert r["strata"][0]["conditional_rate"] == 0
    assert r["strata"][4]["subgroups"][2]["conditional_rate"] == 0
    assert [g["shots"] for g in r["allocation"]] == [
        r["strata"][4]["subgroups"][1]["shots"],
        r["strata"][4]["subgroups"][3]["shots"],
        r["strata"][5]["shots"],
        r["strata"][6]["shots"],
    ]
    assert r["total_shots"] == r["pilot_shots"] + sum(t["shots"] for t in r["strata"])
    other = qec.estimate_surgery_stratified(plan, expected="0", **opts)
    for a, b in zip(r["allocation"], other["allocation"], strict=True):
        assert a["shots"] == b["shots"] > 0
        assert a["pilot_failures"] + b["pilot_failures"] == a["pilot_shots"]
    for a, b in zip(r["strata"], other["strata"], strict=True):
        assert a["conditional_rate"] + b["conditional_rate"] == pytest.approx(1)


def test_adaptive_fallback_and_validation() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    for budget in ((1,), (1, 128), (1, 20, 43)):
        opts = dict(expected="0", noise=1e-6, shots_by_order=budget)
        result = qec.estimate_surgery_stratified(plan, adaptive=True, **opts)
        assert not result.pop("adaptive")
        assert result.pop("allocation") == [] and result.pop("pilot_shots") == 0
        assert result == qec.estimate_surgery_stratified(plan, **opts)
    with pytest.raises(ValueError, match="adaptive"):
        qec.estimate_surgery_stratified(plan, adaptive=1, **opts)


def test_allocation_reacts_to_variance_without_starving_zero_hits() -> None:
    from flagquantum.qec._surgery.estimation.allocation import _allocate

    rows = [
        dict(mass=mass, pilot_shots=100, pilot_failures=hits)
        for mass, hits in ((0.2, 0), (0.2, 50), (0.2, 100), (0.0, 0))
    ]
    _allocate(rows, 10**7, 0.01)
    a, b, c, d = [r["shots"] for r in rows]
    assert a + b + c + d == 10**7
    assert b > a > 1 and d == 1
    assert a == pytest.approx(c, rel=0.01)


@pytest.mark.parametrize("tilted", [False, True])
def test_bernoulli_sequence_simultaneous_crossing_probability(tilted: bool) -> None:
    from flagquantum.qec._surgery.estimation.sequential import (
        _sequence,
        _tilt_grid,
        _tilted_sequence,
    )

    grid = _tilt_grid(64)

    # Absorb every path at the FIRST missed interval. Summing marginal
    # noncoverage at the last look alone would miss optional stopping.
    alpha = 0.05
    rates = np.array([0, 1e-4, 0.01, 0.1, 0.3, 0.5, 0.95, 1])
    alive = np.ones((len(rates), 1))
    for n in range(1, 65):
        following = np.zeros((len(rates), n + 1))
        following[:, 1:] += alive * rates[:, None]
        following[:, :-1] += alive * (1 - rates[:, None])
        for k in range(n + 1):
            lo, hi = (
                _tilted_sequence(k, n, alpha, grid)
                if tilted
                else _sequence(k, n, alpha)
            )
            assert 0 <= lo <= k / n <= hi <= 1
            following[(rates < lo) | (rates > hi), k] = 0
        alive = following
    assert np.all(alive.sum(axis=1) >= 1 - alpha)
    assert np.any(alive.sum(axis=1) < 0.9999)


def test_sequence_likelihood_threshold_and_symmetry() -> None:
    from scipy.special import betaln

    from flagquantum.qec._surgery.estimation.sequential import _sequence

    for k, n in ((0, 1), (0, 1000000), (1, 300000), (49, 100), (73, 73)):
        lo, hi = _sequence(k, n, 0.01)
        opposite = _sequence(n - k, n, 0.01)
        assert (lo, hi) == pytest.approx((1 - opposite[1], 1 - opposite[0]), abs=1e-12)
        for endpoint in (lo, hi):
            if 0 < endpoint < 1:
                log_ratio = (
                    betaln(k + 0.1, n - k + 0.1)
                    - betaln(0.1, 0.1)
                    - k * math.log(endpoint)
                    - (n - k) * math.log1p(-endpoint)
                )
                assert log_ratio == pytest.approx(math.log(100), abs=1e-6)


@pytest.mark.parametrize("tilted", [False, True])
def test_staged_optional_stopping_uses_same_prefix_and_all_shots(tilted: bool) -> None:
    plan = _plan(fq.Circuit(1).h(0))
    opts = dict(
        tilted=tilted,
        expected="0",
        noise=0,
        shots_by_order=(8192,),
        batch_shots=71,
        seed=19,
    )
    full = qec.estimate_surgery_stratified(plan, target_width=1e-12, **opts)
    assert full["total_shots"] == 8192 and not full["target_met"]
    assert full["stop_reason"] == "budget_exhausted"
    early = qec.estimate_surgery_stratified(
        plan, target_width=0.10, adaptive=True, **opts
    )
    assert early["target_met"] and early["stop_reason"] == "target_width"
    assert early["interval_method"] == (
        "tilted_odds_cs" if tilted else "beta_mixture_cs"
    )
    assert early["pilot_shots"] == 0
    assert 1 < len(early["stages"]) < len(full["stages"])
    assert early["stages"] == full["stages"][: len(early["stages"])]
    assert all(r["width"] > 0.10 for r in early["stages"][:-1])
    last = early["stages"][-1]
    assert last["width"] <= 0.10
    assert last["lower"] == early["lower"] and last["upper"] == early["upper"]
    assert early["total_shots"] == last["shots"][0] == early["strata"][0]["shots"]
    assert early["strata"][0]["failures"] == last["failures"][0]


@pytest.mark.parametrize("tilted", [False, True])
def test_stages_directed_accounting_and_exact_rows(tilted: bool) -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0).x(0), 7)
    opts = dict(
        noise=1e-6,
        shots_by_order=(1, 8, 8, 8, 512, 256, 128),
        direct_five=True,
        tilted=tilted,
        target_width=1e-25,
        batch_shots=64,
    )
    result = qec.estimate_surgery_stratified(plan, expected="1", **opts)
    assert result["total_shots"] == 897 and result["pilot_shots"] == 0
    assert not result["target_met"] and result["adaptive"]
    assert len(result["stages"]) > 2
    assert result["stages"][-1]["shots"] == [g["shots"] for g in result["allocation"]]
    for stage in result["stages"]:
        assert stage["total_shots"] == 1 + sum(stage["shots"])
        assert stage["width"] == pytest.approx(
            stage["upper"] - stage["lower"], rel=1e-10, abs=1e-30
        )
    for a, b in itertools.pairwise(result["stages"]):
        assert all(v > u for u, v in zip(a["shots"], b["shots"], strict=True))
    for s in result["strata"][4:6]:
        assert s["shots"] == sum(g["shots"] for g in s["subgroups"])
        assert s["failures"] == sum(g["failures"] for g in s["subgroups"])
        for key in ("lower", "upper", "contribution"):
            assert math.isclose(
                s[key], sum(g[key] for g in s["subgroups"]), rel_tol=1e-12
            )
    opposite = qec.estimate_surgery_stratified(plan, expected="0", **opts)
    assert [s["shots"] for s in result["stages"]] == [
        s["shots"] for s in opposite["stages"]
    ]
    assert opposite["stages"][-1]["width"] == pytest.approx(
        result["stages"][-1]["width"], rel=1e-9, abs=1e-30
    )


def test_stage_tail_floor_and_tiny_budget() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    opts = dict(expected="0", noise=0.001, target_width=1e-15)
    exact = qec.estimate_surgery_stratified(plan, shots_by_order=(1,), **opts)
    assert not exact["target_met"] and exact["allocation"] == []
    assert exact["stages"][0]["width"] == exact["tail_mass"] > 0
    small = qec.estimate_surgery_stratified(plan, shots_by_order=(1, 1, 2), **opts)
    assert small["total_shots"] == 4 and len(small["stages"]) == 1
    assert not small["target_met"]


@pytest.mark.parametrize(
    "width", [0, -0.01, True, 1.1, float("nan"), float("inf"), "0.5"]
)
def test_invalid_stage_width(width: object) -> None:
    with pytest.raises(ValueError, match="target_width"):
        qec.estimate_surgery_stratified(
            _plan(fq.Circuit(1).h(0)),
            expected="0",
            noise=0,
            shots_by_order=(10,),
            target_width=width,
        )


def test_auto_cutoff_uses_stable_upper_tail_and_smallest_order() -> None:
    p = np.array([0.1, 0.03, 0.02, 0.4, 0.6, 0.999, 0.005, 0.2, 0.001])
    for cutoff in range(1, len(p) + 1):
        expected, tail = strata._masses(p, cutoff)
        limit = tail + expected[-1] / 2
        assert strata._extend_cutoff(p, 0, limit, len(p)) == (expected, tail)
    tiny = np.array([1e-9] * 10)
    masses, tail = strata._extend_cutoff(tiny, 1, 1e-51, len(tiny))
    assert len(masses) == 6
    assert 0 < tail < 1e-51
    assert math.isclose(tail, math.comb(10, 6) * 1e-54, rel_tol=1e-8)


def test_auto_cutoff_matches_explicit_staged_replay() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(
        expected="0",
        noise=1e-6,
        target_width=1.25e-18,
        direct_five=True,
        seed=2027,
        batch_shots=64,
    )
    manual = qec.estimate_surgery_stratified(
        plan, shots_by_order=(1, 2, 3, 4, 512, 128, 64), **opts
    )
    request = (1, 2, 3, 4, 512, 192)
    auto = qec.estimate_surgery_stratified(
        plan, shots_by_order=request, auto_extend=True, **opts
    )
    info = auto.pop("cutoff")
    assert (info["initial"], info["final"], info["sampled_budget"]) == (5, 6, 704)
    assert info["initial_tail"] > opts["target_width"] > auto["tail_mass"]
    assert auto["total_shots"] == 705 and not auto["target_met"]
    assert auto.pop("shots_by_order") == list(request)
    manual.pop("shots_by_order")
    assert auto == manual


def test_auto_cutoff_reuses_certified_budget_and_enables_directed_orders() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    result = qec.estimate_surgery_stratified(
        plan,
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 8, 8, 256),
        target_width=1e-22,
        auto_extend=True,
        direct_five=True,
    )
    assert result["cutoff"]["final"] == 7
    assert result["cutoff"]["sampled_budget"] == 272
    assert result["total_shots"] == 273 and result["tail_mass"] < 1e-22
    assert result["directed_five"] and result["split_eight"]
    assert result["stratum_confidence"] == pytest.approx(1 - 0.05 / 5)
    assert result["stop_reason"] == "budget_exhausted"


def test_auto_cutoff_charges_added_exact_order(monkeypatch: pytest.MonkeyPatch) -> None:
    def model(program):
        return stim.DetectorErrorModel(
            f"error(0.2) L1\nerror(0.1) L0\ndetector D{program.graph.num_detectors - 1}"
        )

    monkeypatch.setattr(_lane_module, "_model", model)
    plan = _plan(fq.Circuit(1).h(0).h(0))
    result = qec.estimate_surgery_stratified(
        plan,
        expected="0",
        noise=0.001,
        shots_by_order=(3,),
        target_width=1e-4,
        auto_extend=True,
    )
    assert result["cutoff"]["final"] == 2 and result["tail_mass"] == 0
    assert [s["shots"] for s in result["strata"]] == [1, 1, 1]
    assert result["total_shots"] == 3 and result["strata"][2]["exact"]


def test_auto_cutoff_noop_and_insufficient_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    opts = dict(expected="0", noise=1e-6, shots_by_order=(1, 80), target_width=0.1)
    unchanged = qec.estimate_surgery_stratified(plan, auto_extend=True, **opts)
    assert unchanged.pop("cutoff")["final"] == 1
    assert unchanged == qec.estimate_surgery_stratified(plan, **opts)

    def forbidden(*args, **kwargs):
        pytest.fail("budget check must precede replay")

    monkeypatch.setattr(strata._Layout, "_replay_flips", forbidden)
    for certify in (False, True):
        with pytest.raises(ValueError, match="auto_extend requires more shots"):
            qec.estimate_surgery_stratified(
                plan,
                expected="0",
                noise=1e-6,
                shots_by_order=(1,),
                auto_extend=True,
                certify_triples=certify,
                target_width=1e-5,
            )
    with pytest.raises(ValueError, match="requires target_width"):
        qec.estimate_surgery_stratified(
            plan, expected="0", noise=0, shots_by_order=(1,), auto_extend=True
        )
    with pytest.raises(ValueError, match="auto_extend must be boolean"):
        qec.estimate_surgery_stratified(plan, auto_extend=1, **opts)


def test_tilted_limits_and_likelihood_ratios() -> None:
    from flagquantum.qec._surgery.estimation.sequential import (
        _tilt_grid,
        _tilted_sequence,
    )

    grid = _tilt_grid(2_170_880)
    alpha = 0.01
    for hits, n in ((0, 1), (0, 1_307_539), (6, 220273), (92050, 628712), (100, 100)):
        lo, hi = _tilted_sequence(hits, n, alpha, grid)
        opposite = _tilted_sequence(n - hits, n, alpha, grid)
        assert (lo, hi) == pytest.approx((1 - opposite[1], 1 - opposite[0]), abs=2e-14)
        assert lo <= hits / n <= hi
        if not hits:
            assert (1 - hi) ** n == pytest.approx(alpha / 5)
        for endpoint, sign in ((lo, 1), (hi, -1)):
            if (sign == 1 and not hits) or (sign == -1 and hits == n):
                continue
            best = max(
                sign * t * hits - n * math.log1p(endpoint * math.expm1(sign * t))
                for t in grid
            )
            limit = math.log(2 * len(grid) / (0.6 * alpha))
            assert best <= limit + 1e-7
            if 0 < hits < n:
                assert best == pytest.approx(limit, abs=1e-7)


def test_tilted_requires_stages_and_accepts_exact_only() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    opts = dict(expected="0", noise=0, shots_by_order=(1,))
    with pytest.raises(ValueError, match="tilted requires target_width"):
        qec.estimate_surgery_stratified(plan, tilted=True, **opts)
    with pytest.raises(ValueError, match="tilted must be boolean"):
        qec.estimate_surgery_stratified(plan, tilted=1, **opts)
    result = qec.estimate_surgery_stratified(
        plan, tilted=True, target_width=1e-10, **opts
    )
    assert result["target_met"] and result["total_shots"] == 1
    assert result["stages"][0]["width"] == 0


def test_tilted_near_cancellation_rounds_outward() -> None:
    from decimal import Decimal, localcontext

    from flagquantum.qec._surgery.estimation.sequential import (
        _tilt_grid,
        _tilted_sequence,
    )

    n = 2**53 - 1
    grid = _tilt_grid(n)
    lo, _ = _tilted_sequence(1, n, 0.05, grid)
    with localcontext() as context:
        context.prec = 80
        cost = (Decimal(2 * len(grid)) / (Decimal("0.6") * Decimal(0.05))).ln()
        exact = max(
            (((t - cost) / n).exp() - 1) / (t.exp() - 1) for t in map(Decimal, grid)
        )
        assert 0 < Decimal(lo) <= exact
