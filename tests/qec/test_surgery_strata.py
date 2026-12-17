"""Whole-trajectory fixed-count strata and simultaneous probability bounds."""

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery import preparation, strata
from flagquantum.qec._surgery.byte_cache import _ByteCache

pytestmark = pytest.mark.unit

# Patch model construction where the lane replay looks it up.
_lane_module = sys.modules[strata._Layout.__module__]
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


def test_overflow_mass_and_intervals() -> None:
    p = np.array([0.0, 0.01, 0.03, 0.2, 0.9])
    mass, tail = strata._masses(p, 2)
    ref = np.zeros(4)
    for bits in itertools.product([0, 1], repeat=len(p)):
        ref[min(sum(bits), 3)] += np.where(bits, p, 1 - p).prod()
    np.testing.assert_allclose([*mass, tail], ref)
    _, tiny = strata._masses(np.full(4, 1e-7), 3)
    assert tiny == pytest.approx(1e-28, abs=1e-40)
    assert strata._interval(0, 30, 0.05) == pytest.approx((0, 1 - 0.025 ** (1 / 30)))
    assert strata._interval(30, 30, 0.05) == pytest.approx((0.025 ** (1 / 30), 1))


@pytest.mark.parametrize(("n", "alpha"), [(472, 0.005), (32, 0.0005), (648, 0.0045)])
def test_fixed_budget_rare_hit_limits(n: int, alpha: float) -> None:
    """Verify zero and single hit tails independently of the beta quantile."""
    zero = strata._interval(0, n, alpha)
    one = strata._interval(1, n, alpha)
    assert zero[0] == 0 < one[0] < zero[1] < one[1] < 1
    assert math.exp(n * math.log1p(-zero[1])) == pytest.approx(alpha / 2, rel=1e-11)
    assert -math.expm1(n * math.log1p(-one[0])) == pytest.approx(alpha / 2, rel=1e-11)
    upper = one[1]
    left_tail = (1 + (n - 1) * upper) * math.exp((n - 1) * math.log1p(-upper))
    assert left_tail == pytest.approx(alpha / 2, rel=1e-11)
    for hits, (lo, hi) in enumerate((zero, one)):
        opposite = strata._interval(n - hits, n, alpha)
        assert opposite == pytest.approx((1 - hi, 1 - lo), abs=1e-14)


@pytest.mark.parametrize(("n", "limit"), [(140, 6), (140, 12), (422, 30), (422, 44)])
def test_binomial_gate_inversion(n: int, limit: int) -> None:
    """Check inclusive count thresholds and the complementary miss convention."""
    alpha = 0.04
    _, upper = strata._interval(limit, n, alpha)
    lower, _ = strata._interval(limit + 1, n, alpha)

    def accepted(p: float) -> float:
        return math.fsum(
            math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(limit + 1)
        )

    assert accepted(upper) == pytest.approx(alpha / 2, abs=1e-13)
    assert accepted(lower) == pytest.approx(1 - alpha / 2, abs=1e-13)
    assert strata._interval(n - limit, n, alpha)[0] == pytest.approx(
        1 - upper, abs=1e-14
    )
    assert strata._interval(n - limit - 1, n, alpha)[1] == pytest.approx(
        1 - lower, abs=1e-14
    )


@pytest.mark.parametrize("cohorts", [1, 2])
def test_simultaneous_pilot_limits_at_extreme_counts(cohorts: int) -> None:
    """Charge both tails in each of six rates per independent pilot budget."""
    alpha = 0.05 / (6 * cohorts)
    for n in (10 * 512, 128 * 648, 128 * 6478):
        zero = strata._interval(0, n, alpha)
        full = strata._interval(n, n, alpha)
        expected = -math.expm1(math.log(alpha / 2) / n)
        assert zero[0] == 0 and full[1] == 1
        assert zero[1] == pytest.approx(expected, rel=1e-11, abs=1e-16)
        assert full[0] == pytest.approx(1 - expected, abs=1e-14)
        one = strata._interval(1, n, alpha)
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
    assert strata._interval(low, n, alpha)[1] >= p
    assert strata._interval(high, n, alpha)[0] <= p
    if low:
        assert strata._interval(low - 1, n, alpha)[1] < p
    if high < n:
        assert strata._interval(high + 1, n, alpha)[0] > p
    risk = binom.cdf(low - 1, n, p) + binom.sf(high, n, p)
    assert 6 * 8 * risk <= 0.04


@pytest.mark.parametrize("p", [0.05, 0.5, 0.95])
def test_overlapping_prefix_interval_budget(p: float) -> None:
    """Enumerate first exits without treating cumulative counts as independent."""
    batch = 5
    looks = 4
    alpha = 0.04 / looks
    limits = [
        [strata._interval(k, n, alpha) for k in range(n + 1)]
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
        limits = np.array([strata._interval(k, n, alpha) for k in range(n + 1)])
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


def test_exact_enumeration_uses_unequal_pattern_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def model(program):
        last = program.graph.num_detectors - 1
        return stim.DetectorErrorModel(
            f"error(0.1) L1\nerror(0.3) L0\ndetector D{last}"
        )

    monkeypatch.setattr(_lane_module, "_model", model)
    plan = _plan(fq.Circuit(1).h(0).h(0))
    r = qec.estimate_surgery_stratified(
        plan, expected="0", noise=0.001, shots_by_order=(1, 2, 1), batch_shots=1
    )
    assert [s["failures"] for s in r["strata"]] == [0, 1, 1]
    assert r["strata"][1]["conditional_rate"] == pytest.approx(0.07 / 0.34)
    assert r["lower"] == r["upper"] == pytest.approx(0.1)
    assert r["tail_mass"] == 0 and r["total_shots"] == 4


def test_separate_lanes_share_one_count(monkeypatch: pytest.MonkeyPatch) -> None:
    def model(program):
        return stim.DetectorErrorModel(
            f"error(0.1) L1\ndetector D{program.graph.num_detectors - 1}"
        )

    monkeypatch.setattr(_lane_module, "_model", model)
    plan = _plan(fq.Circuit(2).h(0).h(1).h(0).h(1))
    r = qec.estimate_surgery_stratified(
        plan, expected="0*", noise=0.001, shots_by_order=(1, 2)
    )
    assert r["mechanisms"] == r["lanes"] == 2
    assert r["strata"][1]["conditional_rate"] == pytest.approx(0.5)
    assert r["lower"] == pytest.approx(0.09)
    assert r["tail_mass"] == pytest.approx(0.01)
    assert r["upper"] == pytest.approx(0.1)


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_multi_lane_frame_and_cx(backend: str) -> None:
    plan = _plan(fq.Circuit(2).x(0).cx(0, 1))
    opts = dict(noise=0, shots_by_order=(32, 10), matching_backend=backend)
    right = qec.estimate_surgery_stratified(plan, expected="11", **opts)
    wrong = qec.estimate_surgery_stratified(plan, expected="10", **opts)
    assert right["lanes"] > 1 and right["upper"] == 0 and right["total_shots"] == 1
    assert wrong["lower"] == 1


def test_intrinsic_readout_randomness_is_sampled() -> None:
    plan = _plan(fq.Circuit(2).h(0).cx(0, 1))
    r = qec.estimate_surgery_stratified(
        plan, expected="00", noise=0, shots_by_order=(1024,), batch_shots=128
    )
    assert not r["strata"][0]["exact"]
    assert 0.4 < r["covered_failure_rate"] < 0.6
    assert r["lower"] < r["covered_failure_rate"] < r["upper"]


def test_replay_and_bonferroni() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))

    def run(n: int):
        return qec.estimate_surgery_stratified(
            plan,
            expected="0",
            noise=1e-6,
            shots_by_order=(1, n, 512, 256),
            batch_shots=80,
            seed=14,
        )

    r = run(800)
    assert r == json.loads(json.dumps(run(800), allow_nan=False))
    assert r["stratum_confidence"] == pytest.approx(0.975)
    assert r["strata"][1]["exact"] and r["strata"][1]["failures"] == 0
    assert r["strata"][2]["failures"] == run(10)["strata"][2]["failures"]
    assert math.fsum(s["mass"] for s in r["strata"]) + r["tail_mass"] == pytest.approx(
        1
    )
    assert r["upper"] == pytest.approx(
        sum(s["upper"] for s in r["strata"]) + r["tail_mass"], abs=1e-24
    )


@pytest.mark.parametrize("bad", [(), [1], (True,), (0,), (1, -1), (1.5,)])
def test_invalid_budget(bad: object) -> None:
    with pytest.raises(ValueError, match="shots_by_order"):
        qec.estimate_surgery_stratified(
            _plan(fq.Circuit(1).h(0)), expected="0", noise=0.001, shots_by_order=bad
        )


def test_feedback_is_rejected() -> None:
    with pytest.raises(ValueError, match="fixed schedule"):
        qec.estimate_surgery_stratified(
            _plan(fq.Circuit(1).t(0)), expected="0", noise=0.001, shots_by_order=(1, 10)
        )


def test_pair_ranks_batch_boundaries_and_large_offsets() -> None:
    for n in (2, 3, 19, 100):
        starts = strata._pair_starts(n)
        expected = list(itertools.combinations(range(n), 2))
        assert starts[-1] == len(expected)
        for start in range(0, len(expected), 17):
            block = expected[start : start + 17]
            np.testing.assert_array_equal(
                strata._pair_indices(starts, start, len(block)), block
            )
    n = 100000
    starts = strata._pair_starts(n)
    np.testing.assert_array_equal(
        strata._pair_indices(starts, math.comb(n, 2) - 1, 1), [[n - 2, n - 1]]
    )


def test_packed_effects_match_stim_with_separators_and_padding() -> None:
    model = stim.DetectorErrorModel(
        "error(0.1) D0 D9 L1 ^ D7 D8 L8\n"
        "error(0) D0\nerror(0.3) D7 D8 L1\nerror(0.2) D9 D10 L8"
    )
    table = strata._effects([(None, model), (None, model)], 16)
    assert table is not None
    assert not table[4:8].any()
    pairs = np.array(list(itertools.combinations([0, 2, 3, 8, 10, 11], 2)))
    flips = table[pairs[:, 0]] ^ table[pairs[:, 1]]
    mask = np.zeros((len(pairs), 16), dtype=np.uint8)
    mask[np.arange(len(pairs))[:, None], pairs] = 1
    packed = np.packbits(mask, axis=1, bitorder="little")
    expected = []
    for i in range(2):
        det, obs, _ = model.compile_sampler(seed=42).sample(
            len(pairs),
            bit_packed=True,
            recorded_errors_to_replay=packed[:, i : i + 1].copy(),
        )
        expected.extend([det, obs])
    np.testing.assert_array_equal(flips, np.column_stack(expected))


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_packed_matches_fallback_across_lanes(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    def model(program):
        last = program.graph.num_detectors - 1
        return stim.DetectorErrorModel(
            f"error(0.1) L1\nerror(0) L0\nerror(0.3) L0\nerror(0.2) L0 L1\ndetector D{last}"
        )

    monkeypatch.setattr(_lane_module, "_model", model)
    plan = _plan(fq.Circuit(2).h(0).h(1).h(0).h(1))

    def run():
        return qec.estimate_surgery_stratified(
            plan,
            expected="00",
            noise=0.001,
            shots_by_order=(1, 6, 15, 3),
            batch_shots=4,
            matching_backend=backend,
        )

    accelerated = run()
    monkeypatch.setattr(strata, "_EFFECT_LIMIT", 0)
    fallback = run()
    assert [s.pop("packed_effects") for s in accelerated["strata"]] == [
        False,
        True,
        True,
        False,
    ]
    assert not any(s.pop("packed_effects") for s in fallback["strata"])
    assert accelerated == fallback


def test_full_distance_three_pairs() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    result = qec.estimate_surgery_stratified(
        plan,
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 695, 241165),
        batch_shots=2048,
    )
    pairs = result["strata"][2]
    assert pairs["packed_effects"] and pairs["exact"]
    assert pairs["shots"] == math.comb(result["mechanisms"], 2)
    assert pairs["failures"] == 18418
    assert pairs["contribution"] == pytest.approx(8.709107670671934e-10, abs=1e-20)


def test_odd_projection_partition() -> None:
    from flagquantum.qec._surgery.triples import _groups

    sizes = [1, 2, 3, 5]
    labels = [0] * 4 + [1 << i for i, m in enumerate(sizes) for _ in range(m)]
    counts = [0] * 4
    for a, b, c in itertools.combinations(labels, 3):
        counts[(a ^ b ^ c).bit_count()] += 1
    assert _groups(sizes, 4) == counts


@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_certified_chain_matches_every_triple(backend: str) -> None:
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    from flagquantum.qec._surgery.probe import _Program
    from flagquantum.qec._surgery.stream import _Stream
    from flagquantum.qec._surgery.triples import _certify, _project
    from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

    graph = DecodingGraph(
        6,
        1,
        tuple(
            [DecodingGraphEdge((0, 6), 0.01, (0,)), DecodingGraphEdge((5, 6), 0.01)]
            + [DecodingGraphEdge((i, i + 1), 0.01) for i in range(5)]
        ),
    )
    model = stim.DetectorErrorModel(
        "\n".join(
            ["error(0.01) D0 L0", "error(0.01) D5"]
            + [f"error(0.01) D{i} D{i + 1}" for i in range(5)]
        )
    )
    program = _Program.__new__(_Program)
    program._setup(graph, backend)
    program.detector_widths = (6,)
    assert _certify([(program, model)], 7, 9, 3)["triples"] == 35
    _, components = _project(graph, model, 7)
    assert components[0]["boundary_distance"] == 7
    assert components[0]["triples_by_odd_edges"] == [0, 0, 0, 35]
    patterns = np.zeros((35, 7), dtype=bool)
    patterns[np.arange(35)[:, None], list(itertools.combinations(range(7), 3))] = True
    events, actual, _ = model.compile_sampler(seed=3).sample(
        35, recorded_errors_to_replay=patterns
    )
    decoder = _Stream(graph, 35, 9, 3, backend=backend)
    decoder.push(events)
    np.testing.assert_array_equal(decoder.finish(), actual)


def test_triple_certificate_and_stream_independence() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(
        expected="0", noise=1e-6, shots_by_order=(1, 8, 8, 64, 128), batch_shots=32
    )
    proof = qec.estimate_surgery_stratified(plan, certify_triples=True, **opts)
    regular = qec.estimate_surgery_stratified(plan, **opts)
    evidence = proof["triple_certificate"]
    assert evidence["certified"] and evidence["triples"] == math.comb(
        proof["mechanisms"], 3
    )
    assert proof["total_shots"] == 129 and proof["stratum_confidence"] == 0.95
    for row in proof["strata"][1:4]:
        assert row["exact"] and row["shots"] == 0 and row["upper"] == 0
        assert row["certified_patterns"] == math.comb(proof["mechanisms"], row["order"])
    for comp in evidence["lanes"][0]["components"]:
        assert sum(comp["triples_by_odd_edges"]) == evidence["triples"]
        assert comp["boundary_distance"] == 7
    windows = evidence["lanes"][0]["windows"]
    assert [w["gap"] for w in windows] == [7, 7, None, None]
    assert all(3 * w["max_cost"] < 4 * w["min_cost"] for w in windows)
    assert proof["strata"][4]["failures"] == regular["strata"][4]["failures"]
    assert "triple_certificate" not in regular


def test_certified_output_uses_zero_fault_reference() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    r = qec.estimate_surgery_stratified(
        plan,
        expected="1",
        noise=1e-6,
        shots_by_order=(1, 2, 3, 4),
        certify_triples=True,
    )
    assert r["triple_certificate"]["certified"]
    assert all(s["conditional_rate"] == 1 for s in r["strata"])


@pytest.mark.parametrize(
    ("d", "window", "noise", "reason"),
    [(3, 9, 1e-6, "boundary"), (7, 8, 1e-6, "unseen"), (7, 9, 0.005, "costs")],
)
@pytest.mark.parametrize("backend", ["pymatching", "native"])
def test_inconclusive_certificate_preserves_sampling(
    d: int, window: int, noise: float, reason: str, backend: str
) -> None:
    if backend == "native":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    plan = _plan(fq.Circuit(1).h(0).h(0), d)
    opts = dict(
        matching_backend=backend,
        expected="0",
        noise=noise,
        window=window,
        shots_by_order=(1, 4, 8, 16),
    )
    r = qec.estimate_surgery_stratified(plan, certify_triples=True, **opts)
    evidence = r.pop("triple_certificate")
    assert not evidence["certified"] and reason in evidence["reason"]
    assert r == qec.estimate_surgery_stratified(plan, **opts)


def test_invalid_certificate_request() -> None:
    with pytest.raises(ValueError, match="certify_triples"):
        qec.estimate_surgery_stratified(
            _plan(fq.Circuit(1).h(0)),
            expected="0",
            noise=0.001,
            shots_by_order=(1,),
            certify_triples=1,
        )


def test_four_partition_matches_exhaustive_weighted_subsets() -> None:
    from flagquantum.qec._surgery.four import _Four, _successors
    from flagquantum.qec._surgery.paths import _END, _START

    # Two shortest walks share a prefix and suffix. A selected subset
    # compatible with both must receive its mass just once.
    edges = [
        (0, _START),
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, _END),
        (4, 7),
        (12, 13),
    ]
    ids = np.array([*range(len(edges)), 0, 0, 7, -1])
    odds = np.arange(1, len(ids) + 1, dtype=float)
    windows = [dict(left=0, stop=4, right=10), dict(left=4, stop=14, right=14)]
    order = _successors(edges)
    assert order is not None
    law = _Four(edges, ids, odds, windows, order)
    paths = [{0, 1, 3, 5, 6, 7, 8}, {0, 2, 4, 5, 6, 7, 8}]
    mass = np.zeros(3)
    residual = {}
    for selected in itertools.combinations(range(len(ids)), 4):
        projected = set(ids[list(selected)])
        weight = math.prod(odds[i] for i in selected)
        if -1 in projected or len(projected) != 4:
            group = 2
        elif any(projected <= path for path in paths):
            group = 0
        elif 10 in projected and min(edges[j][0] for j in projected) < 4:
            group = 2
        else:
            group = 1
            residual[selected] = weight
        mass[group] += weight
    np.testing.assert_allclose(law.shares, mass / mass.sum())
    draws = law.other(30000, np.random.default_rng(7))
    assert all(tuple(row) in residual for row in np.sort(draws, axis=1))
    inclusion = (
        np.array(
            [
                sum(w for subset, w in residual.items() if i in subset)
                for i in range(len(ids))
            ]
        )
        / mass[1]
    )
    np.testing.assert_allclose(
        np.bincount(draws.ravel(), minlength=len(ids)) / len(draws),
        inclusion,
        atol=0.015,
    )


def test_direct_four_accounting_and_reference() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    options = dict(shots_by_order=(1, 16, 16, 16, 513, 64), batch_shots=128, noise=1e-6)

    def run(expected: str):
        return qec.estimate_surgery_stratified(
            plan, expected=expected, direct_four=True, **options
        )

    result = run("0")
    assert result == json.loads(json.dumps(run("0"), allow_nan=False))
    assert result["directed_four"] and result["triple_certificate"]["certified"]
    assert result["total_shots"] == 578
    assert result["stratum_confidence"] == pytest.approx(0.975)
    fourth = result["strata"][4]
    groups = fourth["subgroups"]
    assert [x["shots"] for x in groups] == [0, 513, 0]
    assert groups[0]["conditional_rate"] == 1 and groups[2]["conditional_rate"] == 0
    assert groups[0]["contribution"] == pytest.approx(
        3.0312535868342168e-18, rel=1e-9, abs=1e-28
    )
    for key in ("mass", "lower", "upper", "contribution"):
        assert math.isclose(sum(x[key] for x in groups), fourth[key], rel_tol=1e-12)
    opposite = run("1")["strata"][4]
    assert opposite["conditional_rate"] + fourth["conditional_rate"] == pytest.approx(1)
    assert opposite["failures"] + fourth["failures"] == 513
    base = qec.estimate_surgery_stratified(
        plan, expected="0", certify_triples=True, **options
    )
    assert result["strata"][5] == base["strata"][5]


def test_direct_four_fallback() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    opts = dict(expected="0", shots_by_order=(1, 16, 16, 16, 33), noise=1e-6)
    result = qec.estimate_surgery_stratified(plan, direct_four=True, **opts)
    assert not result.pop("directed_four")
    assert result == qec.estimate_surgery_stratified(plan, certify_triples=True, **opts)
    with pytest.raises(ValueError, match="direct_four"):
        qec.estimate_surgery_stratified(plan, direct_four=1, **opts)


def test_eight_partition_matches_all_paths_and_parallel_mechanisms() -> None:
    from flagquantum.qec._surgery.eight import _transitions
    from flagquantum.qec._surgery.four import _Four, _successors
    from flagquantum.qec._surgery.paths import _END, _START

    # The middle rung works in either orientation. The upper and lower
    # rungs can also be skipped by a subset while still linking its edges.
    edges = [
        (0, _START),
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 4),
        (3, 4),
        (3, 5),
        (4, 6),
        (5, 6),
        (5, 7),
        (6, 7),
        (7, 8),
        (8, _END),
    ]
    assert _transitions(edges + [(0, 9)]) is None
    assert _transitions([e for k, e in enumerate(edges) if k not in (3, 6, 9)]) is None
    paths: dict[int, list[set[int]]] = {7: [], 8: []}

    def visit(node: int, seen: set[int], used: set[int]) -> None:
        if node == _END:
            paths[len(used)].append(used)
        elif len(used) < 8:
            for k, (u, v) in enumerate(edges):
                if node in (u, v):
                    nxt = v if node == u else u
                    if nxt not in seen:
                        visit(nxt, seen | {nxt}, used | {k})

    visit(_START, {_START}, set())
    assert len(paths[7]) == 2 and len(paths[8]) == 6
    ids = np.array([*range(len(edges)), 0, 6, 6, -1])
    odds = np.arange(1, len(ids) + 1, dtype=float)
    order = _successors(edges)
    assert order is not None
    law = _Four(edges, ids, odds, [dict(left=0, stop=9, right=9)], order, True)
    assert law.eight is not None
    mass = np.zeros(4)
    labels = {}
    inclusion = np.zeros(len(ids))
    for selected in itertools.combinations(range(len(ids)), 4):
        projected = set(ids[list(selected)])
        weight = math.prod(odds[i] for i in selected)
        if -1 in projected or len(projected) < 4:
            group = 2
        elif any(projected <= path for path in paths[7]):
            group = 0
        elif any(projected <= path for path in paths[8]):
            group = 3
            inclusion[list(selected)] += weight
        else:
            group = 1
        labels[selected] = group
        mass[group] += weight
    np.testing.assert_allclose(law.shares, mass / mass.sum())
    subsets = np.array([s for s, g in labels.items() if g != 2])
    np.testing.assert_array_equal(
        law.eight.contains(ids[subsets[:, ::-1]]),
        [labels[tuple(s)] == 3 for s in subsets],
    )
    rng = np.random.default_rng(13)
    for draw, group in ((law.other, 1), (law.eight.draw, 3)):
        samples = draw(30000, rng)
        assert all(labels[tuple(row)] == group for row in np.sort(samples, axis=1))
    np.testing.assert_allclose(
        np.bincount(samples.ravel(), minlength=len(ids)) / len(samples),
        inclusion / mass[3],
        atol=0.015,
    )


def test_split_eight_budget_bounds_and_decoder_ties() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)

    def run(target: str, n: int, split: bool = True):
        return qec.estimate_surgery_stratified(
            plan,
            expected=target,
            noise=1e-6,
            shots_by_order=(1, 2, 3, 4, n, 16),
            batch_shots=127,
            direct_four=True,
            split_eight=split,
        )

    result = run("0", 4096)
    assert result["split_eight"] and result["directed_four"]
    assert result["stratum_confidence"] == pytest.approx(1 - 0.05 / 3)
    fourth = result["strata"][4]
    groups = fourth["subgroups"]
    assert [g["shots"] for g in groups] == [0, 3968, 0, 128]
    assert groups[-1]["name"] == "length_eight"
    assert groups[-1]["share"] == pytest.approx(8.7065627121e-6, rel=1e-8)
    assert 0 < groups[-1]["failures"] < 128
    assert fourth["failures"] == sum(g["failures"] for g in groups)
    for key in ("mass", "lower", "upper", "contribution"):
        assert math.isclose(sum(g[key] for g in groups), fourth[key], rel_tol=1e-12)
    opposite = run("1", 4096)["strata"][4]
    assert opposite["failures"] + fourth["failures"] == 4096
    assert opposite["conditional_rate"] + fourth["conditional_rate"] == pytest.approx(1)
    tiny = run("0", 1)
    assert not tiny.pop("split_eight") and tiny == run("0", 1, False)
    assert [g["shots"] for g in run("0", 2)["strata"][4]["subgroups"]] == [0, 1, 0, 1]
    with pytest.raises(ValueError, match="split_eight"):
        qec.estimate_surgery_stratified(
            plan, expected="0", noise=1e-6, shots_by_order=(1,), split_eight=1
        )


def test_cost_support_mass_matches_weighted_enumeration() -> None:
    from flagquantum.qec._surgery.four_bound import _support_mass

    first = np.array([1, 0, 0, 2, 3, 7, 5, 5, 6, 8, 9, 10])
    weights = np.arange(1, len(first) + 1, dtype=float)
    windows = [dict(left=0, stop=4, right=8), dict(left=4, stop=11, right=11)]
    pairs = np.random.default_rng(1).random((len(first), len(first))) < 0.32
    pairs |= pairs.T
    total = 0.0
    for subset in itertools.combinations(range(len(first)), 4):
        a, b, c, d = sorted(subset, key=lambda k: (first[k], k))
        if first[a] < 4 and first[d] >= 8:
            continue
        if first[a] == first[b] or (pairs[a, b] and pairs[b, c] and pairs[c, d]):
            total += math.prod(weights[i] for i in subset)
    assert _support_mass(first, weights, windows, pairs) == total


def test_cost_support_covers_escaping_paths_and_cancellations() -> None:
    from flagquantum.qec._surgery.eight import _Eight, _transitions
    from flagquantum.qec._surgery.four_bound import _Support
    from flagquantum.qec._surgery.paths import _END, _START

    # Eight columns, each a shortest logical path. The first row
    # joins their physical ports and can reach the cut at detector 42.
    edges = []
    for i in range(8):
        edges.append((6 * i, _START))
        edges.extend((6 * i + j, 6 * i + j + 1) for j in range(5))
        edges.append((6 * i + 5, _END))
    edges.extend((6 * i, 6 * i + 6) for i in range(7))
    transitions = _transitions(edges)
    assert transitions is not None
    law = _Eight(transitions, np.arange(len(edges)), np.ones(len(edges)))
    w = dict(left=0, stop=6, right=42, gap=7)
    support = _Support(edges, [w], law)
    temporal = np.array(list(itertools.combinations([0, *range(56, 63)], 4)))
    assert support.contains(temporal[:, ::-1]).all()
    assert not _Support(edges, [], law).contains(temporal).all()
    assert support.contains(np.array([[0, 56, 25, 39]])).all()
    assert not support.contains(np.array([[0, 14, 28, 42]])).any()


def test_bound_four_accounting_reference_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.qec._surgery import four

    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(noise=1e-6, shots_by_order=(1, 2, 3, 4, 1024, 16), batch_shots=127)
    base = qec.estimate_surgery_stratified(plan, expected="0", split_eight=True, **opts)
    result = qec.estimate_surgery_stratified(
        plan, expected="0", bound_four=True, **opts
    )
    assert result["bound_four"] and result["split_eight"]
    assert result["total_shots"] == base["total_shots"]
    assert result["strata"][5] == base["strata"][5]
    row = result["strata"][4]
    assert len(row["cost_margins"]) == 4 and min(row["cost_margins"]) > 1
    groups = row["subgroups"]
    assert [g["shots"] for g in groups] == [0, 768, 0, 256]
    assert groups[1]["share"] == pytest.approx(0.00511956494247, rel=1e-9)
    assert groups[2]["share"] > 0.99
    assert math.isclose(sum(g["share"] for g in groups), 1)
    assert row["upper"] < base["strata"][4]["upper"]
    opposite = qec.estimate_surgery_stratified(
        plan, expected="1", bound_four=True, **opts
    )["strata"][4]
    assert opposite["conditional_rate"] + row["conditional_rate"] == pytest.approx(1)
    assert opposite["failures"] + row["failures"] == 1024
    original = four._cost_bound

    def inconclusive(graph, edges, windows):
        return original(graph, edges, [dict(w, max_cost=100) for w in windows])

    # The patched proof must build a new partition and never publish it
    # to the cache used by the unmodified implementation.
    monkeypatch.setattr(preparation, "_preparations", _ByteCache())
    monkeypatch.setattr(four, "_cost_bound", inconclusive)
    fallback = qec.estimate_surgery_stratified(
        plan, expected="0", bound_four=True, **opts
    )
    assert not fallback.pop("bound_four") and fallback == base
    with pytest.raises(ValueError, match="bound_four"):
        qec.estimate_surgery_stratified(plan, expected="0", bound_four=1, **opts)


def test_bound_retains_observed_window_cut_failure() -> None:
    from flagquantum.qec._surgery.channel import _window
    from flagquantum.qec._surgery.four import _build_four, _projection
    from flagquantum.qec._surgery.four_bound import _pairs
    from flagquantum.qec._surgery.importance import _model
    from flagquantum.qec._surgery.probe import _Program
    from flagquantum.qec._surgery.triples import _certify

    program = _Program(_window(1, (("h", (0,)), ("h", (0,))), 7, 1e-6), 1e-6)
    model = _model(program)
    rates = np.array([op.args_copy()[0] for op in model if op.type == "error"])
    windows = _certify([(program, model)], len(rates), 9, 3)["lanes"][0]["windows"]
    projection = _projection(program.graph, model)
    assert projection is not None
    edges, _ = projection
    law = _build_four(program.graph, model, rates, windows, True, True)
    assert law is not None and law.eight is not None and law.support is not None
    # A recorded distance-seven failure at window 9, commit 3. It has
    # distinct first detectors and needs the temporal part of the cover.
    selected = [(280, 323), (323, 363), (459, 500), (500, 539)]
    ids = np.array([[edges.index(edge) for edge in selected]])
    logical = _pairs(edges, [], law.eight)
    assert not logical[ids[0, 1], ids[0, 2]]
    assert law.support.contains(ids).all()
    refined = _build_four(program.graph, model, rates, windows, True, True, True)
    assert refined is not None and refined.support is not None
    assert refined.support.contains(ids).all()
    pair = _build_four(program.graph, model, rates, windows, True, True, "pair")
    assert pair is not None and pair.support is not None
    assert pair.shares[1] < refined.shares[1]
    assert pair.support.contains(ids).all()


def test_five_exhaustive_partition_and_conditional_draws() -> None:
    from flagquantum.qec._surgery.five import _Five
    from flagquantum.qec._surgery.four import _Four, _successors
    from flagquantum.qec._surgery.paths import _END, _START

    # Either orientation of the middle edge is legal. Completions can
    # share five selected edges, with parallel and invisible mechanisms.
    edges = [
        (0, _START),
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, _END),
    ]
    shared = {0, 6, 7, 8, 9}
    short = [shared | {1, 4}, shared | {2, 5}]
    long = [shared | {1, 3, 5}, shared | {2, 3, 4}]
    ids = np.array([*range(len(edges)), 0, 3, 3, -1, -1])
    odds = np.arange(1, len(ids) + 1, dtype=float)
    order = _successors(edges)
    assert order is not None
    four = _Four(edges, ids, odds, [dict(left=0, stop=7, right=7)], order, True)
    assert four.eight is not None
    mass = np.zeros(3)
    inclusion = np.zeros(len(ids))
    labels = {}
    for selected in itertools.combinations(range(len(ids)), 5):
        projected = ids[list(selected)]
        odd = {
            int(x) for x in projected if x >= 0 and np.count_nonzero(projected == x) % 2
        }
        if len(odd) <= 3:
            group = 2
        elif any(odd <= path for path in short) or (
            len(odd) == 5 and any(odd <= path for path in long)
        ):
            group = 0
        else:
            group = 1
        labels[selected] = group
        weight = math.prod(odds[i] for i in selected)
        mass[group] += weight
        if group == 1:
            inclusion[list(selected)] += weight
    law = _Five(four, four.eight, odds, float(mass.sum()))
    np.testing.assert_allclose(law.shares, mass / mass.sum(), rtol=1e-12)
    assert (law.mix > 0).all()
    samples = law.other(30000, np.random.default_rng(57))
    assert all(labels[tuple(row)] == 1 for row in np.sort(samples, axis=1))
    np.testing.assert_allclose(
        np.bincount(samples.ravel(), minlength=len(ids)) / len(samples),
        inclusion / mass[1],
        atol=0.015,
    )


def test_direct_five_preserves_other_orders_and_reference() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(noise=1e-6, shots_by_order=(1, 2, 3, 4, 64, 513, 16), batch_shots=127)
    base = qec.estimate_surgery_stratified(plan, expected="0", bound_four=True, **opts)
    result = qec.estimate_surgery_stratified(
        plan, expected="0", direct_five=True, **opts
    )
    assert result["directed_five"] and result["bound_four"]
    assert result["total_shots"] == base["total_shots"]
    assert result["stratum_confidence"] == base["stratum_confidence"]
    for k in (0, 1, 2, 3, 4, 6):
        assert result["strata"][k] == base["strata"][k]
    fifth = result["strata"][5]
    groups = fifth["subgroups"]
    assert [g["shots"] for g in groups] == [0, 513, 0]
    assert [g["exact"] for g in groups] == [True, False, True]
    assert groups[0]["conditional_rate"] == 1 and groups[2]["conditional_rate"] == 0
    assert groups[1]["share"] == pytest.approx(0.13199182582)
    for key in ("mass", "contribution", "lower", "upper"):
        assert math.isclose(sum(g[key] for g in groups), fifth[key], rel_tol=1e-12)
    opposite = qec.estimate_surgery_stratified(
        plan, expected="1", direct_five=True, **opts
    )["strata"][5]
    assert fifth["conditional_rate"] + opposite["conditional_rate"] == pytest.approx(1)
    assert fifth["failures"] + opposite["failures"] == 513


def test_direct_five_fallback_and_validation() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0))
    opts = dict(expected="0", noise=1e-6, shots_by_order=(1, 2, 3, 4, 5, 6))
    result = qec.estimate_surgery_stratified(plan, direct_five=True, **opts)
    assert not result.pop("directed_five")
    assert result == qec.estimate_surgery_stratified(plan, bound_four=True, **opts)
    with pytest.raises(ValueError, match="direct_five"):
        qec.estimate_surgery_stratified(plan, direct_five=1, **opts)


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
    from flagquantum.qec._surgery.allocation import _allocate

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
    from flagquantum.qec._surgery.sequential import (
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

    from flagquantum.qec._surgery.sequential import _sequence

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
    from flagquantum.qec._surgery.sequential import _tilt_grid, _tilted_sequence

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

    from flagquantum.qec._surgery.sequential import _tilt_grid, _tilted_sequence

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


@pytest.mark.parametrize("paired,direct", [(False, False), (True, False), (True, True)])
def test_anchor_weight_silent_syndromes_and_conditional_sampling(
    paired: bool, direct: bool
) -> None:
    from flagquantum.qec._surgery.eight import _Eight, _transitions
    from flagquantum.qec._surgery.four_anchor import _Anchor
    from flagquantum.qec._surgery.paths import _END, _START

    # Two logical paths, one sideways edge, parallel mechanisms and a
    # silent pair of starts that need not lie on a common logical path.
    edges = [(0, _START), (1, _START), (0, 1)]
    edges.extend((j, j + 2) for j in range(10))
    edges.extend([(10, _END), (11, _END)])
    ids = np.array([*range(len(edges)), 0, 1, 4, -1])
    odds = np.arange(1, len(ids) + 1, dtype=float)
    transitions = _transitions(edges)
    assert transitions is not None
    eight = _Eight(transitions, ids, odds)
    windows = [
        dict(left=0, stop=2, right=12, gap=None),
        dict(left=2, stop=12, right=12, gap=None),
    ]
    support = _Anchor(edges, windows, eight, paired=paired, direct=direct)
    assert (support.direct is not None) == direct
    joint = np.zeros((len(ids),) * 4)
    mass = 0.0
    inclusion = np.zeros(len(ids))
    silent_only = 0
    # The two straight routes can switch lanes only at the first detector.
    routes = [
        {start, *range(3 + lane, 13, 2), 13 + lane} | ({2} if start != lane else set())
        for start in (0, 1)
        for lane in (0, 1)
    ]
    for selected in itertools.combinations(range(len(ids) - 1), 4):
        projected = ids[list(selected)]
        if len(set(projected)) != 4:
            continue
        a, b, c, d = sorted(projected, key=lambda i: (edges[i][0], i))
        stop = 2 if edges[a][0] < 2 else 12
        committed = [v for i in projected for v in edges[i] if 0 <= v < stop]
        silent = all(committed.count(v) % 2 == 0 for v in committed)
        path = eight.terminal(projected[None, :])[0] >= 0
        keep = support.contains(projected[None, ::-1])[0]
        if paired:
            linked = all(
                any({x, y} <= route for route in routes)
                for x, y in ((a, b), (a, c), (a, d), (b, c), (b, d))
            )
            ends = [v for i in (a, b) for v in edges[i][1:] if 0 <= v < stop]
            possible = edges[a][0] == edges[b][0] and (
                edges[c][0] == edges[d][0]
                or min(ends, default=stop) == min(edges[c][0], stop)
            )
            assert keep == (linked or possible)
        if silent or path:
            assert keep
        if silent and not path:
            silent_only += 1
        if keep:
            weight = math.prod(odds[i] for i in selected)
            mass += weight
            inclusion[list(selected)] += weight
            joint[selected] = weight
    assert silent_only > 0 and support.weight == pytest.approx(mass, rel=1e-13)
    samples = support.propose(100000, np.random.default_rng(319))
    if direct:
        assert len(samples) == 100000
        counts = np.zeros_like(joint)
        np.add.at(counts, tuple(np.sort(samples, axis=1).T), 1)
        expected = joint * len(samples) / mass
        assert not counts[expected == 0].any()
        assert np.all(np.abs(counts - expected) <= 7 * np.sqrt(expected) + 6)
    assert len(samples) > 10000
    assert support.contains(ids[samples]).all()
    assert (np.diff(np.sort(ids[samples], axis=1), axis=1) > 0).all()
    np.testing.assert_allclose(
        np.bincount(samples.ravel(), minlength=len(ids)) / len(samples),
        inclusion / mass,
        atol=0.012,
    )


@pytest.mark.parametrize("paired", [False, True])
def test_anchor_retains_paths_from_earlier_correction_windows(paired: bool) -> None:
    from flagquantum.qec._surgery.eight import _Eight, _transitions
    from flagquantum.qec._surgery.four_anchor import _Anchor
    from flagquantum.qec._surgery.paths import _END, _START

    edges = []
    for i in range(8):
        edges.append((6 * i, _START))
        edges.extend((6 * i + j, 6 * i + j + 1) for j in range(5))
        edges.append((6 * i + 5, _END))
    edges.extend((6 * i, 6 * i + 6) for i in range(7))
    transitions = _transitions(edges)
    assert transitions is not None
    eight = _Eight(transitions, np.arange(len(edges)), np.ones(len(edges)))
    windows = [
        dict(left=0, stop=6, right=42, gap=7),
        dict(left=6, stop=48, right=48, gap=None),
    ]
    support = _Anchor(edges, windows, eight, paired=paired)
    temporal = np.array(list(itertools.combinations([0, *range(56, 63)], 4)))
    assert support.contains(temporal).all()
    assert (
        not _Anchor(edges, windows[1:], eight, paired=paired)
        .contains(np.array([[57, 58, 59, 60]]))
        .any()
    )
    # Edge 56 ends outside the commit. Edge 1 leaves an odd detector
    # inside the commit, which neither of the late edges can cancel.
    assert support.contains(np.array([[0, 56, 25, 39]])).all()
    assert not support.contains(np.array([[0, 1, 25, 39]])).any()


def test_refine_four_mass_budget_and_fallback() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 2, 3, 4, 1024, 64),
        direct_five=True,
    )
    old = qec.estimate_surgery_stratified(plan, **opts)
    refined = qec.estimate_surgery_stratified(plan, refine_four=True, **opts)
    assert refined["refine_four"] and refined["directed_five"]
    assert refined["total_shots"] == old["total_shots"]
    for order in (4, 5):
        groups = refined["strata"][order]["subgroups"]
        base = old["strata"][order]["subgroups"]
        assert math.isclose(sum(g["share"] for g in groups), 1)
        assert groups[0] == base[0]
        assert groups[1]["share"] < base[1]["share"]
        assert groups[2]["share"] > base[2]["share"]
    assert refined["strata"][4]["subgroups"][3] == old["strata"][4]["subgroups"][3]
    assert refined["strata"][4]["subgroups"][1]["share"] == pytest.approx(
        0.000775697903, rel=1e-8
    )
    fallback = qec.estimate_surgery_stratified(plan, refine_four=True, window=6, **opts)
    assert not fallback.pop("refine_four")
    assert fallback == qec.estimate_surgery_stratified(plan, window=6, **opts)
    with pytest.raises(ValueError, match="refine_four must be boolean"):
        qec.estimate_surgery_stratified(plan, refine_four=1, **opts)


def test_paired_four_partition_and_checkpoint(tmp_path: Path) -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 2, 3, 4, 1024, 64),
        direct_five=True,
        target_width=1e-22,
        tilted="multiscale",
    )
    baseline = qec.estimate_surgery_stratified(plan, refine_four=True, **opts)
    path = tmp_path / "pair.json"
    result = qec.estimate_surgery_stratified(
        plan, refine_four="pair", checkpoint=path, **opts
    )
    assert result["paired_four"] and result["refine_four"] and result["directed_five"]
    assert result["total_shots"] == baseline["total_shots"]
    for order in (4, 5):
        groups = result["strata"][order]["subgroups"]
        old = baseline["strata"][order]["subgroups"]
        assert sum(g["share"] for g in groups) == pytest.approx(1)
        assert groups[0]["share"] == old[0]["share"]
        assert groups[1]["share"] < old[1]["share"]
        assert groups[2]["share"] > old[2]["share"]
    assert result["strata"][4]["subgroups"][1]["share"] == pytest.approx(
        0.00016095984218, rel=1e-8
    )
    assert (
        result["strata"][4]["subgroups"][3]["share"]
        == baseline["strata"][4]["subgroups"][3]["share"]
    )
    with pytest.raises(ValueError, match="incompatible configuration"):
        qec.estimate_surgery_stratified(plan, refine_four=True, checkpoint=path, **opts)
    resumed = qec.estimate_surgery_stratified(
        plan, refine_four="pair", checkpoint=path, extra_shots=128, **opts
    )
    assert resumed["stages"][:-1] == result["stages"]
    assert resumed["total_shots"] == result["total_shots"] + 128
    fallback = qec.estimate_surgery_stratified(
        plan, refine_four="pair", window=6, **opts
    )
    assert not fallback.pop("paired_four")
    assert fallback == qec.estimate_surgery_stratified(
        plan, refine_four=True, window=6, **opts
    )
    with pytest.raises(ValueError, match="refine_four must"):
        qec.estimate_surgery_stratified(plan, refine_four="invalid", **opts)


def test_conditional_four_checkpoint_and_bounded_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.qec._surgery import four_anchor, four_direct

    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 2, 3, 4, 512, 64),
        direct_five=True,
        target_width=1e-22,
        tilted="multiscale",
    )
    estimate = qec.estimate_surgery_stratified
    path = tmp_path / "direct.json"
    result = estimate(plan, refine_four="direct", checkpoint=path, **opts)
    assert result["conditional_four"] and result["paired_four"]
    baseline = estimate(plan, refine_four="pair", **opts)
    for order in (4, 5):
        actual = result["strata"][order]["subgroups"]
        old = baseline["strata"][order]["subgroups"]
        assert [g["share"] for g in actual] == [g["share"] for g in old]
    assert result["total_shots"] == baseline["total_shots"]
    with pytest.raises(ValueError, match="incompatible configuration"):
        estimate(plan, refine_four="pair", checkpoint=path, **opts)
    more = estimate(
        plan, refine_four="direct", checkpoint=path, extra_shots=256, **opts
    )
    assert more["stages"][:-1] == result["stages"]
    assert more["total_shots"] == result["total_shots"] + 256
    assert estimate(plan, refine_four="direct", checkpoint=path, **opts) == more
    # Force each index cap separately. Reverting to rejection sampling
    # preserves the paired distribution but changes the random stream.
    for module in (four_direct, four_anchor):
        with monkeypatch.context() as patch:
            patch.setattr(preparation, "_preparations", _ByteCache())
            patch.setattr(module, "_LIMIT", 1)
            fallback = estimate(plan, refine_four="direct", **opts)
            assert not fallback.pop("conditional_four")
            assert fallback == baseline
            with pytest.raises(ValueError, match="incompatible configuration"):
                estimate(plan, refine_four="direct", checkpoint=path, **opts)


def test_eight_cost_proof_retains_ties_escapes_and_silent_starts() -> None:
    from flagquantum.qec._surgery.eight_bound import _Proof
    from flagquantum.qec._surgery.paths import _END, _START

    # Parallel seven-step chains with a sideways connector at level three.
    edges = []
    for base in (0, 6):
        edges.append((base, _START))
        edges.extend((base + i, base + i + 1) for i in range(5))
        edges.append((base + 5, _END))
    edges.append((2, 8))
    selected = np.array([[0, 2, 14, 12]])
    escape = np.zeros((15, 15), dtype=bool)
    w = np.ones(15)
    assert not _Proof(edges, w, w, escape).corrected(selected)[0]
    w[selected] = 0.9
    assert _Proof(edges, w, w, escape).corrected(selected)[0]
    assert not _Proof(edges, w, np.ones(15), escape).corrected(selected)[0]
    assert not _Proof(edges, w, w, ~escape).corrected(selected)[0]
    silent = np.array([[0, 1, 14, 12]])
    w = np.ones(15)
    w[silent] = 0.9
    assert not _Proof(edges, w, w, escape).corrected(silent)[0]


def test_eight_weighted_residual_and_enumeration_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.qec._surgery import eight_bound
    from flagquantum.qec._surgery.eight import _Eight, _transitions
    from flagquantum.qec._surgery.paths import _END, _START

    edges = [
        (0, _START),
        (0, 1),
        (0, 2),
        (1, 2),
        (1, 3),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, _END),
    ]
    transitions = _transitions(edges)
    assert transitions is not None
    ids = np.array([*range(len(edges)), 0, 3, 3, -1])
    odds = np.arange(1, len(ids) + 1, dtype=float)
    eight = _Eight(transitions, ids, odds)
    words = np.concatenate(list(eight_bound._words(eight)))
    expected = np.array(list(itertools.combinations(range(len(edges)), 4)))
    expected = expected[eight.contains(expected)]
    assert len(words) == len(expected)
    assert set(map(tuple, np.sort(words, axis=1))) == set(map(tuple, expected))

    cost = np.ones(len(edges))
    monkeypatch.setattr(eight_bound, "_costs", lambda *_: (cost, cost))
    fraction = eight_bound._certify_eight(None, edges, [], eight)
    assert 0 < fraction < 1
    inclusion = np.zeros(len(ids))
    mass = 0.0
    # Both orientations of the sideways edge form a triangle with
    # either adjacent layer. The remaining four-on-four ties need replay.
    allowed = set()
    for subset in itertools.combinations(range(len(ids) - 1), 4):
        projected = ids[list(subset)]
        if len(set(projected)) < 4 or not eight.contains(projected[None, :])[0]:
            continue
        if 3 in projected and set(projected).intersection((1, 2, 4, 5)):
            continue
        weight = math.prod(odds[i] for i in subset)
        allowed.add(subset)
        mass += weight
        inclusion[list(subset)] += weight
    assert fraction * eight.weight == pytest.approx(mass, rel=1e-12)
    samples = eight.draw(30000, np.random.default_rng(193))
    assert all(tuple(row) in allowed for row in np.sort(samples, axis=1))
    np.testing.assert_allclose(
        np.bincount(samples.ravel(), minlength=len(ids)) / len(samples),
        inclusion / mass,
        atol=0.012,
    )
    monkeypatch.setattr(eight_bound, "_LIMIT", len(words) - 1)
    assert not list(eight_bound._words(eight))


def test_bound_eight_transfers_only_proven_mass_and_preserves_replays() -> None:
    plan = _plan(fq.Circuit(1).h(0).h(0), 7)
    opts = dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 2, 3, 4, 1024, 64),
        direct_five=True,
        refine_four=True,
    )
    base = qec.estimate_surgery_stratified(plan, **opts)
    improved = qec.estimate_surgery_stratified(plan, bound_eight=True, **opts)
    assert improved["bound_eight"] and improved["directed_five"]
    before = qec.surgery_cache_info()["eight_proofs"]
    repeated = qec.estimate_surgery_stratified(plan, bound_eight=True, **opts)
    assert repeated == improved
    assert qec.surgery_cache_info()["eight_proofs"]["hits"] == before["hits"] + 1
    assert improved["total_shots"] == base["total_shots"]
    for k in (4, 5):
        old = base["strata"][k]["subgroups"]
        new = improved["strata"][k]["subgroups"]
        assert new[0] == old[0]
        assert new[2]["share"] > old[2]["share"]
        assert math.isclose(sum(r["share"] for r in new), 1)
        if k == 4:
            assert old[1] == new[1]
            assert new[3]["share"] / old[3]["share"] == pytest.approx(
                0.264063758, rel=1e-6
            )
        else:
            assert new[1]["share"] < old[1]["share"]
    fallback = qec.estimate_surgery_stratified(plan, bound_eight=True, window=6, **opts)
    assert not fallback.pop("bound_eight")
    assert fallback == qec.estimate_surgery_stratified(plan, window=6, **opts)
    with pytest.raises(ValueError, match="bound_eight must be boolean"):
        qec.estimate_surgery_stratified(plan, bound_eight=1, **opts)


def test_eight_expansion_preserves_order_across_block_boundary() -> None:
    from flagquantum.qec._surgery.eight import _Eight
    from flagquantum.qec._surgery.eight_bound import _cdf, _products, _words

    # Each of four positions accepts 17 distinct edges. The last block
    # boundary splits the children of a single three-edge prefix.
    table = np.full((6, 68), -1, dtype=np.int64)
    for i in range(4):
        table[i, 17 * i : 17 * (i + 1)] = i + 1
    ids = np.arange(68)
    odds = np.random.default_rng(2041).uniform(0.01, 1, len(ids))
    eight = _Eight((table, ids, 4), ids, odds)
    blocks = list(_words(eight))
    assert [len(block) for block in blocks] == [65536, 17**4 - 65536]
    expected = np.array(list(itertools.product(*np.split(ids, 4))))
    np.testing.assert_array_equal(np.concatenate(blocks), expected)
    mass = odds[expected].prod(axis=1)
    np.testing.assert_array_equal(
        np.concatenate([_products(odds, block) for block in blocks]), mass
    )
    np.testing.assert_array_equal(
        _cdf(eight, expected.astype(np.uint16)), mass.cumsum()
    )


def test_eight_unique_earliest_detector_for_every_tie_pattern() -> None:
    from flagquantum.qec._surgery.eight_bound import _Proof
    from flagquantum.qec._surgery.paths import _END, _START

    edges = [(0, _START), *((i, i + 1) for i in range(5)), (5, _END)]
    costs = np.ones(len(edges))
    escape = np.zeros((len(edges), len(edges)), dtype=bool)
    proof = _Proof(edges, costs, costs, escape)
    # Isolate the unique-minimum check from the cost and triangle tests.
    proof.distance.fill(10)
    words = np.array(list(itertools.product(range(1, 5), repeat=4)))
    expected = [list(row).count(min(row)) == 1 for row in words]
    np.testing.assert_array_equal(proof.corrected(words), expected)
