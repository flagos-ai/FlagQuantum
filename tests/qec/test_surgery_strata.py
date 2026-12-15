"""Whole-trajectory fixed-count strata and simultaneous probability bounds."""

import itertools
import json
import math

import numpy as np
import pytest

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery import strata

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


def test_exact_enumeration_uses_unequal_pattern_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def model(program):
        last = program.graph.num_detectors - 1
        return stim.DetectorErrorModel(
            f"error(0.1) L1\nerror(0.3) L0\ndetector D{last}"
        )

    monkeypatch.setattr(strata, "_model", model)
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

    monkeypatch.setattr(strata, "_model", model)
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

    monkeypatch.setattr(strata, "_model", model)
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
