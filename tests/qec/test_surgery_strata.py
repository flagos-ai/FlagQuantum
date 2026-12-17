"""Fault-count strata and coverage checks."""

import itertools
import json
import math
import sys

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.estimation import strata
from flagquantum.qec._surgery.estimation.orders import _pair_indices, _pair_starts
from tests.qec._surgery_plan import _plan

pytestmark = pytest.mark.unit

# Patch model construction where the lane replay looks it up.
_lane_module = sys.modules[strata._Layout.__module__]
stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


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
        starts = _pair_starts(n)
        expected = list(itertools.combinations(range(n), 2))
        assert starts[-1] == len(expected)
        for start in range(0, len(expected), 17):
            block = expected[start : start + 17]
            np.testing.assert_array_equal(
                _pair_indices(starts, start, len(block)), block
            )
    n = 100000
    starts = _pair_starts(n)
    np.testing.assert_array_equal(
        _pair_indices(starts, math.comb(n, 2) - 1, 1), [[n - 2, n - 1]]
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
    from flagquantum.qec._surgery.certification.triples import _groups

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
    from flagquantum.qec._surgery.certification.triples import _certify, _project
    from flagquantum.qec._surgery.decoding.probe import _Program
    from flagquantum.qec._surgery.decoding.stream import _Stream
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


def test_direct_six_matches_explicit_lower_order_options() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    plan = _plan(fq.Circuit(1).h(0).h(0), d=11)
    settings = dict(
        expected="0",
        noise=1e-8,
        shots_by_order=(1, 16, 32, 32, 128, 128, 128),
        matching_backend="native",
        window=100,
        commit=1,
        seed=774,
        direct_six=True,
    )
    implicit = qec.estimate_surgery_stratified(plan, **settings)
    explicit = qec.estimate_surgery_stratified(
        plan,
        **settings,
        direct_five=True,
        bound_four=True,
        split_eight=True,
        direct_four=True,
        certify_triples=True,
    )
    assert implicit == explicit
