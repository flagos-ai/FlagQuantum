"""Fault-count refinement and coverage checks."""

import itertools
import math
from pathlib import Path

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.cache import preparation
from flagquantum.qec._surgery.cache.byte_cache import _ByteCache
from tests.qec._surgery_plan import _plan

pytestmark = pytest.mark.unit

stim = pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


@pytest.mark.parametrize("paired,direct", [(False, False), (True, False), (True, True)])
def test_anchor_weight_silent_syndromes_and_conditional_sampling(
    paired: bool, direct: bool
) -> None:
    from flagquantum.qec._surgery.certification.eight_edge import _Eight, _transitions
    from flagquantum.qec._surgery.certification.four_anchor import _Anchor
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
    from flagquantum.qec._surgery.certification.eight_edge import _Eight, _transitions
    from flagquantum.qec._surgery.certification.four_anchor import _Anchor
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
    from flagquantum.qec._surgery.certification import four_anchor, four_direct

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
    from flagquantum.qec._surgery.certification.eight_bound import _Proof
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
    from flagquantum.qec._surgery.certification import eight_bound
    from flagquantum.qec._surgery.certification.eight_edge import _Eight, _transitions
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
    from flagquantum.qec._surgery.certification.eight_bound import (
        _cdf,
        _products,
        _words,
    )
    from flagquantum.qec._surgery.certification.eight_edge import _Eight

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
    from flagquantum.qec._surgery.certification.eight_bound import _Proof
    from flagquantum.qec._surgery.sampling.paths import _END, _START

    edges = [(0, _START), *((i, i + 1) for i in range(5)), (5, _END)]
    costs = np.ones(len(edges))
    escape = np.zeros((len(edges), len(edges)), dtype=bool)
    proof = _Proof(edges, costs, costs, escape)
    # Isolate the unique-minimum check from the cost and triangle tests.
    proof.distance.fill(10)
    words = np.array(list(itertools.product(range(1, 5), repeat=4)))
    expected = [list(row).count(min(row)) == 1 for row in words]
    np.testing.assert_array_equal(proof.corrected(words), expected)
