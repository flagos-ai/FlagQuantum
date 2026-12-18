"""Fault-count partitions and coverage checks."""

import itertools
import json
import math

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


def test_four_partition_matches_exhaustive_weighted_subsets() -> None:
    from flagquantum.qec._surgery.certification.fourth_order import _Four, _successors
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
    from flagquantum.qec._surgery.certification.eight_edge import _transitions
    from flagquantum.qec._surgery.certification.fourth_order import _Four, _successors
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
    from flagquantum.qec._surgery.certification.four_bound import _support_mass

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
    from flagquantum.qec._surgery.certification.eight_edge import _Eight, _transitions
    from flagquantum.qec._surgery.certification.four_bound import _Support
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
    from flagquantum.qec._surgery.certification import fourth_order as four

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
    from flagquantum.qec._surgery.certification.four_bound import _pairs
    from flagquantum.qec._surgery.certification.fourth_order import (
        _build_four,
        _projection,
    )
    from flagquantum.qec._surgery.certification.triples import _certify
    from flagquantum.qec._surgery.decoding.channel import _window
    from flagquantum.qec._surgery.decoding.probe import _Program
    from flagquantum.qec._surgery.sampling.importance import _model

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
    from flagquantum.qec._surgery.certification.fifth_order import _Five
    from flagquantum.qec._surgery.certification.fourth_order import _Four, _successors
    from flagquantum.qec._surgery.sampling.paths import _END, _START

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
