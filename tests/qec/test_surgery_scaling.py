"""Distance decisions must account for sampling uncertainty and physical space."""

import json

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.experimental.qec import (
    run_surgery_vm,
    select_surgery_distance,
    validate_surgery_execution,
)
from flagquantum.qec._surgery.planning import selection as scaling

pytestmark = pytest.mark.unit


def _choose(**options):
    params = dict(
        expected="00", target_error=0.01, physical_qubit_budget=1000000, shots=1000
    )
    params.update(options)
    return select_surgery_distance(fq.Circuit(2).h(0).cx(0, 1).cx(0, 1).h(0), **params)


def _mock(monkeypatch, failures):
    def run(plan, *, shots, **options):
        lost = failures[plan["distance"]]
        return dict(
            shots=shots,
            sample_counts={"00": shots - lost, "11": lost},
            one_probabilities=[lost / shots] * 2,
            counts={},
            peak_bond=0,
        )

    monkeypatch.setattr(scaling, "run_surgery_vm", run)


def test_grid_intervals():
    lo, hi = scaling._interval(0, 1000, 3)
    assert lo == 0
    assert hi == pytest.approx(1 - (0.05 / 6) ** 0.001)
    assert hi > scaling._interval(0, 1000, 1)[1] > 0
    assert scaling._interval(1000, 1000, 3) == pytest.approx((1 - hi, 1))
    assert scaling._interval(50, 100, 3)[0] < 0.5 < scaling._interval(50, 100, 3)[1]


def test_select_lowest_cost_and_return_valid_plan(monkeypatch):
    _mock(monkeypatch, {3: 100, 5: 1, 7: 0})
    result = _choose(distances=(7, 5, 3, 5))
    assert result["selected_distance"] == 5
    assert [r["status"] for r in result["candidates"]] == [
        "over_target",
        "eligible",
        "eligible",
    ]
    assert [r["change"] for r in result["comparisons"]] == ["decrease", "unresolved"]
    assert (
        validate_surgery_execution(json.loads(json.dumps(result["plan"])))["gates"] == 4
    )


def test_nonmonotone_and_inconclusive(monkeypatch):
    _mock(monkeypatch, {3: 8, 5: 250, 7: 7})
    result = _choose()
    assert result["status"] == "no_distance_confirmed"
    assert result["plan"] is None
    assert result["comparisons"][0]["change"] == "increase"
    assert result["candidates"][0]["status"] == "inconclusive"
    assert result["candidates"][0]["failure_rate"] < 0.01


def test_budget_skips_unaffordable_runs(monkeypatch):
    _mock(monkeypatch, {3: 0})
    limited = _choose(physical_qubit_budget=342, shots=16)
    assert limited["candidates"][0]["status"] == "inconclusive"
    assert all(
        r["status"] == "over_budget" and "shots" not in r
        for r in limited["candidates"][1:]
    )
    assert _choose(physical_qubit_budget=1)["status"] == "insufficient_budget"


def test_mask_and_replay():
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    r = select_surgery_distance(
        fq.Circuit(2).h(0).x(1),
        expected="*1",
        noise=0,
        target_error=0.05,
        physical_qubit_budget=10000,
        shots=128,
    )
    assert r["selected_distance"] == 3
    assert all(
        row["mean_bit_error"] == 0 and row["failures"] == 0 for row in r["candidates"]
    )
    replay = run_surgery_vm(
        r["plan"], mode="hybrid", noise=0, shots=128, seed=r["candidates"][0]["seed"]
    )
    assert all(bits[1] == "1" for bits in replay["sample_counts"])


@pytest.mark.parametrize(
    "options",
    [
        dict(expected="**"),
        dict(expected="0"),
        dict(expected="0?"),
        dict(distances=()),
        dict(distances=(4,)),
        dict(target_error=1),
        dict(noise=-0.1),
        dict(shots=True),
        dict(workers=0),
        dict(parallelism=0),
        dict(window=3),
        dict(seed=-1),
        dict(physical_qubit_budget=-1),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        _choose(**options)


def test_grid_order_and_budget_preserve_candidate_seeds(monkeypatch):
    _mock(monkeypatch, {3: 0, 5: 0, 7: 0})
    full = _choose(seed=731, distances=(7, 3, 5, 3))
    limited = _choose(seed=731, physical_qubit_budget=342)
    assert full["selected_distance"] == 3
    assert [row["distance"] for row in full["candidates"]] == [3, 5, 7]
    seeds = [row["seed"] for row in full["candidates"]]
    assert len(set(seeds)) == 3
    assert [row["seed"] for row in limited["candidates"]] == seeds
    assert limited["candidates"][0] == full["candidates"][0]
