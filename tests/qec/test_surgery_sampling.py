"""Sequential output checks must account for every planned opportunity to stop."""

import json
import math
from typing import Any

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.planning import selection as scaling
from flagquantum.qec._surgery.sampling import adaptive as sampling

pytestmark = pytest.mark.unit


@pytest.fixture
def plan() -> dict:
    c = fq.Circuit(2).h(0).x(1)
    return qec.compile_surgery_execution(
        c,
        qec.optimize_surgery_resources(
            c,
            distances=(3,),
            parallelism=(2,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )


def _mock(monkeypatch: pytest.MonkeyPatch, divisor: int = 0) -> list[tuple[int, int]]:
    calls = []

    def run(plan: dict, *, shots: int, seed: int, **options: Any) -> dict:
        calls.append((shots, seed))
        lost = shots // divisor if divisor else 0
        return dict(
            shots=shots,
            sample_counts={"01": shots - lost, "10": lost},
            one_probabilities=[lost / shots, 1 - lost / shots],
            counts={},
        )

    monkeypatch.setattr(sampling, "run_surgery_vm", run)
    monkeypatch.setattr(scaling, "run_surgery_vm", run)
    return calls


def test_zero_errors_and_joint_checks(
    plan: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _mock(monkeypatch)
    r = qec.estimate_surgery_error(
        plan,
        expected="*1",
        batch_shots=100,
        max_shots=750,
        absolute_precision=0.02,
        confidence=0.99,
    )
    assert [p["shots"] for p in r["history"]] == [100, 200, 400]
    assert r["planned_checks"] == 4 and r["batches"] == len(calls) == 4
    assert r["failures"] == 0 and r["lower"] == 0
    assert r["upper"] == pytest.approx(1 - (0.01 / 8) ** (1 / 400))
    assert r["stop_reason"] == "precision" and r["radius"] <= 0.02
    assert r["history"][-2]["radius"] > 0.02


def test_short_batch_and_relative_zero(
    plan: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _mock(monkeypatch)
    opts = dict(expected="01", max_shots=23, batch_shots=5, relative_precision=1.0)
    result = qec.estimate_surgery_error(plan, **opts)
    assert result["stop_reason"] == "max_shots"
    assert result["upper"] > 0 and result["shots"] == 23
    assert [size for size, _ in calls] == [5, 5, 5, 5, 3]
    assert len(set(seed for _, seed in calls)) == 5
    assert qec.estimate_surgery_error(plan, **opts) == result
    assert calls[:5] == calls[5:]


def test_relative_precision_and_threshold(
    plan: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock(monkeypatch, 2)
    r = qec.estimate_surgery_error(
        plan,
        expected="01",
        batch_shots=128,
        max_shots=4096,
        absolute_precision=0.08,
        relative_precision=0.2,
    )
    assert r["stop_reason"] == "precision"
    assert r["radius"] <= min(0.08, 0.2 * r["lower"])
    assert r["failures"] * 2 == r["shots"] < 4096
    r = qec.estimate_surgery_error(plan, expected="01", target_error=0.1)
    assert r["stop_reason"] == "above_target" and r["lower"] > 0.1
    r = qec.estimate_surgery_error(plan, expected="01", target_error=0.9)
    assert r["stop_reason"] == "below_target" and r["upper"] <= 0.9


def test_aggregate_losses_and_elastic_cycles(
    plan: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = iter(
        [
            dict(
                shots=10,
                factory=dict(aborted_shots=2),
                controller=dict(timeout_shots=3),
                sample_counts={"01": 4, "10": 1},
                one_probabilities=[0.2, 0.8],
                cycle_histogram={"17": 5},
            ),
            dict(
                shots=10,
                factory=dict(aborted_shots=10),
                sample_counts={},
                one_probabilities=None,
                cycle_histogram={},
            ),
            dict(
                shots=5,
                sample_counts={"01": 5},
                one_probabilities=[0, 1],
                cycle_histogram={"21": 5},
            ),
        ]
    )
    monkeypatch.setattr(sampling, "run_surgery_vm", lambda *a, **kw: next(results))
    r = qec.estimate_surgery_error(
        plan, expected="01", batch_shots=10, max_shots=25, absolute_precision=1e-6
    )
    assert (r["output_errors"], r["aborted_shots"], r["timeout_shots"]) == (1, 12, 3)
    assert r["completed_shots"] == 10 and r["failure_rate"] == 16 / 25
    assert r["mean_bit_error"] == pytest.approx(0.1)
    assert r["mean_cycles"] == 19 and r["max_cycles"] == 21


def test_grid_corrects_all_candidates_and_looks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _mock(monkeypatch)
    r = qec.select_surgery_distance(
        fq.Circuit(2).h(0).x(1),
        expected="*1",
        target_error=0.04,
        distances=(3, 5, 3),
        physical_qubit_budget=1000000,
        batch_shots=100,
        shots=800,
    )
    assert r["selected_distance"] == 3 and r["total_shots"] == 400
    assert len(calls) == 4
    for c in r["candidates"]:
        assert c["shots"] == 200 and c["stop_reason"] == "below_target"
        assert c["upper"] == pytest.approx(1 - (0.05 / 16) ** (1 / 200))


def test_interval_coverage_at_all_stops() -> None:
    # Enumerate the exact probability of ever missing p at a planned look.
    for p in (0.01, 0.2, 0.5, 0.95):
        live = {0: 1.0}
        previous = 0
        for n in (4, 8, 16, 32):
            batch = n - previous
            following: dict[int, float] = {}
            for base, weight in live.items():
                for k in range(batch + 1):
                    lo, hi = sampling._interval(base + k, n, 4)
                    if lo <= p <= hi:
                        prob = math.comb(batch, k) * p**k * (1 - p) ** (batch - k)
                        following[base + k] = following.get(base + k, 0) + weight * prob
            live = following
            previous = n
        assert sum(live.values()) >= 0.95


@pytest.mark.parametrize(
    "bad",
    [
        dict(confidence=1),
        dict(confidence=float("nan")),
        dict(batch_shots=0),
        dict(batch_shots=100001),
        dict(max_shots=True),
        dict(relative_precision=0),
        dict(absolute_precision=-1),
        dict(target_error=1),
        dict(seed=-1),
        dict(expected="**"),
        dict(expected="1"),
        dict(mode="control"),
        dict(faults=[]),
    ],
)
def test_invalid(plan: dict, bad: dict) -> None:
    with pytest.raises(ValueError):
        qec.estimate_surgery_error(plan, **{"expected": "*1", **bad})


@pytest.mark.parametrize("backend", ["pymatching", "native", "fused"])
def test_real_vm(plan: dict, backend: str) -> None:
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    if backend != "pymatching":
        pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    if backend == "fused":
        pytest.importorskip("flagquantum.simulation.stabilizer._embedded_stim")
    options = dict(
        expected="*1",
        noise=0,
        matching_backend=backend,
        batch_shots=16,
        max_shots=128,
        target_error=0.15,
    )
    r = qec.estimate_surgery_error(plan, **options)
    assert json.loads(json.dumps(r)) == qec.estimate_surgery_error(plan, **options)
    assert r["stop_reason"] == "below_target" and r["shots"] == 32
    assert r["failures"] == 0 and 0 < r["upper"] < 0.15


def test_large_budget_short_final_batch(
    plan: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _mock(monkeypatch)
    r = qec.estimate_surgery_error(
        plan, expected="01", target_error=0, max_shots=200001, batch_shots=100000
    )
    assert [size for size, _ in calls] == [100000, 100000, 1]
    assert r["stop_reason"] == "max_shots"
    assert r["upper"] > 0 and r["shots"] == 200001


def test_real_deadline_is_a_failure() -> None:
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    circuit = fq.Circuit(1).h(0).t(0).tdg(0).h(0)
    r = qec.select_surgery_distance(
        circuit,
        expected="0",
        distances=(3,),
        physical_qubit_budget=100000,
        shots=1024,
        batch_shots=32,
        noise=0,
        factory_noise=0,
        elastic=True,
        controller_latency=3,
        feedback_deadline=1,
        target_error=0.1,
    )
    row = r["candidates"][0]
    assert row["stop_reason"] == "above_target"
    assert row["timeout_shots"] == row["failures"] == r["total_shots"] == 32
    assert row["output_errors"] == 0 and row["mean_bit_error"] is None
