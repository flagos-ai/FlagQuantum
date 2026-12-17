"""Budget, uncertainty, replay and scheduling checks for surgery planning."""

from __future__ import annotations

import json
import math

import pytest

import flagquantum as fq
from flagquantum.experimental.qec import optimize_surgery, run_surgery
from flagquantum.qec._surgery.planning.optimizer import _lower_bound

pytestmark = pytest.mark.unit


def test_simultaneous_bound() -> None:
    assert _lower_bound(1, 100, 4) == pytest.approx((0.05 / 4) ** 0.01)
    assert _lower_bound(0, 100, 4) == 0
    p = 0.83
    q = _lower_bound(p, 1000, 8)
    assert 0 < q < _lower_bound(p, 1000, 1) < p
    assert p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q)) == pytest.approx(
        math.log(160) / 1000
    )
    with pytest.raises(ValueError):
        _lower_bound(float("nan"), 1000, 1)


@pytest.mark.parametrize(
    "override",
    [
        dict(distances=()),
        dict(distances=(4,)),
        dict(shots=1),
        dict(seed=-1),
        dict(physical_qubit_budget=True),
        dict(max_factories=0),
        dict(noise=0.01),
        dict(feedback_cycles=-1),
        dict(cycle_ns=float("inf")),
        dict(target_fidelity=0),
        dict(target_fidelity=float("nan")),
    ],
)
def test_invalid_parameters(override: dict) -> None:
    kwargs = dict(physical_qubit_budget=100, target_fidelity=0.9)
    with pytest.raises(ValueError):
        optimize_surgery(fq.Circuit(1).h(0), **(kwargs | override))


def test_budget_prunes_before_simulation() -> None:
    report = optimize_surgery(
        fq.Circuit(1).tdg(0), target_fidelity=0.9, physical_qubit_budget=461
    )
    assert report["evaluated"] == 0
    assert report["status"] == "insufficient_budget"
    assert report["minimum_physical_qubits"] == 462
    assert report["selected"] is None
    assert all(r["status"] == "over_budget" for r in report["candidates"])


def test_no_factory_and_insufficient_precision() -> None:
    pytest.importorskip("stim")
    source = fq.Circuit(1).h(0)
    report = optimize_surgery(
        source, target_fidelity=0.99, physical_qubit_budget=162, shots=10, noise=0
    )
    row = report["candidates"][0]
    assert row["factories"] == 0 and row["factory_distance"] is None
    assert row["physical_qubits"] == 162 and row[
        "mean_state_fidelity"
    ] == pytest.approx(1)
    assert report["evaluated"] == 1 and report["selected"] is None
    assert report["status"] == "insufficient_fidelity"


def test_two_lanes_and_replay() -> None:
    pytest.importorskip("stim")
    source = fq.Circuit(1).t(0).t(0)
    result = optimize_surgery(
        source,
        target_fidelity=0.8,
        physical_qubit_budget=762,
        distances=(3, 3),
        shots=50,
        noise=0,
        cycle_ns=125,
        feedback_cycles=0,
    )
    assert result["evaluated"] == 2
    winner = json.loads(json.dumps(result, allow_nan=False))["selected"]
    assert winner["factories"] == 2 and winner["physical_qubits"] == 762
    assert winner["mean_time_ns"] == winner["mean_cycles"] * 125
    assert winner["p95_time_ns"] == winner["p95_cycles"] * 125
    replay = run_surgery(source, **winner["run_options"])
    assert replay["mean_cycles"] == winner["mean_cycles"]
    assert replay["factory"] == winner["factory"]
    assert replay["mean_state_fidelity"] == winner["mean_state_fidelity"]


def test_alignment_and_retry_clock() -> None:
    pytest.importorskip("stim")
    source = fq.Circuit(1).s(0).h(0).h(0).t(0)
    report = optimize_surgery(
        source, target_fidelity=0.7, physical_qubit_budget=462, noise=0, shots=40
    )
    eager, aligned = [r for r in report["candidates"] if r["status"] == "eligible"]
    assert aligned["factory_start"] == eager["mean_inventory_cycles"] > 0
    assert aligned["mean_inventory_cycles"] == 0
    assert aligned["mean_cycles"] == eager["mean_cycles"]
    with pytest.raises(ValueError, match="start"):
        run_surgery(source, factory_start=-1)


def test_full_matching_noise() -> None:
    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    r = optimize_surgery(
        fq.Circuit(2).h(0).cx(0, 1),
        target_fidelity=0.5,
        physical_qubit_budget=270,
        shots=100,
    )
    assert r["selected"]["run_options"]["full_pymatching"]
    assert r["selected"]["routes"]
