"""Reserved factory retries and conditional logical output samples."""

import json

import pytest

pytest.importorskip("numpy")

import numpy as np

import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
    select_surgery_distance,
)
from flagquantum.qec._surgery.execution import factory
from flagquantum.qec._surgery.planning import selection as scaling

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _circuit():
    return fq.Circuit(1).h(0).t(0).tdg(0).h(0)


def _plan(cap=2, circuit=None, levels=None):
    c = _circuit() if circuit is None else circuit
    return compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            physical_qubit_budget=1000000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
            distances=(3,),
            parallelism=(1,),
            retry_plans=(levels or (cap,),),
        ),
    )


def _run(plan, noise, shots=128):
    return run_surgery_vm(
        plan, mode="hybrid", factory_noise=noise, shots=shots, seed=42
    )


def test_ideal_replay():
    plan = _plan()
    result = _run(plan, 0)
    info = result.pop("factory")
    assert result == _run(plan, None)
    assert info["attempts"] == 256
    assert info["stored_state_cycles"] == sum(
        (op["start"] - op["batch"] * 36 - 18) * 128
        for op in plan["operations"]
        if "batch" in op
    )
    assert info["faulty_deliveries"] == info["retries"] == 0
    assert _run(_plan(circuit=fq.Circuit(1).h(0)), 0.001)["factory"]["attempts"] == 0


def test_supply_and_output_accounting():
    result = _run(_plan(1), 0.001, 512)
    info = result["factory"]
    assert 0 < info["aborted_shots"] < 512
    assert info["attempts"] == 1024 and info["retries"] == 0
    assert info["abort_probability"] == pytest.approx(1 - info["acceptance"] ** 2)
    assert info["storage_faults"] > 0
    assert info["faulty_deliveries"] > 0
    assert sum(result["sample_counts"].values()) == info["completed_shots"]
    row = scaling._measure(result, "0", 1)
    assert row["failures"] == 512 - result["sample_counts"]["0"]
    assert row["output_errors"] == result["sample_counts"]["1"]
    assert (
        result["counts"]["wire_shot_cycles"]
        == result["cycles"] * info["completed_shots"]
    )
    retry = _run(_plan(4), 0.001, 512)["factory"]
    assert retry["attempts"] == 1024 + retry["retries"]
    assert 0 < retry["retries"] <= retry["rejections"]
    assert retry["aborted_shots"] < info["aborted_shots"]


def test_undetected_resource_z(monkeypatch):
    plan = _plan()
    sample = factory._sample_factory

    def flip_first(*args):
        report, errors = sample(*args)
        errors[min(errors)][:] = 1
        return report, errors

    monkeypatch.setattr(factory, "_sample_factory", flip_first)
    assert _run(plan, 0)["sample_counts"] == {"1": 128}


def test_exhaustion_still_checks_stream(monkeypatch):
    monkeypatch.setattr(
        factory, "_distill", lambda *_: (None, 1e-9, np.eye(2) / 2, None, None)
    )
    p = _plan()
    result = _run(p, 0.001)
    assert result["factory"]["aborted_shots"] == 128
    assert result["sample_counts"] == {}
    with pytest.raises(ValueError, match="stream mismatch"):
        run_surgery_vm(p, [], mode="hybrid", factory_noise=0.001)
    report = select_surgery_distance(
        _circuit(),
        expected="0",
        physical_qubit_budget=1000000,
        distances=(3,),
        target_error=0.5,
        factory_noise=0.001,
        shots=128,
    )
    row = report["candidates"][0]
    assert row["failures"] == 128 and row["output_errors"] == 0
    assert row["mean_bit_error"] is None and report["plan"] is None
    json.dumps(report, allow_nan=False)


def test_invalid_models():
    plan = _plan()
    for value in (True, -0.001, 0.01, float("nan")):
        with pytest.raises(ValueError, match="factory_noise"):
            _run(plan, value)
    with pytest.raises(ValueError, match="factory_noise"):
        run_surgery_vm(plan, factory_noise=0)
    assert _run(_plan(levels=(4, 2)), 0)["sample_counts"] == {"0": 128}
