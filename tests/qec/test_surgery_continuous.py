"""Validate cross-gate detector histories and complete serial cycle coverage."""

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    iter_surgery_instructions,
    optimize_surgery_resources,
    run_surgery_vm,
)

pytestmark = pytest.mark.unit


def _plan(c, slots=1, delay=2):
    return compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            physical_qubit_budget=100000,
            error_budget=0.1,
            distances=(3,),
            parallelism=(slots,),
            physical_error=0,
            feedback_cycles=delay,
        ),
    )


def _run(p, **kwargs):
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    r = run_surgery_vm(
        p,
        iter_surgery_instructions(p),
        mode="continuous",
        trace=True,
        shots=16,
        **kwargs,
    )
    assert r["counts"]["extraction_shot_cycles"] == 16 * p["cycles"]
    assert (
        sum(e["detections"] for e in r["syndrome_trace"])
        == r["counts"]["detection_events"]
    )
    return r


def _fault(cycle, wire=0, sites=(0, 1, 2)):
    return [dict(cycle=cycle, wire=wire, site=i, pauli="Z") for i in sites]


def test_cross_gate_detection():
    p = _plan(fq.Circuit(2).h(1).h(1))
    r = _run(p, faults=_fault(2, 1, (0,)), window=5, commit=2)
    assert r["counts"]["probes"] == 1
    first, second = r["syndrome_trace"]
    assert first["detections"] == 0
    assert second["detections"] > 0
    assert second["decisions"] > 0
    assert r["probabilities"]["00"] == pytest.approx(1)


def test_moving_control_and_spectator():
    p = _plan(fq.Circuit(3).h(2).cx(0, 1).h(2))
    move = next(e for e in iter_surgery_instructions(p) if e["op"] == "move")
    r = _run(p, faults=_fault(move["start"], 2))
    assert r["counts"]["move_cycles"] == 3 * r["counts"]["transfer_steps"] // 16
    assert r["counts"]["probes"] == 1
    assert r["probabilities"]["001"] == pytest.approx(1)


def test_feedback_storage():
    p = _plan(fq.Circuit(1).h(0).s(0).sdg(0).h(0), delay=4)
    start = next(
        e["start"] for e in iter_surgery_instructions(p) if e["op"] == "feedback"
    )
    clean = _run(p)
    r = _run(p, faults=_fault(start))
    assert clean["feedback"][0] == r["feedback"][0]
    assert r["counts"]["feedback_cycles"] == 8
    assert clean["probabilities"]["0"] == pytest.approx(1)
    assert r["probabilities"]["1"] == pytest.approx(1)


def test_branch_storage_and_factory_wait():
    p = _plan(fq.Circuit(1).t(0), delay=0)
    start = next(
        e["start"] for e in iter_surgery_instructions(p) if e["op"] == "prepare_y"
    )
    r = _run(p, faults=_fault(start, sites=(0,)), noise=0.001)
    counts = r["counts"]
    assert counts["idle_cycles"] == p["operations"][0]["start"] > 0
    assert counts["timed_fault_shots"] == 16
    assert 0 < counts["skipped_y_shot_cycles"] == (16 - counts["need_s"]) * 15 < 16 * 15
    assert any(e["register"] == "idle" and e["detections"] for e in r["syndrome_trace"])
    assert sum(r["probabilities"].values()) == pytest.approx(1)


def test_overlapping_histories():
    p = _plan(fq.Circuit(2).h(0).h(1).h(0).h(1), slots=2)
    r = _run(p, faults=_fault(2, 1))
    assert r["probabilities"]["01"] == pytest.approx(1)
    assert r["counts"]["wire_shot_cycles"] == 2 * 6 * 16
    assert r["counts"]["timed_fault_shots"] == 3 * 16
    assert r["counts"]["probes"] == 2


def test_fault_bounds():
    p = _plan(fq.Circuit(1).h(0))
    for faults in (_fault(3), _fault(0, 1), _fault(0, sites=(9,))):
        with pytest.raises(ValueError, match="timed data fault"):
            run_surgery_vm(p, mode="continuous", faults=faults)
