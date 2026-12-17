"""Shared feedback decoder service, deadlines and shot accounting."""

import json
from copy import deepcopy

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    optimize_surgery_resources,
    run_surgery_vm,
    select_surgery_distance,
)
from flagquantum.qec._surgery.planning.selection import _measure

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _circuit(n):
    c = fq.Circuit(n)
    for q in range(n):
        c.h(q).t(q).tdg(q).h(q)
    return c


def _plan(n=1, delay=2):
    c = _circuit(n)
    return compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
            distances=(3,),
            parallelism=(n,),
            final_lanes=(n,),
            retry_plans=((2,),),
            feedback_cycles=delay,
        ),
    )


def _run(p, **options):
    return run_surgery_vm(
        p,
        mode="hybrid",
        elastic=True,
        factory_noise=0,
        shots=32,
        seed=41,
        workers=1,
        trace=True,
        **options,
    )


def test_baseline_slack_and_latency():
    p = _plan()
    original = deepcopy(p)
    base = _run(p)
    assert "controller" not in base
    within = _run(
        p, controller_latency=1, decoder_rounds_per_cycle=15, feedback_deadline=2
    )
    assert within["cycles"] == base["cycles"]
    assert within["controller"]["extra_cycles"] == 0
    assert within["controller"]["response_histogram"] == {"2": 160}
    slow = _run(p, controller_latency=2, decoder_rounds_per_cycle=4)
    assert p == original
    assert slow["cycles"] == base["cycles"] + 5 * 4
    assert slow["controller"]["service_cycles"] == 160 * 4
    assert slow["counts"]["wire_shot_cycles"] == 32 * slow["cycles"]
    assert slow["sample_counts"] == {"0": 32}
    assert (
        slow["factory"]["stored_state_cycles"] > base["factory"]["stored_state_cycles"]
    )
    json.dumps(slow, allow_nan=False)


@pytest.mark.parametrize("delay", [0, 2])
def test_fifo_tie_and_retimed_feedback(delay):
    p = _plan(2, delay)
    r = _run(p, controller_latency=1, decoder_rounds_per_cycle=5, feedback_deadline=7)
    assert r["sample_counts"] == {"00": 32}
    assert r["counts"]["wire_shot_cycles"] == 64 * r["cycles"]
    assert r["controller"]["max_response"] == 7
    trace = r["schedules"][0]
    jobs = trace["controller_jobs"]
    assert len(jobs) == 10
    assert jobs[0]["readout"] == jobs[1]["readout"]
    assert jobs[0]["gate"] < jobs[1]["gate"]
    assert [j["queue_cycles"] for j in jobs[:2]] == [0, 3]
    ready = {
        (j["gate"], j["frame"]): j["readout"] + max(delay, j["response_cycles"])
        for j in jobs
    }
    for entry in trace["feedback"]:
        frame = "A" if entry["output"] == "need_s" else "Y"
        assert entry["ready"] == ready[entry["gate"], frame]
    for op in trace["operations"]:
        if op["gate"] in ("s", "t"):
            assert op["end"] == ready[op["index"], "Y"]


def test_deadline_abort_is_distinct_from_supply_and_output():
    r = _run(
        _plan(2), controller_latency=1, decoder_rounds_per_cycle=5, feedback_deadline=6
    )
    assert r["factory"]["aborted_shots"] == 0
    assert r["controller"]["timeout_shots"] == 32
    assert r["schedules"][0]["aborted"] == "deadline"
    assert r["sample_counts"] == {} and r["cycles"] is None
    row = _measure(r, "00", 1)
    assert row["failures"] == 32 and row["output_errors"] == 0
    assert row["mean_bit_error"] is None
    decision = select_surgery_distance(
        _circuit(1),
        expected="0",
        target_error=0.8,
        physical_qubit_budget=100000,
        distances=(3,),
        shots=32,
        elastic=True,
        factory_noise=0,
        controller_latency=1,
        feedback_deadline=0,
    )
    assert decision["plan"] is None
    assert decision["candidates"][0]["controller"]["timeout_shots"] == 32


@pytest.mark.parametrize(
    "options",
    [
        dict(controller_latency=True),
        dict(controller_latency=-1),
        dict(decoder_rounds_per_cycle=0),
        dict(decoder_rounds_per_cycle=1.5),
        dict(feedback_deadline=-1),
        dict(feedback_deadline=False),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        _run(_plan(), **options)
    with pytest.raises(ValueError, match="elastic"):
        run_surgery_vm(_plan(), controller_latency=1)


def test_mixed_outcomes_are_counted_once():
    row = _measure(
        dict(
            shots=10,
            sample_counts={"00": 4, "01": 1},
            one_probabilities=[0, 0.2],
            factory=dict(aborted_shots=2),
            controller=dict(timeout_shots=3),
            counts={},
        ),
        "00",
        1,
    )
    assert row["failures"] == 6
    assert row["output_errors"] == 1
    assert row["mean_bit_error"] == pytest.approx(0.1)
