"""Incremental service, decoder affinity and calibrated feedback deadlines."""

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
from flagquantum.qec._surgery.execution.controller import _Timing

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _circuit():
    return fq.Circuit(2).t(0).t(1)


def _plan():
    c = _circuit()
    return compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
            distances=(3,),
            parallelism=(2,),
            final_lanes=(2,),
            retry_plans=((2,),),
        ),
    )


def _profile():
    return dict(
        format="surgery.decoder.v1",
        window=9,
        commit=3,
        cycle_ns=100,
        distances={"3": dict(ends=[9, 12, 15], service_ns=[70, 80, 120])},
    )


def _run(**options):
    return run_surgery_vm(
        _plan(),
        mode="hybrid",
        shots=16,
        seed=2026,
        workers=1,
        elastic=True,
        factory_noise=0,
        controller_latency=1,
        trace=True,
        **options,
    )


def test_incremental_overlap_and_fifo():
    p = _profile()
    batch = _run(decoder_profile=p)
    stream = _run(decoder_profile=p, streaming=True)
    dual = _run(decoder_profile=p, streaming=True, decoder_count=2)
    assert [r["controller"]["max_response"] for r in (batch, stream, dual)] == [7, 5, 3]
    for r in [batch, stream, dual]:
        assert r["sample_counts"] == {"00": 16}
        assert r["counts"]["wire_shot_cycles"] == 32 * r["cycles"]
        assert (
            sum(r["controller"]["decoder_busy_cycles"])
            == r["controller"]["service_cycles"]
        )
    assert dual["cycles"] < stream["cycles"] < batch["cycles"]
    jobs = dual["schedules"][0]["controller_jobs"]
    assert [j["decoder"] for j in jobs[:2]] == [0, 1]
    for job in jobs:
        parts = job["segments"]
        assert [p["arrival"] - job["readout"] for p in parts] == [-6, -3, 0]
        assert all(p["start"] >= p["arrival"] for p in parts)
        assert parts[-1]["end"] + 1 == job["readout"] + job["response_cycles"]
    assert dual["controller"]["decoder_busy_cycles"] == [128, 128]
    json.dumps(dual, allow_nan=False)


def test_throughput_and_deadline():
    assert _Timing(1, 3, 2, 2, True).segments(3) == [(9, 3), (12, 1), (15, 1)]
    assert _Timing(1, 3, 2, 2, True, window=20).segments(3) == [(15, 5)]
    late = _run(decoder_rounds_per_cycle=3, streaming=True, feedback_deadline=2)
    assert late["controller"]["timeout_shots"] == 16
    ontime = _run(
        decoder_rounds_per_cycle=3, streaming=True, decoder_count=2, feedback_deadline=2
    )
    assert ontime["controller"]["timeout_shots"] == 0
    assert ontime["controller"]["max_response"] == 2


def test_profile_selection_and_scope():
    p = _profile()
    original = deepcopy(p)
    r = select_surgery_distance(
        _circuit(),
        expected="00",
        target_error=0.3,
        physical_qubit_budget=100000,
        distances=(3,),
        shots=32,
        noise=0,
        elastic=True,
        factory_noise=0,
        controller_latency=1,
        decoder_count=2,
        decoder_profile=p,
        streaming=True,
        feedback_deadline=3,
        final_lanes=(2,),
        retry_plans=((2,),),
    )
    assert r["selected_distance"] == 3 and r["decoder_profile"] == original == p
    assert r["candidates"][0]["controller"]["max_response"] == 3
    plan = _plan()
    plan["cycle_ns"] = 10
    with pytest.raises(ValueError, match="cycle_ns"):
        run_surgery_vm(
            plan, mode="hybrid", elastic=True, factory_noise=0, decoder_profile=p
        )


@pytest.mark.parametrize(
    "options",
    [
        dict(decoder_count=0),
        dict(decoder_count=True),
        dict(streaming=1),
        dict(streaming=True),
        dict(decoder_count=2),
        dict(decoder_profile={}),
        dict(decoder_profile=_profile(), decoder_rounds_per_cycle=2),
        dict(decoder_profile=_profile(), window=8),
        dict(decoder_profile=dict(_profile(), distances={})),
        dict(
            decoder_profile=dict(
                _profile(), distances={"3": dict(ends=[9, 9, 15], service_ns=[1, 1, 2])}
            )
        ),
    ],
)
def test_reject_invalid_timing(options):
    with pytest.raises(ValueError):
        _run(**options)
