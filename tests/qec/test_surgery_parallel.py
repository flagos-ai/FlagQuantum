"""Global cycle coverage and deterministic independent decoder lanes."""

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


def _plan(c, slots=4):
    return compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            distances=(3,),
            parallelism=(slots,),
            physical_qubit_budget=100000,
            error_budget=0.1,
            physical_error=0,
            feedback_cycles=2,
        ),
    )


def _run(p, **kwargs):
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    r = run_surgery_vm(
        p, iter_surgery_instructions(p), mode="parallel", trace=True, shots=32, **kwargs
    )
    counts = r["counts"]
    assert counts["extraction_shot_cycles"] == p["cycles"] * 32
    assert counts["wire_shot_cycles"] == p["cycles"] * 32 * p["logical_qubits"]
    activity = [[0] * p["cycles"] for _ in p["homes"]]
    for e in r["syndrome_trace"]:
        for q in e["wires"]:
            for cycle in range(e["start"], e["end"]):
                activity[q][cycle] += e["active"]
    assert all(n == 32 for row in activity for n in row)
    assert (
        sum(e["detections"] for e in r["syndrome_trace"]) == counts["detection_events"]
    )
    return r


def test_concurrent_injections_reproduce_across_workers():
    c = fq.Circuit(2).h(0).h(1).t(0).t(1).tdg(0).tdg(1).h(0).h(1)
    p = _plan(c)
    assert p["peak_parallel"] == 2
    r = _run(p, workers=1, noise=0.001)
    parallel = _run(p, workers=4, noise=0.001)
    assert parallel == dict(r, workers=4)
    assert 0 < r["counts"]["need_s"] < r["counts"]["magic_states"]
    assert _run(p)["probabilities"]["00"] == pytest.approx(1)


def test_overlapping_surgeries_and_rejoin():
    c = fq.Circuit(4).x(1).x(3).cx(1, 0).cx(3, 2).cx(0, 2)
    p = _plan(c)
    first, second, _ = [e for e in p["operations"] if e["gate"] == "cx"]
    assert first["start"] == second["start"]
    r = _run(p)
    assert r["probabilities"]["1101"] == pytest.approx(1)
    assert r["counts"]["move_cycles"] == 3 * r["counts"]["transfer_steps"] // 32
    assert p["cycles"] < _plan(c, 1)["cycles"]


def test_idle_fault_propagates_into_join():
    c = fq.Circuit(3).h(2).h(0).h(0).h(2).cx(2, 1)
    p = _plan(c)
    start = next(e["start"] for e in p["operations"] if e["gate"] == "cx")
    faults = [dict(cycle=start - 1, wire=1, site=i, pauli="X") for i in (0, 3, 6)]
    r = _run(p, faults=faults)
    assert r["counts"]["timed_fault_shots"] == 32 * 3
    assert r["probabilities"]["010"] == pytest.approx(1)


def test_joint_fault_and_concurrent_feedback():
    c = fq.Circuit(3).h(1).h(2).cx(1, 0).s(2).sdg(2).cx(1, 0).h(1).h(2)
    p = _plan(c)
    cx = next(e for e in p["operations"] if e["gate"] == "cx")
    feedback = next(e for e in iter_surgery_instructions(p) if e["op"] == "feedback")
    assert cx["start"] < feedback["start"] < cx["end"]
    faults = [
        dict(gate=cx["index"], register="CX.prepare", round=0, site=i, pauli="Z")
        for i in range(3)
    ]
    r = _run(p, faults=faults)
    assert r["probabilities"]["010"] == pytest.approx(1)


@pytest.mark.parametrize("workers", [0, True, 11])
def test_worker_bounds(workers):
    with pytest.raises(ValueError, match="workers"):
        run_surgery_vm(_plan(fq.Circuit(1).h(0)), mode="parallel", workers=workers)
