"""Stream integrity, conditional corrections and encoded VM trajectories."""

import pytest

pytest.importorskip("numpy")

import torch

import flagquantum as fq
from examples.qec.surgery_benchmark import _cases
from flagquantum.errors import CapabilityError
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    iter_surgery_instructions,
    optimize_surgery_resources,
    run_surgery_vm,
)
from flagquantum.simulation.unitary import get_unitary

pytestmark = pytest.mark.unit


def _plan(c: fq.Circuit) -> dict:
    design = optimize_surgery_resources(
        c,
        error_budget=0.1,
        physical_qubit_budget=1000000,
        distances=(3,),
        physical_error=0,
        raw_state_error=0,
    )
    return compile_surgery_execution(c, design)


@pytest.fixture
def decoder():
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")


@pytest.mark.parametrize("name,c,target", _cases())
def test_answers(decoder, name, c, target):
    result = run_surgery_vm(_plan(c), shots=32)
    assert result["probabilities"][target] == pytest.approx(1), name
    assert result["counts"]["residual_blocks"] == 0


def test_frame_feedback(decoder):
    c = fq.Circuit(3).h(0).x(0).cx(0, 1).t(1).tdg(0).h(1).s(2).cx(1, 2).t(2).h(2).h(0)
    plan = _plan(c)
    expected = (
        get_unitary(c.to_ir(), dtype=torch.complex128, device="cpu")[:, 0]
        .abs()
        .square()
    )
    r = run_surgery_vm(plan, trace=True)
    assert list(r["probabilities"].values()) == pytest.approx(expected.tolist())
    control = run_surgery_vm(
        plan, iter_surgery_instructions(plan), mode="control", trace=True
    )
    assert "probabilities" not in control
    for field in ("frame_x_counts", "frame_z_counts", "feedback"):
        assert control[field] == r[field]
    assert r["counts"]["skipped_shot_events"] > 0
    assert sum(e["active"] for e in r["feedback"]) == r["counts"]["feedback_events"]
    assert (
        sum(e["active"] for e in r["feedback"] if e["output"] == "need_z")
        == 64 * sum(op["gate"] == "s" for op in plan["operations"])
        + r["counts"]["need_s"]
    )


def test_stream_integrity():
    p = _plan(fq.Circuit(1).t(0))
    events = list(iter_surgery_instructions(p))
    for bad in (events[:-1], events + events, [dict(events[0], start=-1), *events[1:]]):
        with pytest.raises(ValueError, match="stream mismatch"):
            run_surgery_vm(p, iter(bad), mode="control")


def test_online_decoder(decoder):
    p = _plan(fq.Circuit(2).h(0).cx(0, 1).t(1))
    r = run_surgery_vm(p, noise=0.001, trace=True)
    s = r["counts"]
    assert s["commits_before_flush"] > 0
    assert 0 < s["peak_buffered_rounds"] <= 9
    assert (
        s["detection_events"] == sum(e["detections"] for e in r["syndrome_trace"]) > 0
    )
    assert sum(r["probabilities"].values()) == pytest.approx(1)


@pytest.mark.parametrize("sites", [(0,), (0, 1, 2)])
def test_fault_path(decoder, sites):
    p = _plan(fq.Circuit(1).h(0).h(0))
    faults = [
        dict(gate=0, register="H.rotate", site=i, round=0, pauli="Z") for i in sites
    ]
    r = run_surgery_vm(p, faults=faults)
    logical = len(sites) == 3
    assert r["probabilities"][str(int(logical))] == pytest.approx(1)
    assert r["counts"]["residual_blocks"] == (64 if logical else 0)
    assert (r["counts"]["detection_events"] == 0) == logical


def test_readout_fault(decoder):
    p = _plan(fq.Circuit(1).h(0).s(0).sdg(0).h(0))
    r = run_surgery_vm(p, faults=[dict(gate=1, register="Y.raw", flip=True)])
    assert r["counts"]["readout_flips"] == 64
    assert r["probabilities"]["1"] == pytest.approx(1)


def test_limits():
    p = _plan(fq.Circuit(1000).h(999))
    with pytest.raises(CapabilityError):
        run_surgery_vm(p)
    assert len(run_surgery_vm(p, mode="control")["frame_x_counts"]) == 1000
    for options in (
        dict(noise=0.001),
        dict(window=3),
        dict(shots=0),
        dict(faults=[{}]),
        dict(faults=[dict(gate=0, register="H.rotate", site=0, round=0, pauli="Z")]),
    ):
        with pytest.raises(ValueError):
            run_surgery_vm(p, mode="control", **options)
