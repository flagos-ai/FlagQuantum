"""Round trips, classical controls and corruption checks for execution plans."""

from __future__ import annotations

import json

import pytest

import flagquantum as fq
from flagquantum.errors import CapabilityError
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    iter_surgery_instructions,
    optimize_surgery_resources,
    validate_surgery_execution,
)

pytestmark = pytest.mark.unit


def _design(c: fq.Circuit, delay: int = 2, trace: bool = True) -> dict:
    return optimize_surgery_resources(
        c,
        error_budget=0.2,
        physical_qubit_budget=1000000,
        distances=(3,),
        parallelism=(4,),
        final_lanes=(2,),
        retry_plans=((1,),),
        physical_error=0,
        raw_state_error=0,
        feedback_cycles=delay,
        trace=trace,
    )


@pytest.mark.parametrize("delay", [0, 3])
@pytest.mark.parametrize("trace", [False, True])
def test_roundtrip_and_feedback(delay: int, trace: bool) -> None:
    c = fq.Circuit(3).h(0).t(1).cx(1, 2).tdg(0)
    r = json.loads(json.dumps(_design(c, delay, trace)))
    p = json.loads(json.dumps(compile_surgery_execution(c, r), allow_nan=False))
    assert validate_surgery_execution(p) == p["validation"]
    assert p["cycles"] == r["selected"]["cycles"]
    assert p["validation"]["magic_states"] == 2
    assert p["validation"]["feedback_events"] == 5
    assert p["validation"]["syndrome_rounds"] == 93
    events = list(iter_surgery_instructions(p))
    assert [e["start"] for e in events] == sorted(e["start"] for e in events)
    assert max(e["end"] for e in events) == p["cycles"]
    bits = {}
    for e in events:
        i = e["gate_index"]
        if e["guard"]:
            assert bits[i, e["guard"]] <= e["start"]
        if e["op"] == "feedback":
            assert e["end"] - e["start"] == delay
            bits[i, e["output"]] = e["end"]
        if e["op"] == "frame_z":
            assert bits[i, e["condition"]] <= e["start"]
        if e["op"] == "syndrome":
            assert e["end"] - e["start"] == e["rounds"] == 3
            assert e["checks"] in p["check_sets"]


def test_move_reversal_and_register_supports() -> None:
    c = fq.Circuit(4).cx(0, 3)
    plan = compile_surgery_execution(c, _design(c))
    moves = [e for e in iter_surgery_instructions(plan) if e["op"] == "move"]
    out, back = moves
    assert [out["origin"], *out["destinations"]] == list(
        reversed([back["origin"], *back["destinations"]])
    )
    assert len(plan["check_sets"]["patch"]) == 8
    for name in ("xx", "zz"):
        checks = plan["check_sets"][name]
        assert len(checks) == 28
        assert all(0 <= q < 30 for _, support in checks for q in support)


def test_source_and_schedule_binding() -> None:
    c = fq.Circuit(2).x(0)
    r = _design(c)
    with pytest.raises(ValueError, match="another program"):
        compile_surgery_execution(fq.Circuit(2).x(1), r)
    r["selected"]["operations"][0]["end"] += 1
    with pytest.raises(ValueError, match="trace differs"):
        compile_surgery_execution(c, r)
    with pytest.raises(CapabilityError):
        compile_surgery_execution(c, dict(status="insufficient_budget", selected=None))


@pytest.mark.parametrize(
    "kind",
    [
        "slot",
        "wire",
        "route",
        "duplicate",
        "guard",
        "checks",
        "factory",
        "budget",
        "time",
    ],
)
def test_validation_rejects_damage(kind: str) -> None:
    c = fq.Circuit(4).t(0).t(1)
    p = compile_surgery_execution(c, _design(c))
    a, b = p["operations"]
    assert a["start"] == b["start"]
    if kind == "slot":
        b["slot"] = a["slot"]
    elif kind == "wire":
        b["wires"] = a["wires"]
    elif kind == "route":
        b["corridor"] = a["corridor"]
    elif kind == "duplicate":
        b["lane"] = a["lane"]
    elif kind == "guard":
        p["templates"][a["template"]][-1]["guard"] = None
    elif kind == "checks":
        p["check_sets"]["patch"].pop()
    elif kind == "factory":
        p["factory_levels"][0]["period"] += 1
    elif kind == "budget":
        p["physical_qubit_budget"] = 1
    else:
        a["end"] -= 1
    with pytest.raises(ValueError):
        next(iter_surgery_instructions(p))


def test_empty_circuit() -> None:
    c = fq.Circuit(2)
    p = compile_surgery_execution(c, _design(c))
    assert p["cycles"] == 0 and not list(iter_surgery_instructions(p))
