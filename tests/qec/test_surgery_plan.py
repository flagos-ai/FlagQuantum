"""Check source ownership, timing, frame semantics and capacity refusals."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import flagquantum as fq
from examples.qec import surgery_plan as planner
from examples.qec.surgery_plan_check import _verify
from flagquantum.algorithms.logical_resources import CLIFFORD_T_OPCODES
from flagquantum.core.ir import CircuitIR, Instruction, MeasurementNode
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("opcode", sorted(CLIFFORD_T_OPCODES))
def test_all_clifford_t_inputs(opcode: str) -> None:
    pytest.importorskip("stim", minversion="1.16")
    binary = {"cx", "cy", "cz", "dcx", "ecr", "iswap", "iswapdg", "swap"}
    wires = (1, 0) if opcode in binary else (0,)
    ir = CircuitIR(2, (Instruction(opcode, wires),))
    plan = planner._compile(ir)
    assert {step["source_index"] for step in plan["steps"]} == {0}
    result = _verify(json.loads(json.dumps(plan)))
    assert len(result["runs"]) == 2
    assert all(run["max_abs_error"] < 1e-12 for run in result["runs"])


def test_supply_and_dependencies_after_expansion() -> None:
    source = fq.Circuit(3).h(0).t(1).cx(1, 2).tdg(2).swap(2, 0)
    plan = planner._compile(source)
    ops = plan["steps"]
    assert plan["resources"] == {
        "A_states": 2,
        "Y_states_unconditional": 1,
        "Y_states_conditional_max": 2,
    }
    assert [s["opcode"] for s in ops if s["source_index"] == 3] == ["t", "s", "z"]
    assert [s["opcode"] for s in ops if s["source_index"] == 4] == ["cx"] * 3
    by_index = {s["index"]: s for s in ops}
    for step in ops:
        for pred in step["predecessors"]:
            assert step["start"] >= by_index[pred]["end"]
    consumed = [
        (e["instruction_index"], e["time"])
        for e in plan["estimate"]["inventory"]
        if e["kind"] == "consume"
    ]
    assert consumed == [(s["index"], s["start"]) for s in ops if s["opcode"] == "t"]
    assert consumed[0][1] == 19
    assert plan["estimate"]["factory_stall_time"] > 0
    assert plan["estimate"]["failure_budget"]["status"] == "unavailable"


def test_capacity_failure_is_atomic() -> None:
    config = replace(planner._machine(2), factory_count=0)
    plan = planner._compile(fq.Circuit(2).h(0).t(1), config)
    assert plan["steps"] == []
    assert plan["resources"] is None
    assert plan["estimate"]["status"] == "capacity_infeasible"
    with pytest.raises(CapabilityError, match="infeasible"):
        _verify(plan)


def test_compile_and_verify_mixed_registers() -> None:
    pytest.importorskip("stim", minversion="1.16")
    source = fq.Circuit(3).x(2).h(1).cx(1, 0).t(2).y(0).tdg(0).cx(2, 1).s(1).t(1)
    plan = planner._compile(source)
    runs = _verify(plan)["runs"]
    assert all(r["max_abs_error"] < 1e-12 for r in runs)
    assert all(len(r["trace"]) == len(plan["steps"]) for r in runs)
    assert all(2 <= r["Y_states_consumed"] <= 5 for r in runs)
    assert {
        e["measurements"]["raw"]
        for r in runs
        for e in r["trace"]
        if e["conditional_s"] is not None
    } == {True, False}


def test_bad_frame_rule_is_detected() -> None:
    pytest.importorskip("stim", minversion="1.16")
    plan = planner._compile(fq.Circuit(1).x(0).t(0))
    plan["steps"][1]["protocol"]["updates"] = (("guard", ("one",)),)
    with pytest.raises(ValueError, match="disagrees"):
        _verify(plan)


def test_replay_rebuilds_instead_of_trusting_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    monkeypatch.setattr(sys, "argv", ["surgery_plan"])
    planner.main()
    original = capsys.readouterr().out
    saved = json.loads(original)
    saved["steps"] = []
    saved["estimate"]["completion_time"] = 0
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(saved))
    monkeypatch.setattr(sys, "argv", ["surgery_plan", "--replay", str(path)])
    planner.main()
    assert capsys.readouterr().out == original


def test_refusals_and_verification_limit() -> None:
    with pytest.raises(CapabilityError, match="Clifford"):
        planner._compile(fq.Circuit(1).rz(0, theta=0.25))
    with pytest.raises(CapabilityError, match="distance"):
        planner._compile(fq.Circuit(1), replace(planner._machine(1), code_distance=5))
    with pytest.raises(CapabilityError, match="readout"):
        planner._compile(
            CircuitIR(1, (), measurements=(MeasurementNode("probs", (0,)),))
        )
    plan = planner._compile(fq.Circuit(7).t(6))
    assert plan["resources"]["A_states"] == 1
    with pytest.raises(CapabilityError, match="6 wires"):
        _verify(plan)
