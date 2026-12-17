"""Budget screening, rejection accounting and routed dispatch."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import flagquantum as fq
from flagquantum.experimental.qec import optimize_surgery_resources as design
from flagquantum.qec._surgery.planning.design import _channel, _layout
from flagquantum.qec._surgery.planning.resources import _prepare

pytestmark = pytest.mark.unit


def test_channel_enumeration() -> None:
    p = 0.016
    reject, conditional = _channel(p)
    probabilities = [
        p ** i.bit_count() * (1 - p) ** (15 - i.bit_count()) for i in range(2**15)
    ]
    flagged = math.fsum(
        prob for i, prob in enumerate(probabilities) if i.bit_count() in (1, 2)
    )
    assert reject == pytest.approx(flagged)
    assert conditional == pytest.approx(1 - probabilities[0] / (1 - flagged))


def test_fixed_retry_schedule_and_raw_capacity() -> None:
    r = design(
        fq.Circuit(1).t(0),
        distances=(5,),
        final_lanes=(1,),
        retry_plans=((2, 3),),
        physical_error=0,
        raw_state_error=0.001,
        error_budget=0.1,
        physical_qubit_budget=100000,
        trace=True,
    )
    row = r["selected"]
    first, last = row["factory_levels"]
    assert first["first_output"] == first["period"] == 36
    assert last["first_output"] == 36 * 2 + 30 + 2 * 72
    assert last["period"] == 216
    assert row["operations"][0]["start"] == 246
    assert first["batches"] == 6 and last["batches"] == 1
    assert row["raw_state_capacity"] == 6 * 8 * 2 * 15
    assert row["retry_exhaustion"] == pytest.approx(
        48 * first["rejection"] ** 2 + last["rejection"] ** 3
    )
    assert row["magic_error"] == last["accepted_error"]
    assert row["tile_error"] == 0
    assert row["error_score"] == row["magic_error"] + row["retry_exhaustion"]


def test_search_deepens_for_tight_budget() -> None:
    c = fq.Circuit(1).t(0)
    opts = dict(
        physical_qubit_budget=300000,
        distances=(15,),
        physical_error=0,
        final_lanes=(1,),
    )
    loose = design(c, error_budget=0.01, **opts)["selected"]
    strict = design(c, error_budget=1e-8, **opts)["selected"]
    assert loose["attempt_limits"] == (4,)
    assert strict["attempt_limits"] == (7, 2)
    assert (
        strict["cycles"] > loose["cycles"]
        and strict["error_score"] < loose["error_score"]
    )


def test_budget_status_and_clifford_only() -> None:
    c = fq.Circuit(1).h(0)
    # 3x3 grid and two workspace tiles.
    opts = dict(distances=(3,), cycle_ns=350)
    assert (
        design(c, error_budget=0.1, physical_qubit_budget=197, **opts)["status"]
        == "insufficient_budget"
    )
    r = design(c, error_budget=0, physical_qubit_budget=198, **opts)
    assert r["status"] == "insufficient_error_budget" and r["selected"] is None
    r = design(c, error_budget=0.05, physical_qubit_budget=198, **opts)
    row = r["selected"]
    assert row["tile_error"] == pytest.approx(11 * 3 * 0.001)
    assert row["physical_qubits"] == 198 and row["time_ns"] == 1050
    assert row["factory_levels"] == [] and row["raw_state_capacity"] == 0


def test_all_paths_adjacent_and_avoid_data() -> None:
    c = fq.Circuit(10)
    for a in range(10):
        c.t(a)
        for b in range(10):
            if a != b:
                c.cx(a, b)
    dag, _ = _prepare(c)
    for snake in (True, False):
        layout, paths = _layout(dag, snake)
        width = layout["width"]
        for path in paths:
            assert path and len(set(path)) == len(path)
            cells = [divmod(i, width) for i in path]
            assert all(
                0 <= y < layout["height"] and (x % 2 == 0 or y % 2 == 0)
                for y, x in cells
            )
            for (y, x), (v, u) in zip(cells, cells[1:], strict=False):
                assert abs(y - v) + abs(x - u) == 1


def test_shared_corridors_serialize_disjoint_operands() -> None:
    c = fq.Circuit(16).cx(0, 2).cx(1, 3).h(4)
    row = design(
        c,
        distances=(3,),
        parallelism=(3,),
        physical_error=0,
        physical_qubit_budget=5000,
        error_budget=0.1,
        trace=True,
    )["selected"]
    first, second, third = sorted(row["operations"], key=lambda op: op["index"])
    assert set(first["corridor"]) & set(second["corridor"])
    assert first["end"] == second["start"] == 15 + 2 * 5 * 3
    assert third["start"] == first["start"] == 0


def test_wide_selection_and_replay() -> None:
    c = fq.Circuit(1000)
    for i in range(0, 1000, 2):
        c.h(i).t(i).cx(i, i + 1)
    r = design(
        c,
        error_budget=0.01,
        physical_qubit_budget=8000000,
        distances=(23, 25),
        parallelism=(16,),
        retry_plans=((7,),),
        trace=True,
    )
    json.dumps(r, allow_nan=False)
    w = r["selected"]
    assert w and w["cycles"] == max(op["end"] for op in w["operations"])
    assert w["physical_qubits"] == sum(w["qubits"].values())
    assert w["cycles"] == min(
        a["cycles"] for a in r["candidates"] if a["status"] == "eligible"
    )
    last = {}
    for op in w["operations"]:
        for tag, ids in (("wire", op["wires"]), ("tile", op["corridor"])):
            for i in ids:
                assert last.get((tag, i), 0) <= op["start"]
                last[tag, i] = op["end"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(distances=(2,)),
        dict(retry_plans=((),)),
        dict(retry_plans=((0,),)),
        dict(physical_error=0.01),
        dict(raw_state_error=float("nan")),
        dict(physical_qubit_budget=True),
        dict(error_budget=-1),
        dict(cycle_ns=0),
        dict(parallelism=()),
        dict(final_lanes=(0,)),
    ],
)
def test_invalid_parameters(bad: dict) -> None:
    with pytest.raises(ValueError):
        design(
            fq.Circuit(1).h(0),
            **(dict(error_budget=0.1, physical_qubit_budget=5000) | bad),
        )


def test_planning_does_not_load_optional_simulation_backends() -> None:
    script = """
import sys
sys.path.insert(0, sys.argv[1])
for name in ("numpy", "stim", "pymatching"):
    sys.modules[name] = None
import flagquantum as fq
from flagquantum.experimental import qec
assert set(qec.__all__) <= set(dir(qec))
assert callable(qec.run_surgery)
assert callable(qec.run_stim_matching_experiment)
circuit = fq.Circuit(1000).h(0).h(999)
assert qec.estimate_surgery_resources(circuit)["cycles"] == 15
"""
    root = Path(fq.__file__).resolve().parent.parent
    subprocess.run([sys.executable, "-I", "-c", script, str(root)], check=True)
