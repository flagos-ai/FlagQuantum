"""Causal dispatch, bounded stock and variable-duration hybrid histories."""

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
from flagquantum.qec._surgery.execution.elastic import _dispatch
from flagquantum.qec._surgery.execution.pipeline import _Pipeline

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _plan(caps=(2,), c=None, slots=1):
    if c is None:
        c = fq.Circuit(1).h(0).t(0).tdg(0).h(0)
    return compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
            distances=(3,),
            parallelism=(slots,),
            final_lanes=(1,),
            retry_plans=(caps,),
        ),
    )


def _run(plan, p=0, **options):
    return run_surgery_vm(
        plan,
        mode="hybrid",
        elastic=True,
        factory_noise=p,
        shots=128,
        seed=41,
        workers=1,
        **options,
    )


def test_dispatch_independent_work_and_predecessors():
    p = _plan(c=fq.Circuit(2).t(0).h(0).h(1).cx(0, 1))
    ops, peak, _ = _dispatch(p, [(36, 0, 0)])
    assert ops[0]["wires"] == [1] and ops[0]["start"] == 0
    assert ops[1]["gate"] == "t" and ops[1]["start"] == 36
    assert [o["gate"] for o in ops[2:]] == ["h", "cx"]
    assert peak == 1
    assert all(a["end"] <= b["start"] for a, b in zip(ops[:-1], ops[1:], strict=True))


def test_inventory_survives_a_missing_batch():
    plan = _plan((1,))
    assert plan["output_batches"] == 3
    ops, _, stock = _dispatch(plan, [(18, 0, 0), (36, 1, 0)])
    magic = [o for o in ops if o["gate"] == "t"]
    assert stock == 1
    assert [o["batch"] for o in magic] == [0, 1]
    assert magic[1]["start"] >= 54
    assert not _dispatch(plan, [(18, 0, 0)])[0]
    ops, _, stock = _dispatch(plan, [(18, 0, 0), (36, 1, 0), (54, 2, 0)])
    assert stock == 1
    assert [o["batch"] for o in ops if o["gate"] == "t"] == [0, 2]


@pytest.mark.parametrize("caps", [(2,), (2, 2)])
def test_ideal_trace_and_no_mutation(caps):
    p = _plan(caps)
    original = deepcopy(p)
    r = _run(p, trace=True)
    assert p == original
    assert r["sample_counts"] == {"0": 128}
    assert r["mean_cycles"] == r["cycles"] < p["cycles"]
    assert r["cycle_histogram"] == {str(r["cycles"]): 128}
    assert r["counts"]["wire_shot_cycles"] == 128 * r["cycles"]
    assert r["factory"]["raw_states"] <= 128 * p["raw_state_capacity"]
    assert len(r["schedules"]) == 1
    for op in r["schedules"][0]["operations"]:
        if op["gate"] == "t":
            assert op["produced"] <= op["start"]
    json.dumps(r, allow_nan=False)


def test_noisy_groups_and_budget():
    p = _plan()
    r = _run(p, 0.001, noise=0.001, trace=True)
    h = r["cycle_histogram"]
    assert len(h) > 1
    done = sum(h.values())
    assert (
        done == sum(r["sample_counts"].values()) == 128 - r["factory"]["aborted_shots"]
    )
    total = sum(int(k) * v for k, v in h.items())
    assert total == r["counts"]["wire_shot_cycles"]
    assert r["mean_cycles"] == pytest.approx(total / done)
    assert sum(g["shots"] for g in r["schedules"]) == done
    assert r["factory"]["peak_inventory"] <= r["factory"]["inventory_capacity"]
    assert r["one_probabilities"][0] == pytest.approx(
        sum(g["shots"] * g["one_probabilities"][0] for g in r["schedules"]) / done
    )


def test_parallel_reordering_respects_routes():
    c = (
        fq.Circuit(4)
        .h(0)
        .cx(0, 1)
        .t(0)
        .tdg(1)
        .cx(0, 1)
        .h(0)
        .h(2)
        .cx(2, 3)
        .cx(2, 3)
        .h(2)
    )
    r = _run(_plan(c=c, slots=4), trace=True)
    assert r["peak_parallel"] > 1
    assert r["sample_counts"] == {"0000": 128}
    assert r["counts"]["wire_shot_cycles"] == 4 * 128 * r["cycles"]
    used = {}
    for op in r["schedules"][0]["operations"]:
        for key in ("corridor", "wires"):
            for item in op[key]:
                assert used.get((key, item), 0) <= op["start"]
                used[key, item] = op["end"]


def test_all_lost_and_invalid_options(monkeypatch):
    p = _plan()
    original = _Pipeline.batch

    def reject(self, *args):
        ok, bits, age = original(self, *args)
        ok[:] = False
        return ok, bits, age

    monkeypatch.setattr(_Pipeline, "batch", reject)
    r = _run(p)
    assert r["cycles"] is None and r["mean_cycles"] is None
    assert r["factory"]["aborted_shots"] == 128
    assert r["sample_counts"] == {} and r["one_probabilities"] is None
    with pytest.raises(ValueError, match="gate-local"):
        _run(p, faults=[{"cycle": 0}])
    with pytest.raises(ValueError, match="fixed event"):
        _run(p, events=[])
    with pytest.raises(ValueError, match="factory_noise"):
        run_surgery_vm(p, mode="hybrid", elastic=True)
    with pytest.raises(ValueError, match="magic-state"):
        _run(_plan(c=fq.Circuit(1).h(0)))
    p["cycles"] += 1
    with pytest.raises(ValueError):
        _run(p)


def test_joint_selector_uses_measured_time():
    r = select_surgery_distance(
        fq.Circuit(1).h(0).t(0).tdg(0).h(0),
        expected="0",
        target_error=0.3,
        physical_qubit_budget=10000,
        distances=(3,),
        retry_plans=((2,), (4,)),
        final_lanes=(1,),
        noise=0,
        factory_noise=0,
        elastic=True,
        shots=32,
    )
    assert r["elastic"] and r["pooled"]
    assert r["plan"] and r["grid_size"] == 2
    for row in r["candidates"]:
        assert row["mean_cycles"] == row["max_cycles"] < row["cycles"]
        assert row["cycle_histogram"] == {str(row["max_cycles"]): 32}
