"""Cascaded distillation, cross-lane dispatch and joint grid selection."""

import json
from itertools import combinations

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
from flagquantum.qec._surgery.execution.factory import _sample_factory
from flagquantum.qec._surgery.execution.feedback import _distill
from flagquantum.qec._surgery.execution.pipeline import _WORDS, _outcomes
from flagquantum.qec._surgery.planning.selection import _interval

pytestmark = pytest.mark.unit


def _circuit():
    return fq.Circuit(1).h(0).t(0).tdg(0).h(0)


def _plan(caps, lanes=1):
    c = _circuit()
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
            final_lanes=(lanes,),
            retry_plans=(caps,),
        ),
    )


def test_measurements_and_injected_syndromes():
    p = _outcomes(3, 0.001, True)
    _, acceptance, rho, _, _ = _distill(3, 0.001)
    assert p[0] + p[16] == pytest.approx(acceptance)
    assert p[16] / acceptance == pytest.approx(
        0.5 - (complex(rho[0, 1]) * np.exp(1j * np.pi / 4)).real
    )
    assert _outcomes(3, 0, False)[0] == pytest.approx(1)
    assert all(int(m) & 15 for m in _WORDS)
    assert all((a ^ b) & 15 for a, b in combinations(_WORDS, 2))
    assert sum((a ^ b ^ c) == 16 for a, b, c in combinations(_WORDS, 3)) == 35


@pytest.mark.parametrize("caps", [(1, 1), (2, 2, 1)])
@pytest.mark.parametrize("pooled", [False, True])
def test_ideal_stage_conservation(caps, pooled):
    plan = _plan(caps)
    report, errors = _sample_factory(plan, 16, 42, 0, pooled)
    assert not any(bits.any() for bits in errors.values())
    assert report["completed_shots"] == 16
    assert len(report["stages"]) == len(caps)
    for lower, upper in zip(report["stages"][:-1], report["stages"][1:], strict=True):
        assert lower["accepted"] - lower["discarded"] == 15 * upper["attempts"]
        assert lower["discarded"] == int(pooled) * upper["attempts"]
        assert lower["stored_state_cycles"] > 0
    assert report["raw_states"] == 32 * 15 * (15 + int(pooled)) ** (len(caps) - 1)
    assert report["raw_states"] <= 16 * plan["raw_state_capacity"]


def test_spare_recovers_missing_inputs_and_top_lane():
    for caps, lanes in [((1, 1), 1), ((1,), 2)]:
        plan = _plan(caps, lanes)
        fixed, _ = _sample_factory(plan, 4096, 19, 0.001)
        shared, errors = _sample_factory(plan, 4096, 19, 0.001, True)
        assert 0 < shared["aborted_shots"] < fixed["aborted_shots"]
        assert shared["raw_states"] <= 4096 * plan["raw_state_capacity"]
        assert all(len(bits) == shared["completed_shots"] for bits in errors.values())
        if len(caps) > 1:
            assert 0 < shared["starved"] < fixed["starved"]
            assert shared["stages"][0]["storage_faults"] > 0
        assert shared["accepted"] + shared["rejections"] == shared["attempts"]


def test_joint_grid_counts_all_comparisons():
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")
    r = select_surgery_distance(
        _circuit(),
        expected="0",
        target_error=0.2,
        physical_qubit_budget=100000,
        distances=(3,),
        final_lanes=(2, 1, 1),
        retry_plans=((1, 1), (1,), (2,)),
        factory_noise=0,
        noise=0,
        pooled=True,
        shots=64,
    )
    assert r["grid_size"] == len(r["candidates"]) == 6
    assert all(row["upper"] == _interval(0, 64, 6)[1] for row in r["candidates"])
    assert r["plan"]["physical_qubits"] == min(
        row["physical_qubits"] for row in r["candidates"]
    )
    assert r["plan"]["factory_levels"][0]["attempt_limit"] == 1
    assert r["comparisons"] == []
    json.dumps(r, allow_nan=False)


def test_missing_parameters():
    with pytest.raises(ValueError, match="factory_noise"):
        run_surgery_vm(_plan((1,)), mode="hybrid", pooled=True)
    with pytest.raises(ValueError, match="both"):
        select_surgery_distance(
            _circuit(),
            expected="0",
            target_error=0.1,
            physical_qubit_budget=10000,
            factory_noise=0.001,
            final_lanes=(1,),
        )
