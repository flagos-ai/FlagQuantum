"""Logical trajectory parity between hybrid and dense patch execution."""

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.errors import CapabilityError
from flagquantum.experimental.qec import (
    compile_surgery_execution,
    iter_surgery_instructions,
    optimize_surgery_resources,
    run_surgery_vm,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _dependencies():
    pytest.importorskip("stim", minversion="1.16")
    pytest.importorskip("pymatching")


def _plan(c):
    return compile_surgery_execution(
        c,
        optimize_surgery_resources(
            c,
            distances=(3,),
            parallelism=(100,),
            physical_qubit_budget=1000000,
            error_budget=0.1,
            physical_error=0,
            raw_state_error=0,
        ),
    )


def _compare(c, **kwargs):
    plan = _plan(c)
    options = dict(shots=48, trace=True, seed=971, **kwargs)
    dense = run_surgery_vm(plan, mode="parallel", **options)
    r = run_surgery_vm(plan, iter_surgery_instructions(plan), mode="hybrid", **options)
    for field in (
        "frame_x_counts",
        "frame_z_counts",
        "counts",
        "feedback",
        "syndrome_trace",
    ):
        assert dense[field] == r[field]
    assert "probabilities" not in r
    assert sum(r["sample_counts"].values()) == 48
    expected = [
        sum(p for bits, p in dense["probabilities"].items() if bits[q] == "1")
        for q in range(plan["logical_qubits"])
    ]
    assert r["one_probabilities"] == pytest.approx(expected, abs=1e-10)
    return r


def test_disjoint_entangled_pairs(monkeypatch):
    from flagquantum.simulation.mps.state import MPSState

    def fail_dense(self):
        pytest.fail("hybrid sampling attempted a dense MPS conversion")

    monkeypatch.setattr(MPSState, "to_statevector", fail_dense)
    c = fq.Circuit(4).h(1).cx(1, 3).h(2).cx(2, 0).t(3).x(1)
    r = _compare(c)
    assert r["mps_wires"] == [1, 3]
    assert r["stabilizer_wires"] == [0, 2]
    assert r["peak_bond"] == 2
    assert all(k[0] == k[2] and k[1] != k[3] for k in r["sample_counts"])


def test_noisy_transitive_component_and_feedback():
    c = fq.Circuit(4).x(2).h(2).cx(2, 0).cx(1, 2).t(1).tdg(0).h(0).h(3).s(3).sdg(3).h(3)
    r = _compare(c, noise=0.001)
    assert r["mps_wires"] == [0, 1, 2]
    assert r["stabilizer_wires"] == [3]
    assert r["counts"]["detection_events"] > 0


def test_absolute_fault_and_phase_interference():
    c = fq.Circuit(1).h(0).t(0).h(0)
    r = _compare(c, faults=[dict(cycle=2, wire=0, site=i, pauli="Z") for i in range(3)])
    assert r["one_probabilities"] == pytest.approx([(2 + 2**0.5) / 4])
    assert r["counts"]["timed_fault_shots"] == 3 * 48


def test_bond_limit_fails_closed():
    p = _plan(fq.Circuit(2).h(0).cx(0, 1).t(0))
    with pytest.raises(CapabilityError, match="max_bond"):
        run_surgery_vm(p, mode="hybrid", max_bond=1)
    for invalid in (True, 0, 1.5):
        with pytest.raises(ValueError, match="max_bond"):
            run_surgery_vm(p, mode="hybrid", max_bond=invalid)


def test_wide_clifford_without_dense_state():
    c = fq.Circuit(100)
    for q in range(100):
        c.x(q)
    p = _plan(c)
    with pytest.raises(CapabilityError):
        run_surgery_vm(p, mode="parallel")
    r = run_surgery_vm(p, mode="hybrid", shots=8)
    assert r["sample_counts"] == {"1" * 100: 8}
    assert r["one_probabilities"] == [1.0] * 100
    assert r["peak_bond"] == 0
    assert r["counts"]["wire_shot_cycles"] == 800


def test_repeated_histories_deterministic_across_workers():
    p = _plan(fq.Circuit(3).h(0).h(1).h(2).t(0).t(1))
    a = run_surgery_vm(p, shots=32, mode="hybrid", noise=0.001, workers=1)
    b = run_surgery_vm(p, shots=32, mode="hybrid", noise=0.001, workers=4)
    assert a == dict(b, workers=1)
