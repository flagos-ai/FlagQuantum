"""Rank-four closure of a diagonal path in balanced forward simulation."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import STRESS, gates_for, inner
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.controlled import diagonal_cycle_closure
from flagquantum.simulation.mps.local import run_local_mps
from flagquantum.simulation.mps.state import MPSConfig, MPSState

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def cycle_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_CYCLE_RANK", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "0")
    monkeypatch.delenv("FQ_MPS_FIXED_RANK_QR", raising=False)


def ring(n: int = 8, *, reverse: bool = False) -> fq.Circuit:
    c = fq.Circuit(n, dtype=torch.complex128)
    for i in range(n):
        c.h(i)
    for i in range(n - 1):
        if i % 2:
            c.cz(i + 1, i)
        else:
            c.rzz(i, i + 1, theta=0.31 + i / 10)
    c.rzz(*((n - 1, 0) if reverse else (0, n - 1)), theta=0.741)
    return c


@pytest.mark.parametrize("n", [6, 7, 8, 11])
@pytest.mark.parametrize("reverse", [False, True])
@torch.no_grad()
def test_cycle_dense(n: int, reverse: bool) -> None:
    c = ring(n, reverse=reverse)
    out = run_mps(c, max_bond=8)
    assert out.config.max_bond == 8 and out.max_bond <= 4 and not out._cycle_rank
    assert out.cycle_rank_count > 0 and out.local_swap_count == 2 * (n - 2)
    records = [r for r in out.truncation_records if r.source == "cycle_rank"]
    assert len(records) == out.cycle_rank_count
    assert all(
        r.kept_rank == 4 and r.max_bond == 8 and r.discarded_weight < 1e-20
        for r in records
    )
    torch.testing.assert_close(
        out.to_statevector().flatten(), c.state().flatten(), atol=1e-11, rtol=1e-11
    )


@torch.no_grad()
def test_qaoa_prefix_limit_is_local(monkeypatch: pytest.MonkeyPatch) -> None:
    case = STRESS[-2]
    gates = gates_for(case)
    c = fq.Circuit(case.wires, dtype=torch.complex64)
    for wires, m in gates:
        c.any(*wires, matrix=m, name="prebuilt")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    state = run_mps(c, max_bond=8)
    assert state.max_bond == 8 and state.cycle_rank_count == 7
    out = [s[0] for s in state.tensors]
    # Independent 90-decimal-digit balanced trajectory for seed 123.
    assert inner(out, out).real == pytest.approx(0.919483841808821, abs=1e-4)
    assert not state._cycle_rank and state.local_swap_count == 100
    monkeypatch.delenv("FQ_MPS_CYCLE_RANK")
    assert run_mps(c, max_bond=8).cycle_rank_count == 0


@pytest.mark.parametrize(
    "bad", ["gap", "repeated", "mixer", "off_diagonal", "wrong_end", "other_gate"]
)
def test_path_guard(bad: str) -> None:
    c = fq.Circuit(9, dtype=torch.complex64)
    for i in [1, 3, 5, 2, 4, 6]:
        if bad == "gap" and i == 3:
            continue
        if bad == "other_gate" and i == 3:
            c.cx(i, i + 1)
        else:
            c.cz(i, i + 1)
    if bad == "repeated":
        c.cz(2, 3)
    if bad == "mixer":
        c.rx(3, theta=0.1)
    m = torch.eye(4, dtype=torch.complex64)
    if bad == "off_diagonal":
        m[0, 1] = 1e-20
    c.any(1, 8 if bad == "wrong_end" else 7, matrix=m, name="prebuilt")
    assert diagonal_cycle_closure(tuple(c.to_ir()), 9) is None


@torch.no_grad()
def test_matrix_mutation_rechecks_structure() -> None:
    c = fq.Circuit(9, dtype=torch.complex128)
    for i in [1, 3, 5, 2, 4, 6]:
        c.cz(i, i + 1)
    x = torch.eye(4, dtype=torch.complex128)
    c.any(7, 1, matrix=x, name="prebuilt")
    ir = tuple(c.to_ir())
    assert diagonal_cycle_closure(ir, 9) == 6
    ir[-1].matrix[1, 0] = 1e-18
    assert diagonal_cycle_closure(ir, 9) is None


@pytest.mark.parametrize(
    "mode", ["small", "grad", "cutoff", "asymmetric", "expansion", "batch", "entangled"]
)
def test_fallback(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    c = ring()
    cap = 4 if mode == "small" else 8
    if mode == "asymmetric":
        monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0")
    if mode == "expansion":
        monkeypatch.setenv("FQ_MPS_CONTROLLED_EXPANSION", "1")
    with torch.set_grad_enabled(mode == "grad"):
        if mode == "entangled":
            m = MPSState.zero(8, dtype=torch.complex128, config=MPSConfig(max_bond=8))
            m.apply_two(torch.eye(4, dtype=torch.complex128), 0)
            assert m.max_bond > 1
            state = run_local_mps(c.to_ir(), m)
        else:
            state = run_mps(
                c.to_ir(),
                bsz=2 if mode == "batch" else 1,
                dtype=torch.complex128,
                max_bond=cap,
                cutoff=1e-7 if mode == "cutoff" else 0.0,
            )
    assert state.cycle_rank_count == 0 and not state._cycle_rank


@torch.no_grad()
def test_scope_restored_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    m = MPSState.zero(8, dtype=torch.complex128, config=MPSConfig(max_bond=8))

    def fail(*args):
        assert m._cycle_rank
        raise RuntimeError("injected")

    monkeypatch.setattr(m, "apply_two_remote", fail)
    with pytest.raises(RuntimeError, match="injected"):
        run_local_mps(ring().to_ir(), m)
    assert not m._cycle_rank and m.config.max_bond == 8


@pytest.mark.parametrize("n", [6, 7, 8, 12])
@pytest.mark.parametrize("reverse", [False, True])
def test_routed_ring_requires_complete_exact_permutation(n: int, reverse: bool) -> None:
    from dataclasses import replace

    from benchmarks.mps_forward_parity import Case
    from benchmarks.mps_sharded_forward import make_circuit, routed
    from flagquantum.simulation.mps.controlled import routed_cycle_window

    case = Case("qaoa", n, 2, 8)
    gates = gates_for(case)
    if reverse:
        gates[2 * n - 1] = ((n - 1, 0), gates[2 * n - 1][1])
    circuit = make_circuit(case, routed(gates, centered=True), torch.device("cpu"))
    ops = tuple(circuit.to_ir().instructions)
    start = 2 * n - 1
    stop = start + 2 * (n - 2) + 1
    assert routed_cycle_window(ops, n) == range(start, stop)
    assert not routed_cycle_window(ops[: stop - 1], n)
    for i in (n, start, start + n - 2, stop - 1):
        matrix = ops[i].matrix.clone()
        matrix[0, 1] = 1e-12
        bad = replace(ops[i], matrix=matrix)
        assert not routed_cycle_window((*ops[:i], bad, *ops[i + 1 :]), n)
    assert not routed_cycle_window(
        (*ops[:start], ops[start + 1], ops[start], *ops[start + 2 :]), n
    )
    assert not routed_cycle_window((*ops[:start], ops[0], *ops[start:]), n)


def test_auto_cycle_device_and_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps.local import _cycle_rank_enabled

    device = torch.device("cuda:0")
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    monkeypatch.delenv("FQ_MPS_CYCLE_RANK")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda device: "NVIDIA A800-SXM4-80GB"
    )
    assert _cycle_rank_enabled(device, torch.complex64, "gesvd")
    assert _cycle_rank_enabled(device, torch.complex128, "gesvd")
    assert not _cycle_rank_enabled(device, torch.complex128, "gesvdj")
    assert not _cycle_rank_enabled(torch.device("cpu"), torch.complex128, "gesvd")
    with monkeypatch.context() as patch:
        patch.setenv("FQ_MPS_AUTO", "0")
        assert not _cycle_rank_enabled(device, torch.complex128, "gesvd")
        patch.setenv("FQ_MPS_AUTO", "1")
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert not _cycle_rank_enabled(device, torch.complex128, "gesvd")
    assert not _cycle_rank_enabled(device, torch.complex64, "gesvdj")
    assert not _cycle_rank_enabled(torch.device("cpu"), torch.complex64, "gesvd")
    with torch.inference_mode():
        assert not _cycle_rank_enabled(device, torch.complex64, "gesvd")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "NVIDIA H100")
    assert not _cycle_rank_enabled(device, torch.complex64, "gesvd")
    monkeypatch.setenv("FQ_MPS_CYCLE_RANK", "1")
    assert _cycle_rank_enabled(device, torch.complex64, "gesvd")


@torch.no_grad()
def test_auto_cycle_rechecks_prebuilt_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps import local

    case = STRESS[-2]
    gates = gates_for(case)
    circuit = fq.Circuit(case.wires, dtype=torch.complex64)
    for wires, matrix in gates:
        circuit.any(*wires, matrix=matrix, name="prebuilt")
    explicit = run_mps(circuit, max_bond=8)
    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)
    monkeypatch.delenv("FQ_MPS_CYCLE_RANK")
    auto = run_mps(circuit, max_bond=8)
    assert auto.cycle_rank_count == explicit.cycle_rank_count == 7
    assert auto.truncation_records == explicit.truncation_records
    for a, b in zip(auto.tensors, explicit.tensors, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for off in ("0", "off", "false"):
        monkeypatch.setenv("FQ_MPS_CYCLE_RANK", off)
        assert run_mps(circuit, max_bond=8).cycle_rank_count == 0
    monkeypatch.setenv("FQ_MPS_CYCLE_RANK", "auto")
    assert run_mps(circuit, max_bond=8).cycle_rank_count == 7
    gates[case.wires][1][0, 1] = 1e-20
    assert run_mps(circuit, max_bond=8).cycle_rank_count == 0


@torch.no_grad()
def test_precise_cpu_auto_closure(monkeypatch):
    from benchmarks.mps_frozen_inputs import frozen_gates

    case = STRESS[-2]
    c = fq.Circuit(case.wires, dtype=torch.complex64)
    for wires, matrix in frozen_gates(case):
        c.any(*wires, matrix=matrix, name="prebuilt")
    monkeypatch.setenv("FQ_MPS_PRECISE_FORWARD", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    monkeypatch.setenv("FQ_MPS_CYCLE_RANK", "auto")
    state = run_mps(c, max_bond=case.cap)
    assert state.cycle_rank_count == 7
    sites = [x[0] for x in state.tensors]
    assert inner(sites, sites).real == pytest.approx(0.919483841808821, abs=1e-4)
    monkeypatch.setenv("FQ_MPS_CYCLE_RANK", "0")
    assert run_mps(c, max_bond=case.cap).cycle_rank_count == 0


@torch.no_grad()
def test_double_cycle_preserves_capped_trajectory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from benchmarks.mps_forward_parity import dense, flatten
    from benchmarks.mps_frozen_inputs import double_gates
    from flagquantum.simulation.mps import local

    case = STRESS[-2]
    gates = double_gates(case)
    circuit = fq.Circuit(case.wires, dtype=torch.complex128)
    for wires, matrix in gates:
        circuit.any(*wires, matrix=matrix, name="prebuilt")
    monkeypatch.setattr(local, "_auto_enabled", lambda device: True)
    monkeypatch.setenv("FQ_MPS_CYCLE_RANK", "auto")
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "0")
    state = run_mps(circuit, max_bond=case.cap)
    assert state.cycle_rank_count == 7
    assert all(x.dtype == torch.complex128 for x in state.tensors)
    actual = flatten([x[0] for x in state.tensors])
    ideal = dense(case.wires, gates)
    norm = torch.vdot(actual, actual).real.item()
    physical = abs(torch.vdot(actual, ideal).item()) ** 2 / (
        norm * torch.vdot(ideal, ideal).real.item()
    )
    # Independent 90-digit balanced SVD with the same ordered gate bytes.
    assert norm == pytest.approx(0.9194833423835603, abs=1e-10, rel=0)
    assert physical == pytest.approx(0.9092995083001043, abs=1e-11, rel=0)
    gates[case.wires][1][0, 1] = 1e-20
    assert run_mps(circuit, max_bond=case.cap).cycle_rank_count == 0
