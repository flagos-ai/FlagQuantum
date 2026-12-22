"""Check exact layout reuse against an independent dense state."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from benchmarks.mps_forward_parity import Case, dense, flatten, gates_for
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.exact_routing import _plan, exact_route
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("pivot", [0, 1, 2, None])
def test_planned_sites_and_restoration(pivot: int | None) -> None:
    gates = tuple(
        Instruction("prebuilt", wires, matrix=gate)
        for wires, gate in gates_for(Case("random", 9, 7, 16, 933))
    )
    route = _plan(gates, 9, 0, pivot)
    order = list(range(9))
    original = actual = 0
    for gate, (swaps, sites) in zip(gates, route.steps, strict=True):
        for i in swaps:
            order[i], order[i + 1] = order[i + 1], order[i]
        assert tuple(order[i] for i in sites) == gate.wires
        if len(sites) == 2:
            assert abs(sites[1] - sites[0]) == 1
            original += 2 * (abs(gate.wires[0] - gate.wires[1]) - 1)
        actual += len(swaps)
    for i in route.restore:
        order[i], order[i + 1] = order[i + 1], order[i]
    assert order == list(range(9))
    assert route.saved == original - actual - len(route.restore)


@pytest.mark.parametrize("n", [8, 9, 10, 11, 12])
@torch.no_grad()
def test_exact_dense_and_rerun(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    cap = 1 << (n // 2)
    gates = gates_for(Case("random", n, 8, cap, 933))
    circuit = fq.Circuit(n, dtype=torch.complex64)
    for wires, gate in gates:
        circuit.any(*wires, matrix=gate, name="prebuilt")
    expected = dense(n, gates)
    totals = []
    for mode in ("1", "0"):
        monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", mode)
        state = run_mps(circuit, max_bond=cap)
        assert (state.saved_routing_swaps > 0) == (mode == "1")
        totals.append(state.saved_routing_swaps + state.local_swap_count)
        assert not state.truncation_records
        actual = flatten([t[0] for t in state.tensors])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert totals[0] == totals[1]


@torch.no_grad()
def test_route_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0")
    gates = (Instruction("cx", (0, 7)),) * 5
    state = MPSState.zero(8, dtype=torch.complex64, config=MPSConfig(max_bond=16))
    assert exact_route(gates, state) is not None
    with torch.enable_grad():
        assert exact_route(gates, state) is None
    for config in (
        MPSConfig(max_bond=15),
        MPSConfig(max_bond=16, cutoff=1e-6),
        MPSConfig(),
    ):
        other = MPSState.zero(8, dtype=torch.complex64, config=config)
        assert exact_route(gates, other) is None
    assert exact_route(gates[:1], state) is None
    assert (
        exact_route((*gates, replace(gates[0], metadata={"is_channel": True})), state)
        is None
    )
    monkeypatch.setattr(state, "_fixed_gate_matrix", lambda name: torch.eye(4))
    assert exact_route(gates, state) is None


@torch.no_grad()
def test_reverse_route_permutes_nonidentical_product_sites(monkeypatch):
    from flagquantum.simulation.mps.exact_routing import run_exact_route

    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "1")
    monkeypatch.setenv("FQ_MPS_REVERSE_ROUTE", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0")
    c = Case("random", 10, 8, 32, 302)
    original = gates_for(c)
    instructions = tuple(
        Instruction("prebuilt", w, matrix=m) for w, m in original
    )
    state = MPSState.zero(10, dtype=torch.complex64, config=MPSConfig(max_bond=32))
    plan = exact_route(instructions, state)
    assert plan is not None and plan.initial != tuple(range(10)) and plan.initial
    assert plan.start == 10
    for (q,), op in original[: plan.start]:
        state.apply_one(op, q)
    run_exact_route(instructions, state, plan)
    actual = flatten([x[0] for x in state.tensors])
    torch.testing.assert_close(actual, dense(10, original), atol=1e-5, rtol=1e-5)
    assert not state.truncation_records
    with pytest.raises(ValueError, match="product input"):
        run_exact_route(instructions, state, plan)


@pytest.mark.parametrize("width", [8, 9, 10, 11, 12])
def test_reverse_route_restores_public_order(width):
    from flagquantum.simulation.mps.exact_routing import _reverse_plan

    topology = tuple(w for w, _ in gates_for(Case("random", width, 8, 64, 934)))
    plan = _reverse_plan(topology, width)
    order = list(plan.initial)
    actual = 0
    for wires, (swaps, sites) in zip(topology, plan.steps, strict=True):
        for bond in swaps:
            order[bond], order[bond + 1] = order[bond + 1], order[bond]
        actual += len(swaps)
        assert tuple(order[q] for q in sites) == wires
        if len(wires) == 2:
            assert abs(sites[0] - sites[1]) == 1
    for bond in plan.restore:
        order[bond], order[bond + 1] = order[bond + 1], order[bond]
    assert order == list(range(width))
    original = sum(2 * (abs(w[0] - w[1]) - 1) for w in topology if len(w) == 2)
    assert plan.saved == original - actual - len(plan.restore)


@torch.no_grad()
def test_reverse_search_auto_and_opt_out(monkeypatch):
    from flagquantum.simulation.mps import exact_routing as routing

    gates = tuple(
        Instruction("prebuilt", w, matrix=m)
        for w, m in gates_for(Case("random", 10, 8, 32, 302))
    )
    state = MPSState.zero(10, dtype=torch.complex64, config=MPSConfig(max_bond=32))
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0")
    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "1")
    monkeypatch.setenv("FQ_MPS_REVERSE_ROUTE", "auto")
    monkeypatch.setattr(routing, "_auto_enabled", lambda device: False)
    old = exact_route(gates, state)
    assert old is not None and not old.initial
    monkeypatch.setattr(routing, "_auto_enabled", lambda device: True)
    new = exact_route(gates, state)
    assert new is not None and new.initial and new.saved > old.saved
    monkeypatch.setenv("FQ_MPS_REVERSE_ROUTE", "0")
    assert exact_route(gates, state) == old
    monkeypatch.setenv("FQ_MPS_REVERSE_ROUTE", "1")
    state.config = MPSConfig(max_bond=31)
    assert exact_route(gates, state) is None
