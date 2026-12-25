"""Check exact layout reuse against an independent dense state."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.exact_routing import _plan, exact_route
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit

Gate = tuple[tuple[int, ...], torch.Tensor]


def _gates(wires: int, depth: int, seed: int) -> list[Gate]:
    rng = torch.Generator().manual_seed(seed)
    eye = torch.eye(2, dtype=torch.complex64)
    exchange = torch.tensor(
        [[0, 1], [1, 0]],
        dtype=torch.complex64,
    )
    cx = torch.block_diag(eye, exchange)
    result: list[Gate] = []
    for layer in range(depth):
        for wire in range(wires):
            angle_y, angle_z = torch.randn(2, generator=rng) / 2
            ry = torch.stack(
                [
                    angle_y.cos(),
                    -angle_y.sin(),
                    angle_y.sin(),
                    angle_y.cos(),
                ]
            ).reshape(2, 2)
            rz = torch.diag(
                torch.stack(
                    [
                        (-1j * angle_z).exp(),
                        (1j * angle_z).exp(),
                    ]
                )
            )
            result.append(((wire,), (rz @ ry.to(torch.complex64)).contiguous()))
        order = torch.randperm(wires, generator=rng).tolist()
        for position in range(layer % 2, wires - 1, 2):
            result.append(((order[position], order[position + 1]), cx))
    return result


def _dense(wires: int, gates: list[Gate]) -> torch.Tensor:
    state = torch.zeros([2] * wires, dtype=torch.complex128)
    state.flatten()[0] = 1
    for targets, matrix in gates:
        axes = list(targets) + [q for q in range(wires) if q not in targets]
        updated = matrix.to(torch.complex128) @ state.permute(axes).reshape(
            2 ** len(targets), -1
        )
        state = updated.reshape([2] * wires).permute(
            [axes.index(q) for q in range(wires)]
        )
    return state.flatten()


def _metrics(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    actual = actual.to(torch.complex128)
    actual_norm2 = torch.vdot(actual, actual).real
    expected_norm2 = torch.vdot(expected, expected).real
    overlap = torch.vdot(expected, actual).abs().square()
    fidelity = float((overlap / (expected_norm2 * actual_norm2)).real)
    return fidelity, float((actual_norm2 - expected_norm2).abs())


@pytest.mark.parametrize("pivot", [0, 1, 2, None])
def test_planned_sites_and_restoration(pivot: int | None) -> None:
    gates = tuple(
        Instruction("prebuilt", targets, matrix=matrix)
        for targets, matrix in _gates(9, 8, 933)
    )
    route = _plan(gates, 9, 0, pivot)
    order = list(range(9))
    original = actual = 0
    for gate, (swaps, sites) in zip(gates, route.steps, strict=True):
        for bond in swaps:
            order[bond], order[bond + 1] = order[bond + 1], order[bond]
        assert tuple(order[site] for site in sites) == gate.wires
        if len(sites) == 2:
            assert abs(sites[1] - sites[0]) == 1
            original += 2 * (abs(gate.wires[0] - gate.wires[1]) - 1)
        actual += len(swaps)
    for bond in route.restore:
        order[bond], order[bond + 1] = order[bond + 1], order[bond]
    assert order == list(range(9))
    assert route.saved == original - actual - len(route.restore)


@pytest.mark.parametrize("wires", [8, 9, 10, 11, 12])
@torch.no_grad()
def test_exact_dense_and_cached_rerun(
    wires: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_MPS_AUTO", "0")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    monkeypatch.delenv("FQ_MPS_FIXED_RANK_QR", raising=False)
    cap = 1 << (wires // 2)
    gates = _gates(wires, 8, 933)
    circuit = fq.Circuit(wires, dtype=torch.complex64)
    for targets, matrix in gates:
        circuit.any(*targets, matrix=matrix, name="prebuilt")
    expected = _dense(wires, gates)
    totals = []
    for mode in ("1", "0"):
        monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", mode)
        state = run_mps(circuit, max_bond=cap)
        assert (state.saved_routing_swaps > 0) == (mode == "1")
        assert not state.truncation_records
        fidelity, norm_error = _metrics(state.to_statevector()[0], expected)
        assert abs(fidelity - 1) <= 1e-5
        assert norm_error <= 1e-4
        totals.append(state.saved_routing_swaps + state.local_swap_count)
    assert totals[0] == totals[1]


@torch.no_grad()
def test_native_parametric_gates_and_arbitrary_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_MPS_AUTO", "0")
    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    circuit = fq.Circuit(8, dtype=torch.complex64)
    circuit.ry(0, theta=0.37)
    circuit.cx(0, 7)
    circuit.cz(7, 3)
    circuit.cx(7, 0)
    circuit.cz(3, 7)
    circuit.ry(5, theta=-0.21)
    circuit.rz(5, theta=0.44)
    instructions = circuit.to_ir().instructions
    gates = [
        (
            gate.wires,
            gate_matrix(
                gate,
                bsz=1,
                device="cpu",
                dtype=torch.complex64,
            ),
        )
        for gate in instructions
    ]
    state = run_mps(circuit, max_bond=16)
    assert state.saved_routing_swaps > 0
    fidelity, norm_error = _metrics(state.to_statevector()[0], _dense(8, gates))
    assert abs(fidelity - 1) <= 1e-5
    assert norm_error <= 1e-4

    prefix = Instruction(
        "prebuilt",
        (0, 1, 2),
        matrix=torch.eye(8, dtype=torch.complex64),
        metadata={"opaque": True},
    )
    routed = (prefix, *instructions[1:])
    route_state = MPSState.zero(
        8,
        dtype=torch.complex64,
        config=MPSConfig(max_bond=16),
    )
    route = exact_route(routed, route_state)
    assert route is not None
    assert route.start == 1


@torch.no_grad()
def test_exact_route_policy_and_input_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_MPS_AUTO", "0")
    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "1")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    cfg = MPSConfig(max_bond=16)
    state = MPSState.zero(8, dtype=torch.complex64, config=cfg)
    cx = Instruction("cx", (0, 7))
    gates = (cx,) * 5
    assert exact_route(gates, state) is not None

    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "auto")
    assert exact_route(gates, state) is None
    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "0")
    assert exact_route(gates, state) is None
    monkeypatch.setenv("FQ_MPS_EXACT_ROUTE", "1")

    with torch.enable_grad():
        assert exact_route(gates, state) is None
    assert exact_route(gates[:1], state) is None

    for other in (
        MPSState.zero(8, dtype=torch.complex64, config=MPSConfig(max_bond=15)),
        MPSState.zero(8, dtype=torch.complex64, config=MPSConfig()),
        MPSState.zero(
            8,
            dtype=torch.complex64,
            config=MPSConfig(max_bond=16, cutoff=1e-6),
        ),
        MPSState.zero(
            8,
            bsz=2,
            dtype=torch.complex64,
            config=cfg,
        ),
        MPSState.zero(8, dtype=torch.complex128, config=cfg),
    ):
        assert exact_route(gates, other) is None

    entangled = MPSState.zero(8, dtype=torch.complex64, config=cfg)
    hadamard = torch.tensor(
        [[1, 1], [1, -1]],
        dtype=torch.complex64,
    ) / math.sqrt(2)
    entangled.apply_one(hadamard, 0)
    entangled.apply_two(entangled._fixed_gate_matrix("cx"), 0)
    assert exact_route(gates, entangled) is None

    bad_prebuilt = Instruction(
        "prebuilt",
        (0, 7),
        matrix=torch.eye(4, dtype=torch.complex64),
    )
    wrong_shape = Instruction(
        "prebuilt",
        (0, 7),
        matrix=torch.eye(4, dtype=torch.complex64),
    )
    object.__setattr__(wrong_shape, "matrix", torch.eye(3, dtype=torch.complex64))
    non_tensor = Instruction(
        "prebuilt",
        (0, 7),
        matrix=torch.eye(4, dtype=torch.complex64),
    )
    object.__setattr__(non_tensor, "matrix", [1, 2, 3])
    matrix_guards = (
        (wrong_shape,),
        (non_tensor,),
        (
            Instruction(
                "prebuilt",
                (0, 7),
                matrix=torch.eye(4, dtype=torch.complex64, requires_grad=True),
            ),
        ),
        (
            replace(
                bad_prebuilt,
                matrix=torch.eye(4, dtype=torch.complex64).to_sparse(),
            ),
        ),
    )
    for invalid in matrix_guards:
        assert exact_route((invalid[0], *gates[1:]), state) is None

    static_parameters = Instruction(
        "prebuilt",
        (0, 7),
        params={"label": 0.5},
        matrix=torch.eye(4, dtype=torch.complex64),
    )
    assert exact_route((static_parameters, *gates[1:]), state) is not None

    dynamic_parameters = Instruction(
        "prebuilt",
        (0, 7),
        matrix=torch.eye(4, dtype=torch.complex64),
    )
    object.__setattr__(dynamic_parameters, "parameter_slots", (0,))
    unknown_native_parameters = Instruction(
        "ry",
        (0,),
        params={"theta": 0.25, "extra": 0.5},
    )
    instruction_guards = (
        replace(cx, metadata={"is_channel": True}),
        dynamic_parameters,
        unknown_native_parameters,
        Instruction("cx", (0, 8)),
    )
    for invalid in instruction_guards:
        assert exact_route((gates[0], invalid, *gates[2:]), state) is None

    tampered = MPSState.zero(8, dtype=torch.complex64, config=cfg)
    monkeypatch.setattr(
        tampered,
        "_fixed_gate_matrix",
        lambda name: torch.eye(4, dtype=torch.complex64),
    )
    assert exact_route(gates, tampered) is None

    state.saved_routing_swaps = 11
    copied = state.copy()
    assert copied.saved_routing_swaps == 11
