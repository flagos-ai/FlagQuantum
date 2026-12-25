"""Commuting-wave scheduling must reorder only mathematically safe gates."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.executors.mps.scheduling import (
    plan_mps_forward_schedule,
)
from flagquantum.simulation.gate_matrix import gate_matrix

pytestmark = pytest.mark.unit


def _apply_dense(
    state: torch.Tensor, wires: tuple[int, ...], matrix: torch.Tensor
) -> torch.Tensor:
    if len(wires) == 1:
        moved = state.movedim(wires[0], -1)
        updated = torch.einsum("oi,...i->...o", matrix, moved.reshape(-1, 2))
        return updated.reshape(moved.shape).movedim(-1, wires[0])
    left, right = wires
    moved = state.movedim((left, right), (-2, -1))
    updated = torch.einsum("oi,...i->...o", matrix, moved.reshape(-1, 4))
    return updated.reshape(moved.shape).movedim((-2, -1), (left, right))


def test_diagonal_chain_preserves_its_contiguous_bond_sweep_on_one_rank() -> None:
    circuit = fq.Circuit(8)
    for wire in range(8):
        circuit.rx(wire, 0.13 * (wire + 1))
    for wire in range(7):
        circuit.rzz(wire, wire + 1, 0.17 * (wire + 1))
    instructions = ensure_circuit_ir(circuit).instructions

    schedule = plan_mps_forward_schedule(instructions, ownership=(tuple(range(8)),))

    assert schedule.wave_count == 2
    assert schedule.instruction_order == tuple(range(len(instructions)))
    assert schedule.reordered_instruction_count == 0


def test_diagonal_chain_pipelines_rank_local_sweeps_before_boundaries() -> None:
    circuit = fq.Circuit(8)
    for wire in range(8):
        circuit.rx(wire, 0.13 * (wire + 1))
    for wire in range(7):
        circuit.rzz(wire, wire + 1, 0.17 * (wire + 1))
    instructions = ensure_circuit_ir(circuit).instructions
    ownership = ((0, 1, 2, 3), (4, 5, 6, 7))

    schedule = plan_mps_forward_schedule(
        instructions,
        ownership=ownership,
    )

    assert schedule.wave_count == 2
    assert schedule.instruction_order[:8] == tuple(range(8))
    # Rank-local bonds remain in their original left-to-right order. The one
    # boundary bond follows both complete local sweeps.
    assert schedule.instruction_order[8:] == (8, 9, 10, 12, 13, 14, 11)
    assert schedule.reordered_instruction_count > 0


def test_boundary_gates_are_packed_into_disjoint_rank_pair_rounds() -> None:
    circuit = fq.Circuit(8, dtype=torch.complex128)
    for wire in range(7):
        phase = torch.randn(4, dtype=torch.float64)
        circuit.any(
            wire,
            wire + 1,
            matrix=torch.diag(torch.exp(1j * phase)),
            name="prebuilt",
        )
    instructions = ensure_circuit_ir(circuit).instructions
    ownership = tuple((wire,) for wire in range(8))

    schedule = plan_mps_forward_schedule(instructions, ownership=ownership)

    # Even boundaries use disjoint rank pairs and run first; odd boundaries
    # share a rank with the preceding round and run second.
    assert schedule.instruction_order == (0, 2, 4, 6, 1, 3, 5)


def test_overlapping_noncommuting_gates_keep_their_input_order() -> None:
    circuit = fq.Circuit(8)
    for wire in range(7):
        circuit.rxx(wire, wire + 1, 0.11 * (wire + 1))
    instructions = ensure_circuit_ir(circuit).instructions

    schedule = plan_mps_forward_schedule(instructions)

    assert schedule.instruction_order == tuple(range(7))
    assert schedule.wave_count == 7


def test_prebuilt_diagonal_proof_is_exact_after_mutation() -> None:
    diagonal = torch.diag(torch.tensor([1, 1j, -1j, 1], dtype=torch.complex64))
    circuit = fq.Circuit(3)
    circuit.any(0, 1, matrix=diagonal, name="prebuilt")
    circuit.any(1, 2, matrix=diagonal, name="prebuilt")
    instructions = ensure_circuit_ir(circuit).instructions

    initial = plan_mps_forward_schedule(instructions)
    assert initial.wave_count == 1
    assert initial.instruction_order == (0, 1)

    diagonal[0, 1] = 1.0e-7
    mutated = plan_mps_forward_schedule(instructions)
    assert mutated.wave_count == 2
    assert mutated.instruction_order == (0, 1)


def test_reordered_evolution_matches_independent_dense_reference() -> None:
    generator = torch.Generator().manual_seed(20261225)
    n_qubits = 6
    circuit = fq.Circuit(n_qubits, dtype=torch.complex128)
    # Put a disjoint one-site gate after an entangler on wires 0 and 1. The
    # scheduler moves this wave-zero gate ahead of the entangler.
    circuit.rx(0, 0.17)
    circuit.rx(1, -0.23)
    circuit.rxx(0, 1, 0.31)
    circuit.rx(5, 0.11)
    for wire in range(n_qubits):
        angle = float(torch.randn((), generator=generator))
        circuit.rx(wire, angle)
    for wire in range(n_qubits - 1):
        phase = torch.randn(4, dtype=torch.float64, generator=generator)
        circuit.any(
            wire,
            wire + 1,
            matrix=torch.diag(torch.exp(1j * phase)),
            name="prebuilt",
        )
    for wire in range(n_qubits):
        angle = float(torch.randn((), generator=generator))
        circuit.ry(wire, angle)
    instructions = ensure_circuit_ir(circuit).instructions
    schedule = plan_mps_forward_schedule(instructions)
    assert schedule.reordered

    initial = torch.zeros((2,) * n_qubits, dtype=torch.complex128)
    initial[(0,) * n_qubits] = 1
    original = initial
    reordered = initial
    for instruction in instructions:
        matrix = gate_matrix(
            instruction,
            bsz=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )
        matrix = matrix.reshape(matrix.shape[-2:])
        original = _apply_dense(original, instruction.wires, matrix)
    for index in schedule.instruction_order:
        instruction = instructions[index]
        matrix = gate_matrix(
            instruction,
            bsz=1,
            device=torch.device("cpu"),
            dtype=torch.complex128,
        )
        matrix = matrix.reshape(matrix.shape[-2:])
        reordered = _apply_dense(reordered, instruction.wires, matrix)

    torch.testing.assert_close(reordered, original, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "reason",
    ["empty", "single", "channel", "wrong_matrix_shape", "non_tensor_matrix"],
)
def test_degenerate_and_unproved_inputs_remain_in_input_order(reason: str) -> None:
    if reason == "empty":
        instructions = ()
    elif reason == "single":
        instructions = ensure_circuit_ir(fq.Circuit(2).rzz(0, 1, 0.2)).instructions
    else:
        instruction = ensure_circuit_ir(fq.Circuit(2).rzz(0, 1, 0.2)).instructions[0]
        if reason == "channel":
            instructions = (
                instruction.__class__(
                    instruction.name,
                    instruction.wires,
                    params=instruction.params,
                    metadata={"is_channel": True},
                ),
            )
        elif reason == "wrong_matrix_shape":
            malformed = object.__new__(instruction.__class__)
            object.__setattr__(malformed, "name", "prebuilt")
            object.__setattr__(malformed, "wires", (0, 1))
            object.__setattr__(malformed, "params", {})
            object.__setattr__(
                malformed,
                "matrix",
                torch.eye(2, dtype=torch.complex64),
            )
            object.__setattr__(malformed, "metadata", {})
            instructions = (malformed,)
        else:
            malformed = object.__new__(instruction.__class__)
            object.__setattr__(malformed, "name", "prebuilt")
            object.__setattr__(malformed, "wires", (0, 1))
            object.__setattr__(malformed, "params", {})
            object.__setattr__(malformed, "matrix", [[1, 0], [0, 1]])
            object.__setattr__(malformed, "metadata", {})
            instructions = (malformed,)

    schedule = plan_mps_forward_schedule(instructions)

    assert schedule.instruction_order == tuple(range(len(instructions)))
