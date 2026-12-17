"""Check bounded tile planning and the CUDA kernel's ordered semantics."""

from __future__ import annotations

import pytest
import torch

from flagquantum.simulation.statevector.triton_program import (
    _dependency_tile_schedule,
    _dependent_tile_words,
    _matrix_program_steps,
    _MatrixStep,
    _tile_matrix_steps,
)


@pytest.mark.unit
def test_tile_planner_respects_existing_step_boundaries() -> None:
    qubits = ((0,), (0, 4), (4,), (4, 6), (6,), (0, 5), (0, 4, 6), (1,))
    steps: tuple[tuple[_MatrixStep, int, int], ...] = (
        ("single_qubit_region", 0, 1),
        ("matrix", 1, 2),
        ("single_qubit_region", 2, 3),
        ("matrix", 3, 4),
        ("single_qubit_region", 4, 5),
        ("matrix", 5, 6),
        ("matrix", 6, 7),
        ("single_qubit_region", 7, 8),
    )

    assert tuple(_tile_matrix_steps(steps, qubits)) == (
        ("amplitude_tile", 0, 5),
        *steps[5:],
    )


@pytest.mark.unit
def test_tile_planner_keeps_the_word_length_bounded() -> None:
    qubits = ((2, 0),) * 10
    steps: tuple[tuple[_MatrixStep, int, int], ...] = tuple(
        ("matrix", i, i + 1) for i in range(len(qubits))
    )
    assert tuple(_tile_matrix_steps(steps, qubits)) == (
        ("amplitude_tile", 0, 8),
        *steps[8:],
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.parametrize("active", [(0, 1), (0, 6), (0, 3, 6), (4, 5, 6)])
@pytest.mark.parametrize("runtime_gates", [False, True])
def test_register_tile_matches_ordered_dense_gates(
    active: tuple[int, ...], runtime_gates: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.amplitude_tile import (
        launch_amplitude_tile,
    )
    from flagquantum.simulation.kernels.triton.statevector.program import launch_matrix

    generator = torch.Generator(device="cuda").manual_seed(68421)
    state = torch.randn(
        1, 128, device="cuda", dtype=torch.complex64, generator=generator
    )
    first, second = active[:2]
    third = active[-1]
    qubits = ((first,), (second, first), (first, third), (third,), (third, first))

    def unitary(dim: int) -> torch.Tensor:
        return torch.linalg.qr(
            torch.randn(
                dim, dim, dtype=state.dtype, device=state.device, generator=generator
            )
        ).Q.contiguous()

    cx = torch.eye(4, dtype=state.dtype, device=state.device)[[0, 1, 3, 2]]
    diagonal = torch.diag(
        torch.exp(1j * torch.tensor([0.3, -0.3, -0.3, 0.3], device=state.device))
    )
    matrices = (unitary(2), cx, diagonal, unitary(2), unitary(4))
    names = ("", "cx", "rzz", "", "")

    actual = launch_amplitude_tile(
        state, matrices, qubits, names, runtime_gates=runtime_gates
    )
    expected = state
    for matrix, wires in zip(matrices, qubits, strict=True):
        expected = launch_matrix(expected, matrix, wires)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.unit
def test_dependency_tile_recovers_interleaved_words_without_crossing_dependencies() -> (
    None
):
    qubits = ((0,), (4,), (0, 1), (4, 5), (1,), (5,), (0, 1), (4, 5))
    names = ("ry", "ry", "cx", "cx", "rx", "rx", "cz", "cz")
    steps = tuple(
        _matrix_program_steps(qubits, names, n_qubits=24, cuda=True, gradients=False)
    )

    plan = _dependency_tile_schedule(steps, qubits, names, 24)

    assert plan.order == (0, 2, 4, 6, 1, 3, 5, 7)
    assert plan.steps == (("amplitude_tile", 0, 4), ("amplitude_tile", 4, 8))


@pytest.mark.unit
def test_dependency_tiles_keep_predecessors_through_width_conflicts() -> None:
    qubits = ((0, 1), (4,), (1, 2), (2, 3), (0,), (2,), (0, 1), (4,))
    names = ("cx", "rx", "cz", "cx", "rx", "ry", "cz", "ry")
    words = tuple(_dependent_tile_words(qubits, names, 24))

    assert words[0] == (0, 2, 4, 6)
    order = tuple(index for word in words for index in word)
    assert order.index(3) < order.index(5)
    assert sorted(order) == list(range(len(qubits)))
    for wire in range(5):
        assert [index for index in order if wire in qubits[index]] == [
            index for index, operands in enumerate(qubits) if wire in operands
        ]
