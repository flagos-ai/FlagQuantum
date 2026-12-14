"""Ownership and numerical checks for wide CPU gate output reuse."""

import pytest
import torch

from flagquantum.simulation.statevector.cpu_workspace import CPUStateWorkspace
from flagquantum.simulation.statevector.local import _apply_gate_matrix
from flagquantum.simulation.statevector.single_qubit_cpu import (
    apply_single_qubit_matrix_cpu,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_owned_single_qubit_outputs_alternate_without_changing_values(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_CPU_SINGLE_QUBIT_PREALLOCATE_OUTPUT", "1")
    monkeypatch.setenv("FQ_CPU_SINGLE_WIRE_ELEMENTWISE", "0")
    workspace = CPUStateWorkspace()
    state = torch.randn(2, 32, dtype=dtype)
    reference = state.clone()
    initial = state.data_ptr()
    for index, wire in enumerate((0, 4, 2, 1, 3, 4)):
        matrix = torch.randn(2, 2, 2, dtype=dtype)
        reference = apply_single_qubit_matrix_cpu(
            reference, matrix, qubit=wire, n_qubits=5
        )
        state = _apply_gate_matrix(
            state, matrix, (wire,), 5, uses_diagonal_kernel=False, workspace=workspace
        )
        assert torch.equal(state, reference)
        assert (state.data_ptr() == initial) == (index % 2 == 1)


def test_trainable_gate_leaves_spare_and_input_intact() -> None:
    state = torch.randn(1, 16, dtype=torch.complex128)
    matrix = torch.randn(2, 2, dtype=state.dtype, requires_grad=True)
    spare = torch.zeros_like(state)
    workspace = CPUStateWorkspace(spare)
    original = state.clone()
    result = apply_single_qubit_matrix_cpu(
        state, matrix, qubit=1, n_qubits=4, workspace=workspace
    )
    result.real.sum().backward()
    assert matrix.grad is not None
    assert workspace.spare is spare
    assert torch.equal(state, original)
    assert torch.count_nonzero(spare) == 0


def test_interleaved_dense_and_cx_steps_reuse_owned_storage() -> None:
    from flagquantum.simulation.statevector.cx_sequence_cpu import (
        try_apply_buffered_cpu_cx_sequence,
    )
    from flagquantum.simulation.statevector.operations import _apply_matrix

    workspace = CPUStateWorkspace()
    state = torch.randn(1, 1 << 20, dtype=torch.complex128)
    reference = state.clone()
    for wires in ((5, 0, 19), (1,), (12, 7, 4, 6)):
        size = 1 << len(wires)
        matrix = torch.randn(size, size, dtype=state.dtype)
        reference = _apply_matrix(reference, matrix, wires, 20)
        state = _apply_matrix(state, matrix, wires, 20, workspace=workspace)
        assert torch.equal(state, reference)
        expected = try_apply_buffered_cpu_cx_sequence(reference, (0, 11), (18, 5), 20)
        assert expected is not None
        actual = try_apply_buffered_cpu_cx_sequence(
            state, (0, 11), (18, 5), 20, workspace=workspace
        )
        assert actual is state
        assert torch.equal(state, expected)
        reference = expected


def test_wide_program_preserves_caller_input_and_prior_result() -> None:
    import flagquantum as fq

    circuit = fq.Circuit(20, device="cpu", dtype=torch.complex64)
    supplied = torch.zeros(1, 1 << 20, dtype=torch.complex64)
    supplied[0, -1] = 1
    original = supplied.clone()
    circuit._inputs = supplied
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.h(3)
    circuit.h(4)
    circuit.h(5)
    circuit.cx(4, 3)
    circuit.cx(3, 5)
    first = circuit.state(refresh=True)
    expected = first.clone()
    assert not torch.equal(expected, original)
    assert torch.equal(supplied, original)
    assert torch.equal(circuit.state(refresh=True), expected)
    assert torch.equal(first, expected)
    assert torch.equal(supplied, original)
