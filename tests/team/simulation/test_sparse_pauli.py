"""Compare sparse Heisenberg operators to independent dense gate products."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan

pytest.importorskip("numpy")

_DEVICES = [
    pytest.param("cpu", marks=pytest.mark.unit),
    pytest.param("cuda", marks=pytest.mark.gpu),
]


def _matrix(word: str) -> torch.Tensor:
    matrices = {
        "I": [[1, 0], [0, 1]],
        "X": [[0, 1], [1, 0]],
        "Z": [[1, 0], [0, -1]],
        "Y": [[0, -1j], [1j, 0]],
    }
    result = torch.ones((1, 1), dtype=torch.complex128)
    for c in word:
        result = torch.kron(result, torch.tensor(matrices[c], dtype=result.dtype))
    return result


def _operator(terms: dict[str, float]) -> torch.Tensor:
    return torch.stack([value * _matrix(word) for word, value in terms.items()]).sum(0)


@pytest.mark.parametrize("device", _DEVICES)
def test_mixed_adjoint_against_dense(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")

    def circuit(index: int) -> fq.Circuit:
        c = fq.Circuit(2)
        for q in range(2):
            if index & (2 >> q):
                c.x(q)
        return (
            c.h(0)
            .ry(1, 0.25)
            .t(0)
            .cx(1, 0)
            .rxx(0, 1, 0.91)
            .tdg(1)
            .rx(0, -0.41)
            .ryy(1, 0, -0.3)
            .rz(1, 0.8)
            .iswap(0, 1)
            .rzz(0, 1, 0.35)
            .phase(0, 0.41)
            .dcx(1, 0)
            .sdg(1)
        )

    unitary = torch.stack([circuit(i).state().reshape(-1) for i in range(4)], dim=1).to(
        torch.complex128
    )
    plan = SparsePauliPlan(circuit(0).to_ir(), device=device)
    for letters in itertools.product("IXYZ", repeat=2):
        word = "".join(letters)
        result = plan.readout(word, return_terms=True)
        assert result.terms is not None and result.discarded_l1 == 0
        expected = unitary.mH @ _matrix(word) @ unitary
        torch.testing.assert_close(
            _operator(result.terms), expected, rtol=1e-5, atol=1e-5
        )
        assert result.expectation == pytest.approx(expected[0, 0].real.item(), abs=1e-5)
        approx = plan.readout(word, max_terms=3, cutoff=0.03, return_terms=True)
        assert approx.terms is not None and approx.term_count <= 3
        error = torch.linalg.matrix_norm(
            _operator(result.terms) - _operator(approx.terms), ord=2
        )
        assert error <= approx.discarded_l1 + 1e-12


@pytest.mark.parametrize("device", _DEVICES)
def test_cancellation_budget_and_top_wire(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    cancel = SparsePauliPlan(
        fq.Circuit(1).ry(0, 0.3).ry(0, -0.3).to_ir(), device=device
    )
    assert cancel.readout("X", return_terms=True).terms == pytest.approx(
        {"X": 1.0}, abs=1e-14
    )
    plan = SparsePauliPlan(fq.Circuit(32).ry(31, 0.1).to_ir(), device=device)
    word = "I" * 31 + "X"
    exact = plan.readout(word)
    assert exact.expectation == pytest.approx(math.sin(0.1))
    approx = plan.readout(word, max_terms=1, error_budget=0.1)
    assert approx.expectation == 0 and approx.discarded_l1 == pytest.approx(
        math.sin(0.1)
    )
    with pytest.raises(CapabilityError, match="budget"):
        plan.readout(word, cutoff=0.2, error_budget=0.05)
    assert plan.readout(word, cutoff=2).term_count == 0
    assert plan.readout("I" * 32).expectation == 1.0


@pytest.mark.unit
def test_reject_invalid_inputs() -> None:
    with pytest.raises(CapabilityError):
        SparsePauliPlan(fq.Circuit(33).to_ir())
    with pytest.raises(CapabilityError):
        SparsePauliPlan(fq.Circuit(3).ccx(0, 1, 2).to_ir())
    plan = SparsePauliPlan(fq.Circuit(1).to_ir())
    assert plan.readout("Z").expectation == 1
    with pytest.raises(ValidationError):
        plan.readout("X", max_terms=0)
    with pytest.raises(ValidationError):
        plan.readout("X", cutoff=float("nan"))
    with pytest.raises(ValidationError):
        plan.readout("A")


@pytest.mark.parametrize("device", _DEVICES)
def test_adaptive_budget_and_multiqubit_generator(device: str) -> None:
    if device == "cuda":
        pytest.importorskip("cupy")
    # R_XYZ(theta) implemented in canonical gates by a parity ladder.
    theta = 0.04
    c = (
        fq.Circuit(3)
        .h(0)
        .sdg(1)
        .h(1)
        .cx(0, 2)
        .cx(1, 2)
        .rz(2, theta)
        .cx(1, 2)
        .cx(0, 2)
        .h(1)
        .s(1)
        .h(0)
    )
    plan = SparsePauliPlan(c.to_ir(), device=device)
    result = plan.readout("ZII", return_terms=True)
    assert result.terms == pytest.approx(
        {"ZII": math.cos(theta), "YYZ": math.sin(theta)}
    )
    approx = plan.readout("ZII", error_budget=0.05)
    assert approx.term_count == 1
    assert approx.discarded_l1 == pytest.approx(math.sin(theta))
    assert plan.readout("ZII", error_budget=0.01).term_count == 2


@pytest.mark.unit
def test_custom_matrix_cannot_be_mistaken_for_named_gate() -> None:
    from flagquantum.core.ir import Instruction

    ir = fq.CircuitIR(
        n_wires=1, instructions=(Instruction("x", (0,), matrix=torch.eye(2)),)
    )
    with pytest.raises(CapabilityError, match="static named gate"):
        SparsePauliPlan(ir)
