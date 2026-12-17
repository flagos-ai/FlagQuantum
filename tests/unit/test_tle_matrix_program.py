"""Numerical conformance of the TLE autograd boundary using a CPU substitute."""

import pytest
import torch

from flagquantum.simulation.statevector.triton import program as triton_program

pytestmark = pytest.mark.unit


def reference(state, matrix, wires):
    n = state.numel().bit_length() - 1
    order = (*wires, *(w for w in range(n) if w not in wires))
    inverse = tuple(order.index(w) for w in range(n))
    columns = state.reshape((2,) * n).permute(order).reshape(matrix.shape[0], -1)
    return (matrix @ columns).reshape((2,) * n).permute(inverse).reshape_as(state)


@pytest.mark.parametrize("wires", [(0,), (2,), (2, 0), (0, 2), (2, 1, 0)])
def test_complex_state_and_matrix_vjp(monkeypatch, wires):
    """Exercise the custom backward independently of a Triton compiler."""
    monkeypatch.setattr(triton_program, "_launch", reference)
    generator = torch.Generator().manual_seed(71)
    state = torch.randn(
        1, 8, dtype=torch.complex64, generator=generator
    ).requires_grad_()
    matrix = torch.randn(
        2 ** len(wires), 2 ** len(wires), dtype=torch.complex64, generator=generator
    ).requires_grad_()
    weight = torch.randn(1, 8, dtype=torch.complex64, generator=generator)
    actual = triton_program._ApplyMatrix.apply(state, matrix, wires)
    expected = reference(state, matrix, wires)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad((actual * weight).real.sum(), (state, matrix))
    expected_grads = torch.autograd.grad(
        (expected * weight).real.sum(), (state, matrix)
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("rotation_wire", [0, 2])
def test_rz_cx_ry_cx_fusion_dispatch(monkeypatch, rotation_wire):
    calls = []

    def launch(state, matrix, wires):
        calls.append(wires)
        return reference(state, matrix, wires)

    def fused_launch(state, rz, ry, rz_qubit, control, target):
        calls.append("fused")
        state = reference(state, rz, (rz_qubit,))
        state = reference(state, cx, (control, target))
        state = reference(state, ry, (target,))
        return reference(state, cx, (control, target))

    monkeypatch.setattr(triton_program, "_launch", launch)
    monkeypatch.setattr(triton_program, "_launch_rz_cx_ry_cx", fused_launch)
    from flagquantum.simulation.matrices import GATE_MAT_DICT

    control, target = 2, 0
    rz = GATE_MAT_DICT["rz"](torch.tensor([0.31])).to(torch.complex64).reshape(2, 2)
    ry = GATE_MAT_DICT["ry"](torch.tensor([0.72])).to(torch.complex64).reshape(2, 2)
    cx = GATE_MAT_DICT["cx"].to(torch.complex64)
    matrices = (ry, rz, cx, ry, cx, ry)
    wires = (
        (control,),
        (rotation_wire,),
        (control, target),
        (target,),
        (control, target),
        (control,),
    )
    names = ("ry", "rz", "cx", "ry", "cx", "ry")
    options = {"qubits": wires, "n_qubits": 3, "device": "cpu"}
    expected = triton_program.evolve_matrix_program(matrices, **options)
    calls.clear()
    actual = triton_program.evolve_matrix_program(matrices, gate_names=names, **options)
    assert calls == [(control,), "fused", (control,)]
    torch.testing.assert_close(actual, expected)

    matrices = (*matrices[:3], ry.requires_grad_(), *matrices[4:])
    calls.clear()
    training = triton_program.evolve_matrix_program(
        matrices, gate_names=names, **options
    )
    assert calls == list(wires)
    assert torch.autograd.grad(training.real.sum(), ry)[0].shape == (2, 2)


def test_multiple_gate_parameter_gradients(monkeypatch):
    monkeypatch.setattr(triton_program, "_launch", reference)
    angles = torch.tensor([0.37, -0.62], requires_grad=True)
    matrices = tuple(
        torch.stack(
            (torch.stack((a.cos(), -a.sin())), torch.stack((a.sin(), a.cos())))
        ).to(torch.complex64)
        for a in angles
    )
    state = triton_program.evolve_matrix_program(
        matrices, qubits=((2,), (0,)), n_qubits=3, device="cpu"
    )
    loss = state[0, 5].abs().square()
    gradient = torch.autograd.grad(loss, angles)[0]
    a, b = angles.detach()
    expected = torch.stack(
        (
            2 * a.sin() * a.cos() * b.sin().square(),
            2 * b.sin() * b.cos() * a.sin().square(),
        )
    )
    torch.testing.assert_close(gradient, expected)
