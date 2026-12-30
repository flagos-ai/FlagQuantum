"""Independent numerical checks for the experimental local qudit simulator."""

import math

import pytest
import torch

from flagquantum.experimental.simulation import QuditCircuit

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_qutrit_bell(dtype: torch.dtype) -> None:
    circuit = QuditCircuit((3, 3), dtype=dtype)
    circuit.fourier(0)
    circuit.sum_gate(0, 1)
    result = circuit.run()
    expected = torch.eye(3, dtype=dtype).flatten() / math.sqrt(3)
    torch.testing.assert_close(result.statevector(), expected)
    torch.testing.assert_close(
        result.probabilities((1,)), expected.real[:1].square().expand(3)
    )
    samples = result.sample(256, seed=42)
    assert torch.equal(samples, result.sample(256, seed=42))
    assert torch.equal(samples[:, 0], samples[:, 1])
    assert set(samples[:, 0].tolist()) == {0, 1, 2}


def test_nonadjacent_reversed_operands() -> None:
    circuit = QuditCircuit((2, 3, 4))
    circuit.shift(1)
    # Local index 0 maps to 5, i.e. wire 2 = 2 and wire 0 = 1.
    circuit.unitary(torch.eye(8).roll(5, 0), (2, 0))
    circuit.clock(2)
    result = circuit.run()
    expected = torch.zeros(24, dtype=torch.complex128)
    expected[18] = -1
    torch.testing.assert_close(result.statevector(), expected)
    assert result.probabilities((2, 0)).argmax().item() == 5
    assert result.sample(1, seed=0).tolist() == [[1, 1, 2]]


def test_rotation_gradient_and_repeated_training() -> None:
    theta = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    circuit = QuditCircuit((2, 3))
    circuit.rxy(1, levels=(0, 2), theta=theta)
    optimizer = torch.optim.SGD([theta], lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        loss = circuit.run().probabilities((1,))[2]
        torch.testing.assert_close(loss, (theta / 2).sin().square())
        loss.backward()
        torch.testing.assert_close(theta.grad, theta.sin() / 2)
        optimizer.step()
    assert theta.item() < 0.7


def test_custom_gate_gradient() -> None:
    angle = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    gate = torch.diag(torch.stack([angle * 0, angle, angle * 0]).mul(1j).exp())
    circuit = QuditCircuit((3,))
    circuit.fourier(0)
    circuit.unitary(gate, (0,))
    circuit.fourier(0)
    circuit.run().probabilities()[0].backward()
    torch.testing.assert_close(angle.grad, -4 * angle.sin() / 9)


def test_invalid_operations() -> None:
    circuit = QuditCircuit((2, 3))
    with pytest.raises(ValueError):
        circuit.sum_gate(0, 1)
    for wires in [(1, 1), (), (-1,), (True,), (2,)]:
        with pytest.raises(ValueError):
            circuit.unitary(torch.eye(3), wires)
    for matrix in [torch.eye(2), torch.ones(3, 3), torch.eye(3) * math.nan]:
        with pytest.raises(ValueError):
            circuit.unitary(matrix, (1,))
    with pytest.raises(ValueError):
        circuit.rxy(1, levels=(0, 0), theta=0.1)
    with pytest.raises(ValueError):
        circuit.run().sample(0, seed=4)


def test_phase_and_gradient_through_fourier() -> None:
    phi = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    circuit = QuditCircuit((3, 2))
    circuit.rxy(0, levels=(0, 2), theta=math.pi / 2, phi=phi)
    circuit.fourier(0)
    result = circuit.run()
    k = torch.arange(3, dtype=torch.float64)
    expected = (1 - 1j * (1j * (phi + 4 * math.pi * k / 3)).exp()) / math.sqrt(6)
    torch.testing.assert_close(result.statevector()[::2], expected)
    result.probabilities((0,))[0].backward()
    torch.testing.assert_close(phi.grad, phi.cos() / 3)


def test_sum_wrap_and_local_rng() -> None:
    circuit = QuditCircuit((3, 2, 3))
    circuit.shift(2)
    circuit.shift(2)
    circuit.shift(0)
    circuit.sum_gate(2, 0)
    rng = torch.random.get_rng_state()
    assert circuit.run().sample(2, seed=9).tolist() == [[0, 0, 2]] * 2
    assert torch.equal(torch.random.get_rng_state(), rng)


def test_recheck_mutable_inputs() -> None:
    gate = torch.eye(3)
    circuit = QuditCircuit((3,))
    circuit.unitary(gate, (0,))
    gate[0, 0] = 0
    with pytest.raises(ValueError, match="unitary"):
        circuit.run()
    angle = torch.tensor(0.2)
    circuit = QuditCircuit((3,))
    circuit.rxy(0, levels=(0, 1), theta=angle)
    angle.fill_(math.inf)
    with pytest.raises(ValueError, match="finite"):
        circuit.run()


@pytest.mark.parametrize("dims", [(), (1,), (2, 0), (True, 3)])
def test_invalid_dimensions(dims: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        QuditCircuit(dims)
