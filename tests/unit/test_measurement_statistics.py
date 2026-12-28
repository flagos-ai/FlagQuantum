"""Analytic statistics use the backend's original state and qubit order."""

import math

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.statistics import mutual_info, purity, variance

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "method", ["statevector", "density_matrix", "tensor_network", "mps"]
)
def test_bell_pair_with_idle_qubit(method):
    pair = fq.Circuit(3, dtype="complex128").h(2).cx(2, 0)
    options = fq.ExecutionOptions(method=method)
    assert variance(pair, fq.Z(0), options=options).item() == pytest.approx(1)
    assert purity(pair, 2, options=options).item() == pytest.approx(0.5)
    assert purity(pair, (2, 0), options=options).item() == pytest.approx(1)
    assert mutual_info(
        pair, (2, 1), 0, log_base=2, options=options
    ).item() == pytest.approx(2)


def test_correlations_and_incompatible_paulis():
    pair = fq.Circuit(2, dtype="complex128").h(0).cx(0, 1)
    assert variance(pair, fq.Z(0) - fq.Z(1)).item() == pytest.approx(0, abs=1e-12)
    assert variance(pair, fq.Z(0) + fq.Z(1)).item() == pytest.approx(4)
    assert variance(pair, fq.X(0) + 2 * fq.Y(0)).item() == pytest.approx(5)
    assert mutual_info(pair, 0, 1).item() == pytest.approx(2 * math.log(2))
    assert mutual_info(fq.Circuit(2), 0, 1).item() == pytest.approx(0)


def test_analytic_gradients():
    angle = torch.tensor(0.43, dtype=torch.float64, requires_grad=True)
    circuit = fq.Circuit(2, dtype="complex128").ry(0, angle).cx(0, 1)
    value = variance(circuit, fq.Z(0)) + purity(circuit, 0)
    value.sum().backward()
    torch.testing.assert_close(angle.grad, (2 * angle).sin() / 2)


def test_invalid_selections_and_sampling():
    circuit = fq.Circuit(2)
    with pytest.raises(ValueError, match="disjoint"):
        mutual_info(circuit, (0, 1), 1)
    with pytest.raises(ValueError, match="log_base"):
        mutual_info(circuit, 0, 1, log_base=1)
    with pytest.raises(ValueError, match="shots"):
        variance(circuit, fq.Z(0), options=fq.ExecutionOptions(shots=100))


def test_damped_excited_state():
    from flagquantum.core.noise import NoiseModel
    from flagquantum.core.operators.channels import amplitude_damping_channel

    circuit = fq.Circuit(2, dtype="complex128").x(0)
    model = NoiseModel().add(
        "x", amplitude_damping_channel(0.25, dtype=torch.complex128), qubits=0
    )
    assert purity(circuit, 0, noise_model=model).item() == pytest.approx(0.625)
    assert variance(circuit, fq.Z(0), noise_model=model).item() == pytest.approx(0.75)
    assert mutual_info(circuit, 0, 1, noise_model=model).item() == pytest.approx(
        0, abs=1e-12
    )


def test_batch_dimension_is_preserved():
    circuit = (
        fq.Circuit(2, bsz=3).ry(0, torch.tensor([0.0, math.pi / 2, math.pi])).cx(0, 1)
    )
    torch.testing.assert_close(purity(circuit, 0), torch.tensor([1.0, 0.5, 1.0]))
    torch.testing.assert_close(
        variance(circuit, fq.Z(0)), torch.tensor([0.0, 1.0, 0.0])
    )


def test_plain_circuit_with_mid_measurement_is_dynamic() -> None:
    with pytest.raises(ValueError, match="static"):
        purity(fq.Circuit(1).measure(0), 0)
