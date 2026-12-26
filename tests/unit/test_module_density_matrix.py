"""Module density-matrix execution and the torch backend alias."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term

pytestmark = pytest.mark.unit

PARAMETERS = torch.tensor([0.3, 0.4], dtype=torch.float64)
TANGENT = torch.ones(2, dtype=torch.float64)


def _build(theta: torch.Tensor) -> fq.Circuit:
    return (
        fq.Circuit(2, dtype=torch.complex128).ry(0, theta[0]).cx(0, 1).ry(1, theta[1])
    )


def _module(backend: str, method: str, observable: str = "z_sum") -> fq.Module:
    hamiltonian = None
    if observable == "hamiltonian":
        hamiltonian = Hamiltonian(
            [pauli_term(1.0, "Z", (0,)), pauli_term(2.0, "Z", (1,))]
        )
    return fq.Module(
        _build,
        2,
        dtype=torch.float64,
        init=PARAMETERS.clone(),
        hamiltonian=hamiltonian,
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend=backend, method=method),
            observable=observable,
            observable_qubits=(0, 1),
        ),
    )


@pytest.mark.parametrize("backend", ["pytorch", "torch", "auto"])
@pytest.mark.parametrize("observable", ["z", "z_sum"])
def test_module_density_matrix_matches_statevector(
    backend: str, observable: str
) -> None:
    density = _module(backend, "density_matrix", observable)
    statevector = _module("pytorch", "statevector", observable)
    value = density()
    expected = statevector()
    torch.testing.assert_close(value, expected, atol=1e-10, rtol=1e-10)
    assert value.shape == expected.shape

    value.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(
        density.parameters_tensor.grad,
        statevector.parameters_tensor.grad,
        atol=1e-10,
        rtol=1e-10,
    )
    assert density.execute().runtime["mode"] == "density_matrix"


@pytest.mark.parametrize("backend", ["pytorch", "torch", "auto"])
def test_module_density_matrix_fq_jvp_matches_statevector(backend: str) -> None:
    density = _module(backend, "density_matrix")
    statevector = _module("pytorch", "statevector")
    density_value, density_product = fq.jvp(
        lambda theta: density(parameters=theta), PARAMETERS, TANGENT
    )
    expected_value, expected_product = fq.jvp(
        lambda theta: statevector(parameters=theta), PARAMETERS, TANGENT
    )
    torch.testing.assert_close(density_value, expected_value, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        density_product, expected_product, atol=1e-10, rtol=1e-10
    )


def test_module_density_matrix_hamiltonian_matches_statevector() -> None:
    density = _module("pytorch", "density_matrix", "hamiltonian")
    statevector = _module("pytorch", "statevector", "hamiltonian")
    torch.testing.assert_close(density(), statevector(), atol=1e-10, rtol=1e-10)


def test_module_torch_backend_is_pytorch_alias() -> None:
    alias = _module("torch", "statevector")
    value = alias()
    assert value is not None
    assert alias.execute().runtime["backend"] == "pytorch"


def test_module_jax_density_matrix_matches_pytorch() -> None:
    pytest.importorskip("jax")
    jax_module = _module("jax", "density_matrix")
    torch_module = _module("pytorch", "density_matrix")
    torch.testing.assert_close(jax_module(), torch_module(), atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.gpu
@pytest.mark.parametrize("observable", ["z", "z_sum"])
def test_module_density_matrix_cuda_complex64_matches_cpu(observable: str) -> None:
    def build(theta: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(2, dtype=torch.complex64, device=theta.device)
            .ry(0, theta[0])
            .cx(0, 1)
            .ry(1, theta[1])
        )

    values = {}
    for device in ("cpu", "cuda"):
        module = fq.Module(
            build,
            2,
            dtype=torch.float32,
            device=device,
            init=torch.tensor([0.3, 0.4], dtype=torch.float32, device=device),
            policy=fq.RuntimePolicy(
                options=fq.ExecutionOptions(method="density_matrix", device=device),
                observable=observable,
                observable_qubits=(0, 1),
            ),
        )
        values[device] = module().detach().cpu()
    torch.testing.assert_close(values["cuda"], values["cpu"], atol=1e-6, rtol=1e-6)
