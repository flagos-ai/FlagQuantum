"""JAX density-matrix execution for noiseless unitary circuits."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term
from flagquantum.core.measurement import expectation
from flagquantum.core.operators.observable import Z
from flagquantum.errors import CapabilityError

pytest.importorskip("jax")

pytestmark = [pytest.mark.unit, pytest.mark.jax]

PARAMETERS = torch.tensor([0.3, 0.2], dtype=torch.float64)
TANGENT = torch.tensor([1.0, 0.0], dtype=torch.float64)


def _build(theta: torch.Tensor) -> fq.Circuit:
    return (
        fq.Circuit(2, dtype=torch.complex128).ry(0, theta[0]).cx(0, 1).ry(1, theta[1])
    )


@pytest.mark.parametrize(
    ("precision", "dtype"),
    [("complex64", torch.complex64), ("complex128", torch.complex128)],
)
def test_jax_density_state_matches_pytorch(precision: str, dtype: torch.dtype) -> None:
    circuit = fq.Circuit(2, dtype=dtype).ry(0, 0.3).cx(0, 1).rz(1, 0.2)
    options = dict(
        method="density_matrix",
        precision=precision,
    )
    jax_result = fq.run(circuit, options=fq.ExecutionOptions(backend="jax", **options))
    torch_result = fq.run(
        circuit, options=fq.ExecutionOptions(backend="pytorch", **options)
    )
    tolerance = 1e-12 if precision == "complex128" else 1e-5
    torch.testing.assert_close(
        jax_result.state,
        torch_result.state,
        atol=tolerance,
        rtol=tolerance,
    )
    assert jax_result.state.shape == (1, 4, 4)
    assert jax_result.runtime["simulation_engine"] == "jax_density_matrix"
    assert jax_result.runtime["mode"] == "density_matrix"

    jax_expectation = fq.run(
        circuit,
        options=fq.ExecutionOptions(backend="jax", **options),
        outputs=[expectation(Z(0))],
    ).expectations[0]
    torch_expectation = fq.run(
        circuit,
        options=fq.ExecutionOptions(backend="pytorch", **options),
        outputs=[expectation(Z(0))],
    ).expectations[0]
    torch.testing.assert_close(
        jax_expectation, torch_expectation, atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("observable", ["z", "z_sum", "hamiltonian"])
def test_jax_module_density_matches_pytorch(observable: str) -> None:
    hamiltonian = None
    if observable == "hamiltonian":
        hamiltonian = Hamiltonian(
            [pauli_term(1.0, "Z", (0,)), pauli_term(2.0, "Z", (1,))]
        )

    def module(backend: str) -> fq.Module:
        return fq.Module(
            _build,
            2,
            dtype=torch.float64,
            init=PARAMETERS.clone(),
            hamiltonian=hamiltonian,
            policy=fq.RuntimePolicy(
                options=fq.ExecutionOptions(backend=backend, method="density_matrix"),
                observable=observable,
                observable_qubits=(0, 1),
            ),
        )

    jax_module = module("jax")
    torch_module = module("pytorch")
    jax_value = jax_module()
    torch_value = torch_module()
    torch.testing.assert_close(jax_value, torch_value, atol=1e-10, rtol=1e-10)

    jax_module.parameters_tensor.grad = None
    torch_module.parameters_tensor.grad = None
    jax_value.sum().backward()
    torch_value.sum().backward()
    torch.testing.assert_close(
        jax_module.parameters_tensor.grad,
        torch_module.parameters_tensor.grad,
        atol=1e-10,
        rtol=1e-10,
    )

    jax_jvp = fq.jvp(lambda theta: jax_module(parameters=theta), PARAMETERS, TANGENT)
    torch_jvp = fq.jvp(
        lambda theta: torch_module(parameters=theta), PARAMETERS, TANGENT
    )
    torch.testing.assert_close(jax_jvp[1], torch_jvp[1], atol=1e-10, rtol=1e-10)


def test_jax_density_rejects_shots() -> None:
    circuit = fq.Circuit(2, dtype=torch.complex128).ry(0, 0.3).cx(0, 1)
    with pytest.raises(CapabilityError, match="density_matrix"):
        fq.run(
            circuit,
            options=fq.ExecutionOptions(
                backend="jax", method="density_matrix", shots=4
            ),
        )


def test_jax_density_rejects_torch_func_jvp_with_capability_error() -> None:
    module = fq.Module(
        _build,
        2,
        dtype=torch.float64,
        init=PARAMETERS.clone(),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend="jax", method="density_matrix"),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )
    with pytest.raises(CapabilityError, match="functorch-wrapped"):
        torch.func.jvp(
            lambda theta: module(parameters=theta),
            (PARAMETERS,),
            (TANGENT,),
        )
