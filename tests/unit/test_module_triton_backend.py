"""The Triton Runtime backend is reachable through `fq.Module` on CUDA."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

import flagquantum as fq
from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term

pytestmark = [
    pytest.mark.unit,
    pytest.mark.triton,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

PARAMETERS = torch.tensor([0.3, 0.4], dtype=torch.float32)
TANGENT = torch.tensor([1.0, 0.0], dtype=torch.float32)


def _build(theta: torch.Tensor) -> fq.Circuit:
    return (
        fq.Circuit(2, dtype=torch.complex64, device=theta.device)
        .ry(0, theta[0])
        .cx(0, 1)
        .ry(1, theta[1])
    )


def _module(backend: str, method: str = "statevector") -> fq.Module:
    return fq.Module(
        _build,
        2,
        dtype=torch.float32,
        device="cuda",
        init=PARAMETERS.clone().to("cuda"),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend=backend, method=method),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )


@pytest.mark.parametrize("method", ["statevector", "tensor_network"])
def test_module_triton_forward_and_backward_match_pytorch(method: str) -> None:
    triton_module = _module("triton", method)
    pytorch_module = _module("pytorch", method)
    triton_value = triton_module()
    pytorch_value = pytorch_module()
    torch.testing.assert_close(triton_value, pytorch_value, atol=1e-5, rtol=1e-5)

    triton_value.sum().backward()
    pytorch_value.sum().backward()
    torch.testing.assert_close(
        triton_module.parameters_tensor.grad,
        pytorch_module.parameters_tensor.grad,
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("method", ["statevector", "tensor_network"])
def test_module_triton_fq_jvp_matches_pytorch(method: str) -> None:
    triton_module = _module("triton", method)
    pytorch_module = _module("pytorch", method)
    parameters = PARAMETERS.to("cuda")
    tangent = TANGENT.to("cuda")
    triton_value, triton_product = fq.jvp(
        lambda theta: triton_module(parameters=theta), parameters, tangent
    )
    pytorch_value, pytorch_product = fq.jvp(
        lambda theta: pytorch_module(parameters=theta), parameters, tangent
    )
    torch.testing.assert_close(triton_value, pytorch_value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(triton_product, pytorch_product, atol=1e-5, rtol=1e-5)


def test_module_triton_execute_reports_triton_runtime() -> None:
    result = _module("triton").execute()
    assert result.value is not None
    assert result.runtime["backend"] == "triton"
    assert result.runtime["mode"] == "statevector"
    assert result.compatibility["selected_backend"] == "triton"


@pytest.mark.parametrize("method", ["statevector", "tensor_network"])
def test_module_triton_hamiltonian_matches_pytorch(method: str) -> None:
    hamiltonian = Hamiltonian(
        [
            pauli_term(1.0, "Z", (0,)),
            pauli_term(2.0, "Z", (1,)),
            pauli_term(0.5, "XX", (0, 1)),
        ]
    )
    modules = {
        backend: fq.Module(
            _build,
            2,
            dtype=torch.float32,
            device="cuda",
            init=PARAMETERS.clone().to("cuda"),
            hamiltonian=hamiltonian,
            policy=fq.RuntimePolicy(
                options=fq.ExecutionOptions(backend=backend, method=method),
                observable="hamiltonian",
                observable_qubits=(0, 1),
            ),
        )
        for backend in ("triton", "pytorch")
    }
    triton_value = modules["triton"]()
    pytorch_value = modules["pytorch"]()
    torch.testing.assert_close(triton_value, pytorch_value, atol=1e-5, rtol=1e-5)


def test_module_triton_torch_func_jvp_is_refused_with_a_capability_error() -> None:
    from flagquantum.errors import CapabilityError

    module = _module("triton")
    parameters = PARAMETERS.to("cuda")
    tangent = TANGENT.to("cuda")
    with pytest.raises(CapabilityError, match="functorch-wrapped"):
        torch.func.jvp(
            lambda theta: module(parameters=theta),
            (parameters,),
            (tangent,),
        )
