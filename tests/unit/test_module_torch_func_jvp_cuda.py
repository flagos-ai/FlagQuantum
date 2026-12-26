"""torch.func.jvp works on CUDA PyTorch routes that otherwise use Triton kernels."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

import flagquantum as fq

pytestmark = [
    pytest.mark.unit,
    pytest.mark.triton,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

_WIDTH = 4
_DEPTH = 3


def _build(theta: torch.Tensor) -> fq.Circuit:
    circuit = fq.Circuit(_WIDTH, dtype=torch.complex64, device=theta.device)
    index = 0
    for _ in range(_DEPTH):
        for qubit in range(_WIDTH):
            circuit.rx(qubit, theta[index])
            index += 1
            circuit.rz(qubit, theta[index])
            index += 1
        for qubit in range(_WIDTH - 1):
            circuit.cx(qubit, qubit + 1)
    return circuit


@pytest.mark.parametrize("method", ["statevector", "mps", "tensor_network"])
def test_torch_func_jvp_cuda_matches_fq_jvp(method: str) -> None:
    count = 2 * _WIDTH * _DEPTH
    parameters = torch.linspace(-0.3, 0.4, count, dtype=torch.float32, device="cuda")
    tangent = torch.ones_like(parameters)
    module = fq.Module(
        _build,
        count,
        dtype=torch.float32,
        device="cuda",
        init=parameters.clone(),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend="pytorch", method=method),
            observable="z_sum",
            observable_qubits=tuple(range(_WIDTH)),
        ),
    )
    expected_value, expected_product = fq.jvp(
        lambda theta: module(parameters=theta), parameters, tangent
    )
    value, product = torch.func.jvp(
        lambda theta: module(parameters=theta),
        (parameters,),
        (tangent,),
    )
    torch.testing.assert_close(value, expected_value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(product, expected_product, atol=1e-5, rtol=1e-5)


def test_torch_func_jvp_cuda_rx_rz_loop_matches_fq_jvp() -> None:
    def build(theta: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(1, dtype=torch.complex64, device=theta.device)
            .rx(0, theta[0])
            .rz(0, theta[1])
            .rx(0, theta[2])
            .rz(0, theta[3])
        )

    parameters = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32, device="cuda")
    tangent = torch.ones_like(parameters)
    module = fq.Module(
        build,
        4,
        dtype=torch.float32,
        device="cuda",
        init=parameters.clone(),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend="pytorch"),
            observable="z",
            observable_qubits=(0,),
        ),
    )
    expected_value, expected_product = fq.jvp(
        lambda theta: module(parameters=theta), parameters, tangent
    )
    value, product = torch.func.jvp(
        lambda theta: module(parameters=theta),
        (parameters,),
        (tangent,),
    )
    torch.testing.assert_close(value, expected_value, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(product, expected_product, atol=1e-5, rtol=1e-5)
