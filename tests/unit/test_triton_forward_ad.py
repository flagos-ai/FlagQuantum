"""Forward-mode `fq.jvp` through the Triton backend and its shared kernels."""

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

DEVICE = "cuda:0"


def _build(width: int, depth: int, dtype: torch.dtype):
    def build(theta: torch.Tensor) -> fq.Circuit:
        circuit = fq.Circuit(width, dtype=dtype, device=theta.device)
        index = 0
        for _ in range(depth):
            for qubit in range(width):
                circuit.rx(qubit, theta[index])
                index += 1
                circuit.rz(qubit, theta[index])
                index += 1
            for qubit in range(width - 1):
                circuit.cx(qubit, qubit + 1)
        for qubit in range(width):
            circuit.h(qubit)
        for qubit in range(width - 1):
            circuit.rzz(qubit, qubit + 1, 0.31)
        return circuit

    return build


def _program(
    theta: torch.Tensor,
    width: int,
    depth: int,
    dtype: torch.dtype,
    backend: str,
    device: str,
    method: str = "statevector",
) -> torch.Tensor:
    circuit = _build(width, depth, dtype)(theta)
    result = fq.run(
        circuit,
        options=fq.ExecutionOptions(backend=backend, device=device, method=method),
        outputs=[fq.expectation(fq.Z(qubit)) for qubit in range(width)],
    )
    return torch.stack(list(result.expectations))


@pytest.mark.parametrize("method", ["statevector", "tensor_network"])
@pytest.mark.parametrize(("width", "depth"), [(2, 1), (4, 3)])
def test_triton_backend_fq_jvp_matches_cpu_reference(
    method: str, width: int, depth: int
) -> None:
    count = 2 * width * depth
    parameters = torch.linspace(-0.3, 0.4, count, dtype=torch.float32)
    tangent = torch.linspace(0.5, 1.0, count, dtype=torch.float32)
    reference_value, reference_product = fq.jvp(
        lambda theta: _program(
            theta, width, depth, torch.complex64, "pytorch", "cpu", method
        ),
        parameters,
        tangent,
    )
    value, product = fq.jvp(
        lambda theta: _program(
            theta, width, depth, torch.complex64, "triton", DEVICE, method
        ),
        parameters.to(DEVICE),
        tangent.to(DEVICE),
    )
    torch.testing.assert_close(
        value.detach().cpu(), reference_value, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        product.detach().cpu(), reference_product, atol=1e-5, rtol=1e-5
    )


def test_triton_tensor_network_complex128_fq_jvp_matches_cpu() -> None:
    width, depth = 4, 3
    count = 2 * width * depth
    parameters = torch.linspace(-0.3, 0.4, count, dtype=torch.float64)
    tangent = torch.ones(count, dtype=torch.float64)
    expected_value, expected_product = fq.jvp(
        lambda theta: _program(
            theta, width, depth, torch.complex128, "pytorch", "cpu", "tensor_network"
        ),
        parameters,
        tangent,
    )
    value, product = fq.jvp(
        lambda theta: _program(
            theta, width, depth, torch.complex128, "triton", DEVICE, "tensor_network"
        ),
        parameters.to(DEVICE),
        tangent.to(DEVICE),
    )
    torch.testing.assert_close(
        value.detach().cpu(), expected_value, atol=1e-10, rtol=1e-10
    )
    torch.testing.assert_close(
        product.detach().cpu(), expected_product, atol=1e-10, rtol=1e-10
    )


def test_pytorch_cuda_statevector_cx_kernel_propagates_forward_tangents() -> None:
    """The shared Triton CX sequence kernel serves PyTorch CUDA statevector too."""

    width, depth = 4, 3
    count = 2 * width * depth
    parameters = torch.linspace(-0.3, 0.4, count, dtype=torch.float32)
    tangent = torch.ones(count, dtype=torch.float32)
    expected_value, expected_product = fq.jvp(
        lambda theta: _program(theta, width, depth, torch.complex64, "pytorch", "cpu"),
        parameters,
        tangent,
    )
    value, product = fq.jvp(
        lambda theta: _program(theta, width, depth, torch.complex64, "pytorch", DEVICE),
        parameters.to(DEVICE),
        tangent.to(DEVICE),
    )
    torch.testing.assert_close(
        value.detach().cpu(), expected_value, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        product.detach().cpu(), expected_product, atol=1e-5, rtol=1e-5
    )
