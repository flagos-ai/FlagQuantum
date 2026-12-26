"""Triton CUDA MPS complex64/complex128 execution against PyTorch MPS."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

import flagquantum as fq
from flagquantum.core.measurement import probabilities

pytestmark = [
    pytest.mark.unit,
    pytest.mark.triton,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

PARAMETERS = torch.tensor([0.3, 0.2], dtype=torch.float64, device="cuda")
TANGENT = torch.ones_like(PARAMETERS)


def _build(theta: torch.Tensor) -> fq.Circuit:
    return (
        fq.Circuit(2, dtype=torch.complex128, device=theta.device)
        .ry(0, theta[0])
        .cx(0, 1)
        .rz(1, theta[1])
        .ry(0, theta[1] * 0.5)
    )


def _options(backend: str, precision: str = "complex128") -> fq.ExecutionOptions:
    return fq.ExecutionOptions(
        backend=backend,
        method="mps",
        precision=precision,
        device="cuda",
    )


@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_triton_mps_probabilities_match_pytorch(precision: str) -> None:
    dtype = torch.complex64 if precision == "complex64" else torch.complex128
    circuit = (
        fq.Circuit(3, dtype=dtype, device="cuda")
        .ry(0, 0.3)
        .cx(0, 1)
        .ry(1, 0.2)
        .cx(1, 2)
    )
    triton_result = fq.run(
        circuit,
        options=_options("triton", precision),
        outputs=[probabilities()],
    )
    pytorch_result = fq.run(
        circuit,
        options=_options("pytorch", precision),
        outputs=[probabilities()],
    )
    tolerance = 1e-10 if precision == "complex128" else 1e-5
    torch.testing.assert_close(
        triton_result.measurements[0].value,
        pytorch_result.measurements[0].value,
        atol=tolerance,
        rtol=tolerance,
    )
    assert triton_result.runtime["simulation_engine"] == "triton_cuda_mps"
    assert triton_result.runtime["mode"] == "mps"
    assert triton_result.state is None


def test_triton_mps_complex128_module_grad_and_jvp_match_pytorch() -> None:
    def module(backend: str) -> fq.Module:
        return fq.Module(
            _build,
            2,
            dtype=torch.float64,
            device="cuda",
            init=PARAMETERS.clone(),
            policy=fq.RuntimePolicy(
                options=_options(backend),
                observable="z_sum",
                observable_qubits=(0, 1),
            ),
        )

    triton_module = module("triton")
    pytorch_module = module("pytorch")
    triton_value = triton_module()
    pytorch_value = pytorch_module()
    torch.testing.assert_close(triton_value, pytorch_value, atol=1e-10, rtol=1e-10)

    triton_value.sum().backward()
    pytorch_value.sum().backward()
    torch.testing.assert_close(
        triton_module.parameters_tensor.grad,
        pytorch_module.parameters_tensor.grad,
        atol=1e-10,
        rtol=1e-10,
    )

    triton_jvp = fq.jvp(
        lambda theta: triton_module(parameters=theta), PARAMETERS, TANGENT
    )
    pytorch_jvp = fq.jvp(
        lambda theta: pytorch_module(parameters=theta), PARAMETERS, TANGENT
    )
    torch.testing.assert_close(triton_jvp[1], pytorch_jvp[1], atol=1e-10, rtol=1e-10)
