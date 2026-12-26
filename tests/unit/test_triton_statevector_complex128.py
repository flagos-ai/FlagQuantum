"""Triton statevector complex128 requests match the PyTorch reference."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

import flagquantum as fq
from flagquantum.core.measurement import expectation
from flagquantum.core.operators.observable import Z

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


def _options(backend: str) -> fq.ExecutionOptions:
    return fq.ExecutionOptions(
        backend=backend,
        method="statevector",
        precision="complex128",
        device="cuda",
    )


def _complex128_circuit() -> fq.Circuit:
    return (
        fq.Circuit(3, dtype=torch.complex128, device="cuda")
        .h(0)
        .x(1)
        .ry(0, 0.3)
        .rzz(0, 1, 0.4)
        .swap(1, 2)
        .cx(2, 0)
        .rz(0, 0.2)
    )


def test_triton_statevector_complex128_state_and_replay_match_pytorch() -> None:
    circuit = _complex128_circuit()
    triton_result = fq.run(circuit, options=_options("triton"))
    pytorch_result = fq.run(circuit, options=_options("pytorch"))
    torch.testing.assert_close(
        triton_result.state, pytorch_result.state, atol=1e-10, rtol=1e-10
    )
    assert triton_result.state.dtype == torch.complex128
    assert triton_result.runtime["simulation_engine"] == "triton_cuda_statevector"

    replay = fq.run(triton_result.plan)
    torch.testing.assert_close(
        replay.state, pytorch_result.state, atol=1e-10, rtol=1e-10
    )

    empty = fq.Circuit(2, dtype=torch.complex128, device="cuda")
    empty_result = fq.run(empty, options=_options("triton"))
    assert empty_result.state.dtype == torch.complex128
    torch.testing.assert_close(
        empty_result.state, torch.eye(4, dtype=torch.complex128, device="cuda")[:1]
    )


def test_triton_statevector_complex128_expectation_and_method_auto_match_pytorch() -> (
    None
):
    circuit = _complex128_circuit()
    triton_expectation = fq.run(
        circuit, options=_options("triton"), outputs=[expectation(Z(0))]
    ).expectations[0]
    pytorch_expectation = fq.run(
        circuit, options=_options("pytorch"), outputs=[expectation(Z(0))]
    ).expectations[0]
    torch.testing.assert_close(
        triton_expectation, pytorch_expectation, atol=1e-10, rtol=1e-10
    )

    method_auto = fq.run(
        circuit,
        options=fq.ExecutionOptions(
            backend="triton",
            method="auto",
            precision="complex128",
            device="cuda",
        ),
    )
    torch.testing.assert_close(
        method_auto.state, fq.run(circuit, options=_options("triton")).state
    )


def test_triton_statevector_complex128_module_grad_and_jvp_match_pytorch() -> None:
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
