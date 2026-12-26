"""CUDA backend=auto selection uses the recorded A800 evidence table."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("triton")

import flagquantum as fq

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu,
    pytest.mark.triton,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

_WIDTH = 2
_DEPTH = 1
_COUNT = 2 * _WIDTH * _DEPTH


def _build(parameters: torch.Tensor, features: torch.Tensor) -> fq.Circuit:
    circuit = fq.Circuit(_WIDTH, dtype=torch.complex64, device=parameters.device)
    for layer in range(_DEPTH):
        for wire in range(_WIDTH):
            index = 2 * (layer * _WIDTH + wire)
            circuit.ry(wire, parameters[index] + features[wire] * (layer + 1))
            circuit.rz(wire, parameters[index + 1])
        for wire in range(_WIDTH - 1):
            circuit.cx(wire, wire + 1)
    return circuit


def _module(backend: str = "auto") -> fq.Module:
    return fq.Module(
        _build,
        _COUNT,
        dtype=torch.float32,
        device="cuda",
        init=torch.linspace(-0.3, 0.4, _COUNT, dtype=torch.float32, device="cuda"),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend=backend),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )


def test_cuda_auto_no_grad_uses_evidenced_triton() -> None:
    features = torch.linspace(-0.2, 0.5, _WIDTH, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        result = _module().execute(features)
        reference = _module("pytorch").execute(features)
    selection = result.runtime["execution_selection"]
    assert result.compatibility["selected_backend"] == "triton"
    assert selection["reason"] == "evidence_break_even_reached"
    assert selection["expected_calls"] == 1
    assert selection["evidence_id"] == (
        "module_auto_selection_cuda_c64_20261226/case-00/no_grad"
    )
    assert result.runtime["backend"] == "triton"
    torch.testing.assert_close(result.value, reference.value, atol=1e-5, rtol=1e-5)


def test_cuda_auto_train_horizon_uses_evidenced_jax() -> None:
    pytest.importorskip("jax")
    module = _module()
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    outcome = fq.train(
        module,
        optimizer=optimizer,
        objective=lambda value: value.mean(),
        steps=100,
        inputs=torch.linspace(-0.2, 0.5, _WIDTH, dtype=torch.float32, device="cuda"),
    )
    selection = outcome.last_execution.runtime["execution_selection"]
    assert outcome.last_execution.compatibility["selected_backend"] == "jax"
    assert selection["reason"] == "evidence_break_even_reached"
    assert selection["expected_calls"] == 100
    assert selection["evidence_id"] == (
        "module_auto_selection_cuda_c64_20261226/case-00/parameters"
    )
    assert outcome.completed_steps == 100
