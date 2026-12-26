"""Triton Module backend fallback follows the explicit Module compatibility contract."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import ValidationError

pytestmark = pytest.mark.unit

PARAMETERS = torch.tensor([0.3, 0.4], dtype=torch.float64)


def _build(theta: torch.Tensor) -> fq.Circuit:
    return (
        fq.Circuit(2, dtype=torch.complex128).ry(0, theta[0]).cx(0, 1).ry(1, theta[1])
    )


def _module(allow_fallback: bool) -> fq.Module:
    return fq.Module(
        _build,
        2,
        dtype=torch.float64,
        init=PARAMETERS.clone(),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(
                backend="triton", allow_backend_fallback=allow_fallback
            ),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )


def test_triton_backend_fallback_is_refused_by_default() -> None:
    with pytest.raises(ValidationError, match="triton"):
        _module(False)()


def test_triton_backend_fallback_returns_a_pytorch_result() -> None:
    fallback = _module(True)
    reference = fq.Module(
        _build,
        2,
        dtype=torch.float64,
        init=PARAMETERS.clone(),
        policy=fq.RuntimePolicy(observable="z_sum", observable_qubits=(0, 1)),
    )
    result = fallback.execute()
    assert result.compatibility["fallback_used"] is True
    assert result.compatibility["requested_backend"] == "triton"
    assert result.compatibility["selected_backend"] == "pytorch"
    assert result.compatibility["reason"].startswith("triton_module_unavailable:")
    assert result.runtime["backend"] == "pytorch"

    torch.testing.assert_close(result.value, reference(), atol=1e-12, rtol=1e-12)
    actual_grad = torch.autograd.grad(result.value.sum(), fallback.parameters_tensor)[0]
    expected_grad = torch.autograd.grad(reference().sum(), reference.parameters_tensor)[
        0
    ]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
