"""Forward-mode Fubini-Study quantum natural-gradient step tests."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import flagquantum as fq
import flagquantum.algorithms as fqa
from flagquantum.algorithms.optimization import (
    QuantumNaturalGradientResult,
    quantum_natural_gradient,
)
from flagquantum.core.measurement import expectation
from flagquantum.core.operators.observable import Z
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.gradients import metric_tensor

pytestmark = pytest.mark.unit


def _build(theta: torch.Tensor) -> fq.Circuit:
    return (
        fq.Circuit(2, dtype=torch.complex128)
        .ry(0, theta[0])
        .cx(0, 1)
        .rz(1, theta[1])
        .ry(0, theta[1] * 0.3)
    )


def _options(backend: str = "pytorch") -> fq.ExecutionOptions:
    return fq.ExecutionOptions(
        backend=backend, method="statevector", precision="complex128"
    )


def test_jvp_metric_matches_metric_tensor_baseline() -> None:
    parameters = torch.tensor([0.3, 0.2], dtype=torch.float64)
    result = quantum_natural_gradient(
        _build, parameters, torch.tensor([0.4, -0.1], dtype=torch.float64)
    )
    baseline = metric_tensor(_build, parameters)
    torch.testing.assert_close(result.metric, baseline, atol=1e-9, rtol=1e-9)
    assert isinstance(result, QuantumNaturalGradientResult)
    assert result.direction.shape == parameters.shape


def test_direction_solves_the_damped_metric_and_block_size_is_applied() -> None:
    parameters = torch.tensor([0.3, 0.2], dtype=torch.float64)
    gradient = torch.tensor([0.4, -0.1], dtype=torch.float64)
    damping = 1e-3
    result = quantum_natural_gradient(_build, parameters, gradient, damping=damping)
    system = result.metric + damping * torch.eye(2, dtype=torch.float64)
    torch.testing.assert_close(system @ result.direction, gradient)

    blocked = quantum_natural_gradient(
        _build, parameters, gradient, damping=damping, block_size=1
    )
    assert blocked.metric[0, 1] == 0
    assert blocked.metric[1, 0] == 0
    torch.testing.assert_close(
        blocked.direction, gradient / (torch.diagonal(blocked.metric) + damping)
    )


def test_quantum_natural_gradient_reduces_a_simple_energy() -> None:
    def builder(theta: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(1, dtype=torch.complex128).ry(0, theta[0])

    theta = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
    options = fq.ExecutionOptions(
        backend="pytorch", method="statevector", precision="complex128"
    )

    def energy(values: torch.Tensor) -> torch.Tensor:
        return (
            fq.run(builder(values), options=options, outputs=[expectation(Z(0))])
            .expectations[0]
            .sum()
        )

    initial = float(energy(theta).detach())
    for _ in range(4):
        loss = energy(theta)
        gradient = torch.autograd.grad(loss, theta)[0]
        step = quantum_natural_gradient(
            builder,
            theta.detach(),
            gradient.detach(),
            options=options,
            damping=1e-3,
        )
        with torch.no_grad():
            theta.add_(-0.2 * step.direction)
    assert float(energy(theta)) < initial


def test_quantum_natural_gradient_refuses_a_density_matrix_state() -> None:
    parameters = torch.tensor([0.3, 0.2], dtype=torch.float64)
    gradient = torch.ones_like(parameters)
    with pytest.raises(CapabilityError, match="density matrix"):
        quantum_natural_gradient(
            _build,
            parameters,
            gradient,
            options=fq.ExecutionOptions(
                method="density_matrix", precision="complex128"
            ),
        )


@pytest.mark.parametrize(
    ("override", "exception", "phrase"),
    [
        ({"damping": -1.0}, ValueError, "damping must be a finite non-negative"),
        (
            {"damping": float("nan")},
            ValueError,
            "damping must be a finite non-negative",
        ),
        ({"block_size": 0}, ValueError, "block_size must be positive"),
        ({"block_size": 1.0}, TypeError, "block_size must be a positive integer"),
    ],
)
def test_quantum_natural_gradient_validates_settings(
    override: dict[str, Any], exception: type[Exception], phrase: str
) -> None:
    with pytest.raises(exception, match=phrase):
        quantum_natural_gradient(
            _build,
            torch.tensor([0.3, 0.2], dtype=torch.float64),
            torch.ones(2, dtype=torch.float64),
            **override,
        )


def test_quantum_natural_gradient_validates_gradient_input() -> None:
    parameters = torch.tensor([0.3, 0.2], dtype=torch.float64)
    with pytest.raises(TypeError, match="gradient must be a torch.Tensor"):
        quantum_natural_gradient(_build, parameters, [0.4, -0.1])
    with pytest.raises(ValidationError, match="same shape as parameters"):
        quantum_natural_gradient(_build, parameters, torch.ones(3, dtype=torch.float64))
    with pytest.raises(ValidationError, match="real floating-point"):
        quantum_natural_gradient(
            _build,
            parameters,
            torch.ones(2, dtype=torch.complex128),
        )


@pytest.mark.parametrize("backend", ["pytorch", "jax"])
def test_quantum_natural_gradient_matches_across_backends(backend: str) -> None:
    if backend == "jax":
        pytest.importorskip("jax")
    parameters = torch.tensor([0.3, 0.2], dtype=torch.float64)
    gradient = torch.tensor([0.4, -0.1], dtype=torch.float64)
    result = quantum_natural_gradient(
        _build,
        parameters,
        gradient,
        options=_options(backend),
    )
    baseline = quantum_natural_gradient(
        _build, parameters, gradient, options=_options("pytorch")
    )
    torch.testing.assert_close(result.metric, baseline.metric, atol=1e-9, rtol=1e-9)


def test_quantum_natural_gradient_is_exported_from_algorithms() -> None:
    assert fqa.quantum_natural_gradient is quantum_natural_gradient
    assert fqa.QuantumNaturalGradientResult is QuantumNaturalGradientResult
    assert "quantum_natural_gradient" not in fq.__all__
    assert not hasattr(fq, "quantum_natural_gradient")
