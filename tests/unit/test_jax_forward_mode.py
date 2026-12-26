"""fq.jvp dispatches JAX-backed programs to the backend's jax.jvp forward mode."""

from __future__ import annotations

import importlib.util

import pytest
import torch
from torch.autograd import forward_ad

import flagquantum as fq

pytestmark = [
    pytest.mark.unit,
    pytest.mark.jax,
    pytest.mark.skipif(
        importlib.util.find_spec("jax") is None, reason="jax is not installed"
    ),
]

_METHODS = ("statevector", "mps", "tensor_network")
_PARAMETERS = torch.tensor([0.3, 0.4], dtype=torch.float64)
_TANGENT = torch.tensor([1.0, 0.0], dtype=torch.float64)


def _build(parameters: torch.Tensor) -> fq.Circuit:
    return (
        fq.Circuit(2, dtype=torch.complex128)
        .ry(0, parameters[0])
        .cx(0, 1)
        .ry(1, parameters[1])
    )


def _module(backend: str, method: str) -> fq.Module:
    return fq.Module(
        _build,
        2,
        dtype=torch.float64,
        init=_PARAMETERS.clone(),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend=backend, method=method),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )


@pytest.mark.parametrize("method", _METHODS)
def test_jax_backend_fq_jvp_matches_pytorch_backend(method: str) -> None:
    expected_value, expected = fq.jvp(
        lambda parameters: _module("pytorch", method)(parameters=parameters),
        _PARAMETERS,
        _TANGENT,
    )
    actual_value, actual = fq.jvp(
        lambda parameters: _module("jax", method)(parameters=parameters),
        _PARAMETERS,
        _TANGENT,
    )
    torch.testing.assert_close(actual_value, expected_value, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("method", _METHODS)
def test_jax_backend_forward_ad_dual_level_matches_fq_jvp(method: str) -> None:
    module = _module("jax", method)
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(_PARAMETERS, _TANGENT)
        value, actual = forward_ad.unpack_dual(module(parameters=dual))
    expected_value, expected = fq.jvp(
        lambda parameters: _module("jax", method)(parameters=parameters),
        _PARAMETERS,
        _TANGENT,
    )
    assert actual is not None
    torch.testing.assert_close(value, expected_value, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def _batch_build(parameters: torch.Tensor, features: torch.Tensor) -> fq.Circuit:
    angle = parameters[0] + parameters[1] * features[:, 0]
    other = features[:, 1] + parameters[0] * parameters[0]
    return (
        fq.Circuit(2, bsz=features.shape[0])
        .ry(0, angle)
        .rz(0, parameters[1])
        .ry(1, other)
        .cx(0, 1)
    )


def _batch_module(backend: str, method: str) -> fq.Module:
    return fq.Module(
        _batch_build,
        2,
        dtype=torch.float64,
        init=_PARAMETERS.clone(),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend=backend, method=method),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )


@pytest.mark.parametrize("method", _METHODS)
def test_jax_backend_jvp_serves_parameter_and_input_tangents(method: str) -> None:
    features = torch.linspace(-0.37, 0.43, 32, dtype=torch.float64).reshape(8, 4)[
        :, ::2
    ]
    feature_tangent = torch.linspace(
        0.1, 0.2, features.numel(), dtype=torch.float64
    ).reshape_as(features)
    expected = _batch_module("pytorch", method)
    actual = _batch_module("jax", method)

    cases = (
        (
            lambda module: lambda theta: module(features, parameters=theta),
            _PARAMETERS,
            _TANGENT,
        ),
        (
            lambda module: lambda values: module(values, parameters=_PARAMETERS),
            features,
            feature_tangent,
        ),
    )
    for make_program, value, direction in cases:
        expected_primal, expected_product = fq.jvp(
            make_program(expected), value, direction
        )
        actual_primal, actual_product = fq.jvp(make_program(actual), value, direction)
        torch.testing.assert_close(
            actual_primal,
            expected_primal,
            atol=1e-10,
            rtol=1e-10,
        )
        torch.testing.assert_close(
            actual_product,
            expected_product,
            atol=1e-10,
            rtol=1e-10,
        )


def _run_program(theta: torch.Tensor, backend: str) -> torch.Tensor:
    circuit = (
        fq.Circuit(2, dtype=torch.complex128).ry(0, theta[0]).cx(0, 1).ry(1, theta[1])
    )
    result = fq.run(
        circuit,
        options=fq.ExecutionOptions(backend=backend),
        outputs=[fq.expectation(fq.Z(0)), fq.expectation(fq.Z(1))],
    )
    return torch.stack(list(result.expectations))


def test_fq_run_jax_statevector_fq_jvp_uses_jax_forward_mode() -> None:
    expected_value, expected = fq.jvp(
        lambda theta: _run_program(theta, "pytorch"), _PARAMETERS, _TANGENT
    )
    actual_value, actual = fq.jvp(
        lambda theta: _run_program(theta, "jax"), _PARAMETERS, _TANGENT
    )
    torch.testing.assert_close(actual_value, expected_value, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
