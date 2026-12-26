"""Exhaustive invocation matrix for ``fq.Module`` policy fields.

The matrix is deliberately explicit: every backend, method, device and
precision value the public options accept is exercised.  On a CPU host the
non-CPU device values must fail closed rather than execute on CPU or move
tensors implicitly.  The same rule applies to unsupported backend/method
values.
"""

from __future__ import annotations

import importlib.util
from itertools import product

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ExecutionError, ValidationError

pytestmark = pytest.mark.unit

_BACKENDS = ("pytorch", "jax", "auto", "triton", "torch")
_METHODS = (
    "statevector",
    "mps",
    "tensor_network",
    "auto",
    "density_matrix",
    "stabilizer",
)
_DEVICES = (None, "auto", "cpu", "cpu:0", "cuda", "cuda:0", "flagos", "flagos:0")
_PRECISIONS = (None, "complex64", "complex128")
_SUPPORTED_BACKENDS = {"pytorch", "jax", "auto", "torch"}
_SUPPORTED_METHODS = {"statevector", "mps", "tensor_network", "auto", "density_matrix"}
_SUPPORTED_DEVICES = {None, "auto", "cpu", "cpu:0"}


def _build(parameters: torch.Tensor) -> fq.Circuit:
    return fq.Circuit(1).ry(0, parameters[0])


def _module(backend, method, device, precision):
    dtype = torch.float64 if precision == "complex128" else torch.float32
    return fq.Module(
        _build,
        1,
        dtype=dtype,
        init=torch.tensor([0.2], dtype=dtype),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(
                backend=backend,
                method=method,
                device=device,
                precision=precision,
            ),
        ),
    )


@pytest.mark.parametrize(
    "backend,method,device,precision",
    tuple(product(_BACKENDS, _METHODS, _DEVICES, _PRECISIONS)),
)
def test_module_call_matrix(backend, method, device, precision) -> None:
    if (
        backend == "jax"
        and importlib.util.find_spec("jax") is None
        and backend in _SUPPORTED_BACKENDS
        and method in _SUPPORTED_METHODS
        and device in _SUPPORTED_DEVICES
    ):
        pytest.skip("JAX is not installed")

    valid = (
        backend in _SUPPORTED_BACKENDS
        and method in _SUPPORTED_METHODS
        and device in _SUPPORTED_DEVICES
    )
    if not valid:
        module = _module(backend, method, device, precision)
        with pytest.raises((CapabilityError, ValidationError, ExecutionError)):
            module()
        with pytest.raises((CapabilityError, ValidationError, ExecutionError)):
            module.execute()
        return

    module = _module(backend, method, device, precision)
    value = module()
    if precision == "complex128":
        tolerance = 1e-12
    else:
        tolerance = 1e-6
    torch.testing.assert_close(
        value.reshape(()),
        torch.cos(torch.tensor(0.2, dtype=value.dtype)),
        atol=tolerance,
        rtol=tolerance,
    )
    value.sum().backward()
    gradient = module.parameters_tensor.grad
    assert gradient is not None
    expected_gradient = -torch.sin(
        torch.tensor(
            0.2, dtype=torch.float64 if precision == "complex128" else torch.float32
        )
    )
    torch.testing.assert_close(
        gradient,
        expected_gradient.reshape(1).to(dtype=gradient.dtype),
        atol=tolerance,
        rtol=tolerance,
    )
    assert module.execute().value is not None


def test_module_precision_must_match_parameter_dtype() -> None:
    from flagquantum.runtime.checkpointing import PrecisionPolicyError

    with pytest.raises(PrecisionPolicyError):
        fq.Module(
            _build,
            1,
            dtype=torch.float32,
            init=torch.tensor([0.2]),
            policy=fq.RuntimePolicy(
                options=fq.ExecutionOptions(precision="complex128")
            ),
        )


def test_module_device_mismatch_names_the_tensor_device() -> None:
    with pytest.raises(CapabilityError, match="does not match tensor device 'cpu'"):
        _module("pytorch", "statevector", "cuda", "complex128")()
