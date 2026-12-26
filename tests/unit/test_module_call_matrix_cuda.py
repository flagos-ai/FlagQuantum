"""CUDA Module call matrix complementing the CPU-host invocation matrix."""

from __future__ import annotations

import importlib.util
from itertools import product

import pytest
import torch

pytest.importorskip("triton")

import flagquantum as fq
from flagquantum.errors import CapabilityError, ExecutionError, ValidationError

pytestmark = [
    pytest.mark.unit,
    pytest.mark.triton,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

_BACKENDS = ("pytorch", "torch", "auto", "jax", "triton")
_METHODS = (
    "statevector",
    "mps",
    "tensor_network",
    "auto",
    "density_matrix",
    "stabilizer",
)
_DEVICES = (None, "auto", "cuda", "cuda:0")
_PRECISIONS = (None, "complex64", "complex128")


def _build(parameters: torch.Tensor) -> fq.Circuit:
    return fq.Circuit(1, device=parameters.device).ry(0, parameters[0])


def _valid(backend: str, method: str, precision: str | None) -> bool:
    if backend == "jax":
        return method in {
            "statevector",
            "mps",
            "tensor_network",
            "auto",
            "density_matrix",
        }
    if backend == "triton":
        return method in {
            "statevector",
            "auto",
            "tensor_network",
            "mps",
            "density_matrix",
        }
    return method in {
        "statevector",
        "mps",
        "tensor_network",
        "auto",
        "density_matrix",
    }


@pytest.mark.parametrize(
    "backend,method,device,precision",
    tuple(product(_BACKENDS, _METHODS, _DEVICES, _PRECISIONS)),
)
def test_module_cuda_call_matrix(
    backend: str, method: str, device: str | None, precision: str | None
) -> None:
    if backend == "jax" and importlib.util.find_spec("jax") is None:
        pytest.skip("JAX is not installed")
    dtype = torch.float64 if precision == "complex128" else torch.float32
    module = fq.Module(
        _build,
        1,
        dtype=dtype,
        device="cuda",
        init=torch.tensor([0.2], dtype=dtype, device="cuda"),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(
                backend=backend,
                method=method,
                device=device,
                precision=precision,
            ),
        ),
    )
    if _valid(backend, method, precision):
        value = module()
        expected = torch.cos(torch.tensor(0.2, dtype=dtype, device="cuda"))
        tolerance = 1e-12 if dtype == torch.float64 else 1e-6
        torch.testing.assert_close(
            value.reshape(()).detach(), expected, atol=tolerance, rtol=tolerance
        )
        return
    with pytest.raises((CapabilityError, ValidationError, ExecutionError, ValueError)):
        module()
    with pytest.raises((CapabilityError, ValidationError, ExecutionError, ValueError)):
        module.execute()
