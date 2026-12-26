"""Forward-mode differentiation of the PyTorch Module representations.

``torch.func.jvp`` applies forward AD through the public Module call.  The
statevector kernels previously used ``out=`` writes that forward AD rejects;
MPS and tensor-network already propagated dual tangents at the executor level.
"""

from __future__ import annotations

import pytest
import torch
from torch.autograd import forward_ad

import flagquantum as fq

pytestmark = pytest.mark.unit

_METHODS = ("statevector", "mps", "tensor_network")


def _module(method: str, dtype: torch.dtype = torch.float64) -> fq.Module:
    ladder = torch.complex128 if dtype == torch.float64 else torch.complex64

    def build(parameters: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(2, dtype=ladder)
            .ry(0, parameters[0])
            .cx(0, 1)
            .ry(1, parameters[1])
        )

    return fq.Module(
        build,
        2,
        dtype=dtype,
        init=torch.tensor([0.3, 0.4], dtype=dtype),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(method=method),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize(
    "dtype,tolerance",
    ((torch.float32, 1e-5), (torch.float64, 1e-10)),
)
def test_torch_func_jvp_matches_fq_jvp_for_module_methods(
    method: str, dtype: torch.dtype, tolerance: float
) -> None:
    module = _module(method, dtype)
    parameters = module.parameters_tensor.detach()
    tangent = torch.tensor([1.0, 0.0], dtype=dtype)

    expected_value, expected = fq.jvp(
        lambda value: module(parameters=value), parameters, tangent
    )
    actual_value, actual = torch.func.jvp(
        lambda value: module(parameters=value), (parameters,), (tangent,)
    )

    torch.testing.assert_close(
        actual_value, expected_value, atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("method", _METHODS)
def test_forward_ad_dual_level_matches_torch_func_jvp(method: str) -> None:
    module = _module(method)
    parameters = module.parameters_tensor.detach()
    tangent = torch.tensor([0.0, 1.0], dtype=torch.float64)

    _, expected = torch.func.jvp(
        lambda value: module(parameters=value), (parameters,), (tangent,)
    )

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(parameters, tangent)
        value, actual = forward_ad.unpack_dual(module(parameters=dual))

    assert actual is not None
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        value.detach(),
        module(parameters=parameters).detach(),
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize("method", _METHODS)
def test_first_jvp_does_not_poison_later_forward_ad(method: str) -> None:
    """A builder first captured under torch.func must not lose later tangents."""

    module = _module(method)
    parameters = module.parameters_tensor.detach()
    tangent = torch.tensor([1.0, 0.0], dtype=torch.float64)

    torch.func.jvp(lambda value: module(parameters=value), (parameters,), (tangent,))
    assert module._builder_program is None

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(parameters, tangent)
        _, actual = forward_ad.unpack_dual(module(parameters=dual))
    assert actual is not None
    torch.testing.assert_close(
        actual.sum().item(), -0.5677123419567709, atol=1e-10, rtol=1e-10
    )

    module(parameters=parameters)
    assert module._builder_program is not None
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(parameters, tangent)
        _, actual = forward_ad.unpack_dual(module(parameters=dual))
    assert actual is not None
    torch.testing.assert_close(
        actual.sum().item(), -0.5677123419567709, atol=1e-10, rtol=1e-10
    )


@pytest.mark.parametrize("method", _METHODS)
def test_direct_executor_jvp_matches_fq_jvp(method: str) -> None:
    """The forward AD fix is at the statevector executor, not only Module."""

    from flagquantum.simulation.mps.entrypoints import run_mps
    from flagquantum.simulation.tensor_network.entrypoints import run_tensor_network

    def objective(theta: torch.Tensor) -> torch.Tensor:
        circuit = (
            fq.Circuit(2, dtype=torch.complex128)
            .ry(0, theta[0])
            .cx(0, 1)
            .ry(1, theta[1])
        )
        if method == "statevector":
            return circuit.expectation_z((0,)).sum()
        state = run_mps(circuit) if method == "mps" else run_tensor_network(circuit)
        return state.expectation_z((0,)).sum()

    parameters = torch.tensor([0.3, 0.4], dtype=torch.float64)
    tangent = torch.tensor([1.0, 0.0], dtype=torch.float64)
    expected_value, expected = fq.jvp(objective, parameters, tangent)
    actual_value, actual = torch.func.jvp(objective, (parameters,), (tangent,))
    torch.testing.assert_close(actual_value, expected_value, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def test_jax_backend_torch_func_jvp_is_refused_with_a_capability_error() -> None:
    pytest.importorskip("jax")
    from flagquantum.errors import CapabilityError

    def build(parameters: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(2, dtype=torch.complex128)
            .ry(0, parameters[0])
            .cx(0, 1)
            .ry(1, parameters[1])
        )

    module = fq.Module(
        build,
        2,
        dtype=torch.float64,
        init=torch.tensor([0.3, 0.4], dtype=torch.float64),
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend="jax"),
            observable="z_sum",
            observable_qubits=(0, 1),
        ),
    )
    parameters = module.parameters_tensor.detach()
    tangent = torch.ones_like(parameters)
    with pytest.raises(CapabilityError, match="functorch-wrapped"):
        torch.func.jvp(
            lambda theta: module(parameters=theta),
            (parameters,),
            (tangent,),
        )
