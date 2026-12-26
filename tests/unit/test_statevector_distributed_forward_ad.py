"""First-order forward AD for sharded statevector expectations."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector_reverse,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("parameter_dtype", "state_dtype"),
    (
        (torch.float32, torch.complex64),
        (torch.float64, torch.complex128),
    ),
)
@pytest.mark.parametrize("requires_grad", (False, True))
def test_sharded_expectation_jvp_matches_dense_forward_ad(
    parameter_dtype: torch.dtype,
    state_dtype: torch.dtype,
    requires_grad: bool,
) -> None:
    parameters = torch.tensor(
        (0.37, -0.61),
        dtype=parameter_dtype,
        requires_grad=requires_grad,
    )
    tangent = torch.tensor((0.83, -0.29), dtype=parameter_dtype)

    def circuit(values: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(2, dtype=state_dtype)
            .ry(0, values[0])
            .rx(1, values[1])
            .cx(0, 1)
            .rz(1, values[0])
            .ry(0, values[1])
        )

    def distributed_expectation(values: torch.Tensor) -> torch.Tensor:
        return execute_torch_distributed_statevector_reverse(
            circuit(values),
            observable_qubit=0,
        ).value

    def dense_expectation(values: torch.Tensor) -> torch.Tensor:
        return circuit(values).expectation_z(0).reshape(())

    _, dense_tangent = torch.func.jvp(dense_expectation, (parameters,), (tangent,))
    primal, actual_tangent = torch.func.jvp(
        distributed_expectation, (parameters,), (tangent,)
    )

    tolerance = 2e-5 if parameter_dtype == torch.float32 else 2e-12
    torch.testing.assert_close(
        actual_tangent,
        dense_tangent,
        atol=tolerance,
        rtol=tolerance,
    )
    assert torch.isfinite(primal)


@pytest.mark.parametrize(
    ("parameter_dtype", "state_dtype"),
    (
        (torch.float32, torch.complex64),
        (torch.float64, torch.complex128),
    ),
)
def test_explicit_dual_distributed_expectation_carries_tangent(
    parameter_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> None:
    value = torch.tensor((0.19, 0.43), dtype=parameter_dtype)
    tangent = torch.tensor((0.27, -0.51), dtype=parameter_dtype)

    def circuit(parameters: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(2, dtype=state_dtype)
            .ry(0, parameters[0])
            .rx(1, parameters[1])
            .cx(0, 1)
        )

    def expectation(parameters: torch.Tensor) -> torch.Tensor:
        return execute_torch_distributed_statevector_reverse(
            circuit(parameters),
            observable_terms=((1.0, (0,)), (0.5, (0, 1))),
        ).value

    def dense_expectation(parameters: torch.Tensor) -> torch.Tensor:
        prepared = circuit(parameters)
        return (
            prepared.expectation_z(0) + 0.5 * prepared.expectation_ps(z=(0, 1))
        ).reshape(())

    expected_primal, expected_tangent = torch.func.jvp(
        dense_expectation, (value,), (tangent,)
    )
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(value, tangent)
        observed = torch.autograd.forward_ad.unpack_dual(expectation(dual))

    tolerance = 2e-5 if parameter_dtype == torch.float32 else 2e-12
    torch.testing.assert_close(
        observed.primal,
        expected_primal,
        atol=tolerance,
        rtol=tolerance,
    )
    torch.testing.assert_close(
        observed.tangent,
        expected_tangent,
        atol=tolerance,
        rtol=tolerance,
    )


def test_distributed_forward_ad_survives_no_grad_and_mixed_zero_tangent() -> None:
    parameters = torch.tensor((0.29, 0.71), dtype=torch.float64)
    tangent = torch.tensor((0.0, 1.0), dtype=torch.float64)

    def circuit(values: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(2, dtype=torch.complex128)
            .ry(0, values[0])
            .rx(1, values[1])
            .cx(0, 1)
        )

    def expectation(values: torch.Tensor) -> torch.Tensor:
        return execute_torch_distributed_statevector_reverse(
            circuit(values), observable_qubit=1
        ).value

    _, expected = torch.func.jvp(expectation, (parameters,), (tangent,))

    with torch.no_grad():
        _, actual = torch.func.jvp(expectation, (parameters,), (tangent,))
        second = parameters.clone().requires_grad_(True)
        _, masked = torch.func.jvp(
            expectation,
            (second,),
            (torch.zeros_like(second),),
        )

    torch.testing.assert_close(actual, expected)
    assert actual != 0
    assert masked == 0
