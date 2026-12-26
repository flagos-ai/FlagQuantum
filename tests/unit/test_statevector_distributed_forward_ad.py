"""First-order forward AD for sharded statevector expectations."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.core import CircuitIR, Instruction
from flagquantum.runtime.executors.statevector import (
    execute_torch_distributed_statevector_reverse,
)
from flagquantum.runtime.executors.statevector import forward_tangent, reverse_adjoint
from flagquantum.runtime.executors.statevector.forward import _seeded_output
from flagquantum.runtime.executors.statevector.forward_tangent import (
    _lifted_parameter_circuit,
)

pytestmark = pytest.mark.unit


def test_seeded_output_accepts_functorch_wrapped_tensors() -> None:
    source = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    destination = torch.empty_like(source)

    observed, observed_tangent = torch.func.jvp(
        _seeded_output,
        (source, destination),
        (torch.ones_like(source), torch.zeros_like(destination)),
    )

    torch.testing.assert_close(observed, source)
    torch.testing.assert_close(observed_tangent, torch.ones_like(source))
    torch.testing.assert_close(destination, source)


def test_seeded_output_distinguishes_overlapping_storage_views() -> None:
    storage = torch.arange(6, dtype=torch.float64)
    source = storage[:3]
    destination = storage[3:]

    output = _seeded_output(source, destination)

    assert output is destination
    torch.testing.assert_close(destination, source)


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


@pytest.mark.parametrize(
    ("parameter_dtype", "state_dtype"),
    (
        (torch.float32, torch.complex64),
        (torch.float64, torch.complex128),
    ),
)
def test_native_forward_tangent_supports_generic_and_multi_parameter_gates(
    parameter_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> None:
    parameters = torch.tensor((0.31, -0.27, 0.43), dtype=parameter_dtype)
    tangent = torch.tensor((-0.52, 0.64, 0.19), dtype=parameter_dtype)

    def circuit(values: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(3, dtype=state_dtype)
            .h(0)
            .phase(0, values[0])
            .u1(1, values[1])
            .u2(2, values[0], values[1])
            .u3(1, values[0], values[1], values[0])
            .rxx(0, 1, values[0])
            .ryy(1, 2, values[1])
            .rzz(2, 0, values[2])
            .crx(1, 2, values[1])
            .cry(2, 0, values[2])
            .crz(0, 1, values[0])
            .cphase(1, 2, values[2])
            .ry(0, values[0])
        )

    observable_terms = (
        (0.4, (0,)),
        (-0.3, (0, 2)),
        (0.2, (1, 2)),
    )

    def distributed_expectation(values: torch.Tensor) -> torch.Tensor:
        return execute_torch_distributed_statevector_reverse(
            circuit(values),
            observable_terms=observable_terms,
        ).value

    def dense_expectation(values: torch.Tensor) -> torch.Tensor:
        prepared = circuit(values)
        return (
            0.4 * prepared.expectation_z(0)
            - 0.3 * prepared.expectation_ps(z=(0, 2))
            + 0.2 * prepared.expectation_ps(z=(1, 2))
        ).reshape(())

    expected_primal, expected_tangent = torch.func.jvp(
        dense_expectation,
        (parameters,),
        (tangent,),
    )
    primal, actual_tangent = torch.func.jvp(
        distributed_expectation,
        (parameters,),
        (tangent,),
    )

    tolerance = 2e-5 if parameter_dtype == torch.float32 else 2e-12
    torch.testing.assert_close(primal, expected_primal, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(
        actual_tangent,
        expected_tangent,
        atol=tolerance,
        rtol=tolerance,
    )


def test_native_forward_tangent_only_lifts_gates_with_active_tangents() -> None:
    first = torch.tensor(0.31, dtype=torch.float64)
    second = torch.tensor(-0.27, dtype=torch.float64)
    ir = CircuitIR(
        n_wires=2,
        instructions=(
            Instruction(name="h", wires=(0,), params={}),
            Instruction(name="ry", wires=(0,), params={"theta": first}),
            Instruction(name="rx", wires=(1,), params={"theta": second}),
            Instruction(name="cx", wires=(0, 1), params={}),
        ),
    )

    lifted = _lifted_parameter_circuit(
        ir,
        ((1, "theta", 0), (2, "theta", 1)),
        (first, second),
        (torch.tensor(0.41, dtype=torch.float64), None),
        device=torch.device("cpu"),
        state_dtype=torch.complex128,
    )

    assert [instruction.name for instruction in lifted.instructions] == [
        "h",
        "forward_tangent_gate",
        "rx",
        "cx",
        "forward_tangent_auxiliary_h",
    ]
    assert [instruction.wires for instruction in lifted.instructions] == [
        (1,),
        (0, 1),
        (2,),
        (1, 2),
        (0,),
    ]
    assert lifted.instructions[1].matrix is not None
    assert lifted.instructions[1].matrix.shape == (4, 4)
    assert lifted.instructions[2].matrix is None
    assert lifted.instructions[3].matrix is None


def test_native_forward_tangent_does_not_compute_adjoint_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE", "native")

    def forbidden_adjoint(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("native forward tangent requested the reverse adjoint")

    monkeypatch.setattr(reverse_adjoint, "_explicit_sharded_adjoint", forbidden_adjoint)
    parameters = torch.tensor((0.37, -0.61), dtype=torch.float64)
    tangent = torch.tensor((0.83, -0.29), dtype=torch.float64)

    def expectation(values: torch.Tensor) -> torch.Tensor:
        circuit = (
            fq.Circuit(2, dtype=torch.complex128)
            .ry(0, values[0])
            .rx(1, values[1])
            .cx(0, 1)
        )
        return execute_torch_distributed_statevector_reverse(
            circuit,
            observable_qubit=1,
        ).value

    _, jvp = torch.func.jvp(expectation, (parameters,), (tangent,))
    assert torch.isfinite(jvp)


def test_native_forward_tangent_lowers_functorch_jvp_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE", "native")
    calls = 0

    def observed_native(
        _ir: object,
        _slots: object,
        parameters: tuple[torch.Tensor, ...],
        tangents: tuple[torch.Tensor | None, ...],
        **_kwargs: object,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert not torch._C._are_functorch_transforms_active()
        assert not torch._C._functorch.is_functorch_wrapped_tensor(
            parameters[0]
        )
        assert parameters[0].data_ptr() != 0
        assert tangents[0] is not None
        assert not torch._C._functorch.is_functorch_wrapped_tensor(tangents[0])
        return 2.0 * tangents[0]

    monkeypatch.setattr(
        forward_tangent,
        "_execute_torch_distributed_statevector_forward_tangent",
        observed_native,
    )
    parameters = torch.tensor((0.37, -0.61), dtype=torch.float64)
    tangent = torch.tensor((0.83, -0.29), dtype=torch.float64)

    def expectation(values: torch.Tensor) -> torch.Tensor:
        return execute_torch_distributed_statevector_reverse(
            fq.Circuit(2, dtype=torch.complex128).ry(0, values[0]),
            observable_qubit=0,
        ).value

    _, actual = torch.func.jvp(expectation, (parameters,), (tangent,))

    assert calls == 1
    torch.testing.assert_close(actual, 2.0 * tangent[0])


def test_adjoint_fallback_matches_native_forward_tangent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameters = torch.tensor((0.37, -0.61), dtype=torch.float64)
    tangent = torch.tensor((0.83, -0.29), dtype=torch.float64)

    def expectation(values: torch.Tensor) -> torch.Tensor:
        circuit = (
            fq.Circuit(2, dtype=torch.complex128)
            .ry(0, values[0])
            .rx(1, values[1])
            .cx(0, 1)
            .rz(1, values[0])
        )
        return execute_torch_distributed_statevector_reverse(
            circuit,
            observable_qubit=1,
        ).value

    monkeypatch.setenv("FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE", "native")
    _, native_jvp = torch.func.jvp(expectation, (parameters,), (tangent,))

    calls = 0
    original_adjoint = reverse_adjoint._explicit_sharded_adjoint

    def observed_adjoint(
        *args: object, **kwargs: object
    ) -> tuple[torch.Tensor, ...]:
        nonlocal calls
        calls += 1
        return original_adjoint(*args, **kwargs)

    monkeypatch.setattr(
        reverse_adjoint,
        "_explicit_sharded_adjoint",
        observed_adjoint,
    )
    monkeypatch.setenv("FQ_STATEVECTOR_FORWARD_TANGENT_ENGINE", "adjoint")
    _, fallback_jvp = torch.func.jvp(expectation, (parameters,), (tangent,))

    assert calls == 1
    torch.testing.assert_close(fallback_jvp, native_jvp, atol=2e-12, rtol=2e-12)
