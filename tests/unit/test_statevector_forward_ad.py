"""Native PyTorch forward-mode derivatives through statevectors."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq

pytestmark = pytest.mark.unit

PARAMETERS = (0.31, 0.27, -0.19, 0.41)
TANGENTS = (0.70, -0.40, 0.55, -0.32)
DEVICES = (
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=(
            pytest.mark.gpu,
            pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires a CUDA device"
            ),
        ),
    ),
)


def _real_state(circuit: fq.Circuit) -> torch.Tensor:
    state = circuit.state()
    return torch.cat((state.real.reshape(-1), state.imag.reshape(-1)))


def _parameterized_circuit(
    parameters: torch.Tensor, dtype: torch.dtype, device: str = "cpu"
) -> fq.Circuit:
    return (
        fq.Circuit(3, device=device, dtype=dtype)
        .h(0)
        .ry(0, parameters[0])
        .u3(1, parameters[1], 0.2, parameters[2])
        .cx(0, 1)
        .crx(1, 2, parameters[3])
        .cry(1, 2, parameters[0])
        .u2(2, parameters[3], parameters[0])
        .cphase(0, 2, parameters[1])
        .rxx(0, 1, parameters[2])
        .ryy(1, 2, parameters[3])
        .rzz(0, 2, parameters[0])
    )


@pytest.mark.parametrize(
    ("state_dtype", "parameter_dtype", "rtol", "atol"),
    [
        (torch.complex64, torch.float32, 2e-5, 2e-6),
        (torch.complex128, torch.float64, 1e-12, 1e-14),
    ],
)
@pytest.mark.parametrize("device", DEVICES)
def test_torch_func_jvp_matches_reverse_over_reverse(
    state_dtype: torch.dtype,
    parameter_dtype: torch.dtype,
    device: str,
    rtol: float,
    atol: float,
) -> None:
    """Fused one-, two-, and three-qubit gates carry a native forward tangent."""

    parameters = torch.tensor(PARAMETERS, dtype=parameter_dtype, device=device)
    tangents = torch.tensor(TANGENTS, dtype=parameter_dtype, device=device)

    def program(values: torch.Tensor) -> torch.Tensor:
        return _real_state(_parameterized_circuit(values, state_dtype, device))

    _, forward = torch.func.jvp(program, (parameters,), (tangents,))
    _, reference = fq.jvp(program, parameters, tangents)

    assert float(forward.abs().max()) > 0.1
    assert torch.allclose(forward, reference, rtol=rtol, atol=atol)


@pytest.mark.parametrize("state_dtype", [torch.complex64, torch.complex128])
def test_torch_func_jvp_remains_active_under_no_grad(
    state_dtype: torch.dtype,
) -> None:
    parameter_dtype = (
        torch.float64 if state_dtype == torch.complex128 else torch.float32
    )
    parameters = torch.tensor(PARAMETERS, dtype=parameter_dtype)
    tangents = torch.tensor(TANGENTS, dtype=parameter_dtype)

    def program(values: torch.Tensor) -> torch.Tensor:
        return _real_state(_parameterized_circuit(values, state_dtype))

    _, reference = fq.jvp(program, parameters, tangents)
    with torch.no_grad():
        _, forward = torch.func.jvp(program, (parameters,), (tangents,))

    assert not forward.requires_grad
    torch.testing.assert_close(forward, reference, rtol=2e-5, atol=2e-6)


def test_forward_tangent_supports_reverse_differentiation() -> None:
    parameters = torch.tensor(PARAMETERS, dtype=torch.float64, requires_grad=True)
    tangents = torch.tensor(TANGENTS, dtype=torch.float64)
    direction = torch.tensor((0.40, -0.25, 0.60, 0.15), dtype=torch.float64)
    weights = torch.linspace(
        -1.0,
        1.0,
        _real_state(_parameterized_circuit(parameters, torch.complex128)).numel(),
        dtype=torch.float64,
    )

    def objective(values: torch.Tensor) -> torch.Tensor:
        _, tangent = torch.func.jvp(
            lambda current: _real_state(
                _parameterized_circuit(current, torch.complex128)
            ),
            (values,),
            (tangents,),
        )
        return (tangent * weights).sum()

    gradient = torch.autograd.grad(objective(parameters), parameters)[0]
    step = 1e-6
    with torch.no_grad():
        finite_difference = (
            objective(parameters + step * direction)
            - objective(parameters - step * direction)
        ) / (2.0 * step)

    assert float(gradient.abs().max()) > 1e-5
    torch.testing.assert_close(
        (gradient * direction).sum(),
        finite_difference,
        rtol=2e-7,
        atol=2e-9,
    )


@pytest.mark.parametrize("state_dtype", [torch.complex64, torch.complex128])
def test_forward_direction_supports_reverse_differentiation(
    state_dtype: torch.dtype,
) -> None:
    parameter_dtype = (
        torch.float64 if state_dtype == torch.complex128 else torch.float32
    )
    parameters = torch.tensor(PARAMETERS, dtype=parameter_dtype)
    tangent = torch.tensor(TANGENTS, dtype=parameter_dtype, requires_grad=True)
    weights = torch.linspace(
        -1.0,
        1.0,
        _real_state(_parameterized_circuit(parameters, state_dtype)).numel(),
        dtype=parameter_dtype,
    )

    def program(values: torch.Tensor) -> torch.Tensor:
        return _real_state(_parameterized_circuit(values, state_dtype))

    _, output_tangent = torch.func.jvp(program, (parameters,), (tangent,))
    gradient = torch.autograd.grad(
        (output_tangent * weights).sum(),
        tangent,
    )[0]

    def objective(direction: torch.Tensor) -> torch.Tensor:
        _, current = torch.func.jvp(program, (parameters,), (direction,))
        return (current * weights).sum()

    basis = torch.eye(parameters.numel(), dtype=parameter_dtype)
    with torch.no_grad():
        expected = torch.stack([objective(row) for row in basis])

    assert float(expected.abs().max()) > 1e-5
    tolerance = 2e-5 if state_dtype == torch.complex64 else 1e-12
    torch.testing.assert_close(gradient, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    ("state_dtype", "parameter_dtype", "rtol", "atol"),
    [
        (torch.complex64, torch.float32, 2e-5, 2e-6),
        (torch.complex128, torch.float64, 1e-12, 1e-14),
    ],
)
def test_vmap_jvp_uses_a_numerically_correct_functional_fallback(
    state_dtype: torch.dtype,
    parameter_dtype: torch.dtype,
    rtol: float,
    atol: float,
) -> None:
    parameters = torch.tensor(PARAMETERS, dtype=parameter_dtype)
    directions = torch.tensor(
        (
            TANGENTS,
            (0.32, -0.58, 0.19, 0.44),
            (-0.16, 0.07, 0.63, -0.51),
        ),
        dtype=parameter_dtype,
    )

    def program(values: torch.Tensor) -> torch.Tensor:
        return _real_state(_parameterized_circuit(values, state_dtype))

    def directional(direction: torch.Tensor) -> torch.Tensor:
        return torch.func.jvp(program, (parameters,), (direction,))[1]

    actual = torch.vmap(directional)(directions)
    expected = torch.stack([directional(direction) for direction in directions])

    assert float(actual.abs().max()) > 0.1
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", DEVICES)
def test_explicit_dual_tensors_track_parameters_and_initial_states(
    device: str,
) -> None:
    """Both supported forward-AD entry points agree on a mixed tangent."""

    dtype = torch.complex128
    parameter_dtype = torch.float64
    torch.manual_seed(123)
    state = torch.randn(2, 8, dtype=dtype, device=device)
    state = state / state.norm(dim=-1, keepdim=True)
    state_tangent = torch.randn_like(state)
    state_tangent = (
        state_tangent
        - (state_tangent.conj() * state).real.sum(dim=-1, keepdim=True) * state
    )
    state_tangent = state_tangent / state_tangent.norm(dim=-1, keepdim=True)
    parameters = torch.tensor(PARAMETERS, dtype=parameter_dtype, device=device)
    parameter_tangent = torch.tensor(TANGENTS, dtype=parameter_dtype, device=device)

    def program(initial_state: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        return _real_state(
            fq.Circuit(
                3,
                bsz=2,
                device=device,
                dtype=dtype,
                inputs=initial_state,
            )
            .h(0)
            .ry(0, values[0])
            .u3(1, values[1], 0.2, values[2])
            .cx(0, 1)
            .crx(1, 2, values[3])
            .cphase(0, 2, values[1])
            .rzz(0, 2, values[0])
        )

    _, forward = torch.func.jvp(
        program,
        (state, parameters),
        (state_tangent, parameter_tangent),
    )
    with torch.autograd.forward_ad.dual_level():
        dual_state = torch.autograd.forward_ad.make_dual(state, state_tangent)
        dual_parameters = torch.autograd.forward_ad.make_dual(
            parameters, parameter_tangent
        )
        explicit = torch.autograd.forward_ad.unpack_dual(
            program(dual_state, dual_parameters)
        ).tangent

    step = 1e-6
    finite_difference = (
        program(
            state + step * state_tangent,
            parameters + step * parameter_tangent,
        )
        - program(
            state - step * state_tangent,
            parameters - step * parameter_tangent,
        )
    ) / (2.0 * step)

    assert float(forward.abs().max()) > 0.1
    torch.testing.assert_close(forward, explicit, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(forward, finite_difference, rtol=2e-7, atol=2e-9)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_cuda_triton_forward_ad_selects_gate_paths(monkeypatch) -> None:
    from flagquantum.simulation.kernels.triton.statevector import gates

    torch.manual_seed(123)
    state = torch.randn(1, 32, dtype=torch.complex64, device="cuda")
    state = state / state.norm(dim=-1, keepdim=True)
    tangent = torch.randn_like(state)
    tangent = tangent - (tangent.conj() * state).real.sum() * state
    tangent = tangent / tangent.norm(dim=-1, keepdim=True)
    matrix = torch.tensor(
        [[0.8 + 0.1j, -0.5 + 0.2j], [0.5 - 0.2j, 0.8 + 0.1j]],
        dtype=torch.complex64,
        device="cuda",
    )

    matrix_calls = 0
    original_matrix_launch = gates._launch_single_qubit_matrix

    def count_matrix_launch(*args, **kwargs):
        nonlocal matrix_calls
        matrix_calls += 1
        return original_matrix_launch(*args, **kwargs)

    monkeypatch.setattr(gates, "_launch_single_qubit_matrix", count_matrix_launch)

    def matrix_program(value: torch.Tensor) -> torch.Tensor:
        return gates.single_qubit_matrix(value, matrix, qubit=2, n_qubits=5)

    _, matrix_tangent = torch.func.jvp(matrix_program, (state,), (tangent,))
    torch.testing.assert_close(
        matrix_tangent,
        gates._functional_single_qubit_matrix(tangent, matrix, 2, 5),
        rtol=2e-5,
        atol=2e-6,
    )
    assert matrix_calls == 0

    matrix_direction = torch.randn_like(matrix)
    _, parameter_tangent = torch.func.jvp(
        lambda operator: gates.single_qubit_matrix(
            state, operator, qubit=2, n_qubits=5
        ),
        (matrix,),
        (matrix_direction,),
    )
    torch.testing.assert_close(
        parameter_tangent,
        gates._functional_single_qubit_matrix(state, matrix_direction, 2, 5),
        rtol=2e-5,
        atol=2e-6,
    )
    assert matrix_calls == 0

    with torch.autograd.forward_ad.dual_level():
        dual_state = torch.autograd.forward_ad.make_dual(state, tangent)
        dual_matrix = torch.autograd.forward_ad.make_dual(matrix, matrix_direction)
        _, explicit = torch.autograd.forward_ad.unpack_dual(
            gates.single_qubit_matrix(dual_state, dual_matrix, qubit=2, n_qubits=5)
        )
    expected_explicit = gates._functional_single_qubit_matrix(
        tangent, matrix, 2, 5
    ) + gates._functional_single_qubit_matrix(state, matrix_direction, 2, 5)
    torch.testing.assert_close(explicit, expected_explicit, rtol=2e-5, atol=2e-6)
    assert matrix_calls == 1

    batched_state = torch.cat((state, 0.5 * state))
    batched_matrix = torch.stack((matrix, 0.5 * matrix))
    batched_direction = torch.stack((matrix_direction, -matrix_direction))
    _, batched_tangent = torch.func.jvp(
        lambda operator: gates.single_qubit_matrix(
            batched_state, operator, qubit=2, n_qubits=5
        ),
        (batched_matrix,),
        (batched_direction,),
    )
    torch.testing.assert_close(
        batched_tangent,
        gates._functional_single_qubit_matrix(batched_state, batched_direction, 2, 5),
        rtol=2e-5,
        atol=2e-6,
    )
    assert matrix_calls == 1

    matrix_calls = 0
    monkeypatch.setattr(gates, "_FUNCTORCH_NATIVE_SINGLE_QUBIT_MATRIX", True)
    _, matrix_tangent = torch.func.jvp(matrix_program, (state,), (tangent,))
    torch.testing.assert_close(
        matrix_tangent,
        original_matrix_launch(tangent, matrix, 2, 5),
        rtol=2e-5,
        atol=2e-6,
    )
    assert matrix_calls == 2

    _, parameter_tangent = torch.func.jvp(
        lambda operator: gates.single_qubit_matrix(
            state, operator, qubit=2, n_qubits=5
        ),
        (matrix,),
        (matrix_direction,),
    )
    torch.testing.assert_close(
        parameter_tangent,
        original_matrix_launch(state, matrix_direction, 2, 5),
        rtol=2e-5,
        atol=2e-6,
    )
    assert matrix_calls == 4

    with torch.autograd.forward_ad.dual_level():
        dual_state = torch.autograd.forward_ad.make_dual(state, tangent)
        dual_matrix = torch.autograd.forward_ad.make_dual(matrix, matrix_direction)
        _, explicit = torch.autograd.forward_ad.unpack_dual(
            gates.single_qubit_matrix(dual_state, dual_matrix, qubit=2, n_qubits=5)
        )
    expected_explicit = original_matrix_launch(
        tangent, matrix, 2, 5
    ) + original_matrix_launch(state, matrix_direction, 2, 5)
    torch.testing.assert_close(explicit, expected_explicit, rtol=2e-5, atol=2e-6)
    assert matrix_calls == 5

    _, batched_tangent = torch.func.jvp(
        lambda operator: gates.single_qubit_matrix(
            batched_state, operator, qubit=2, n_qubits=5
        ),
        (batched_matrix,),
        (batched_direction,),
    )
    torch.testing.assert_close(
        batched_tangent,
        original_matrix_launch(batched_state, batched_direction, 2, 5),
        rtol=2e-5,
        atol=2e-6,
    )
    assert matrix_calls == 7

    controls = torch.tensor([1, 4, 16, 2, 8, 1, 4, 16], device="cuda")
    targets = torch.tensor([2, 8, 1, 4, 16, 2, 8, 1], device="cuda")
    cx_calls = 0
    original_cx_launch = gates._launch_cx_sequence

    def count_cx_launch(*args, **kwargs):
        nonlocal cx_calls
        cx_calls += 1
        return original_cx_launch(*args, **kwargs)

    monkeypatch.setattr(gates, "_launch_cx_sequence", count_cx_launch)

    def cx_program(
        value: torch.Tensor,
        control_masks: torch.Tensor,
        target_masks: torch.Tensor,
    ) -> torch.Tensor:
        return gates.cx_sequence(
            value,
            control_masks=control_masks,
            target_masks=target_masks,
            reverse_control_masks=control_masks.flip(0),
            reverse_target_masks=target_masks.flip(0),
            n_qubits=5,
        )

    _, cx_tangent = torch.func.jvp(
        lambda value: cx_program(value, controls, targets),
        (state,),
        (tangent,),
    )
    torch.testing.assert_close(
        cx_tangent,
        original_cx_launch(tangent, controls, targets, 5),
        rtol=2e-5,
        atol=2e-6,
    )
    assert cx_calls == 2

    short_controls = controls[:2]
    short_targets = targets[:2]
    _, short_tangent = torch.func.jvp(
        lambda value: cx_program(value, short_controls, short_targets),
        (state,),
        (tangent,),
    )
    assert cx_calls == 2
    torch.testing.assert_close(
        short_tangent,
        gates._functional_cx_sequence(tangent, short_controls, short_targets, 5),
        rtol=2e-5,
        atol=2e-6,
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_cuda_triton_forward_tangent_is_reverse_differentiable(monkeypatch) -> None:
    from flagquantum.simulation.kernels.triton.statevector import gates

    monkeypatch.setattr(gates, "_FUNCTORCH_NATIVE_SINGLE_QUBIT_MATRIX", True)
    torch.manual_seed(321)
    state = torch.randn(1, 32, dtype=torch.complex64, device="cuda")
    matrix = torch.randn(2, 2, dtype=torch.complex64, device="cuda")
    state_direction = torch.randn_like(state)
    matrix_direction = torch.randn_like(matrix)
    weights = torch.randn(1, 32, device="cuda")

    actual_state = state.clone().requires_grad_()
    actual_matrix = matrix.clone().requires_grad_()
    _, tangent = torch.func.jvp(
        lambda values, operator: gates.single_qubit_matrix(
            values, operator, qubit=3, n_qubits=5
        ),
        (actual_state, actual_matrix),
        (state_direction, matrix_direction),
    )
    actual_gradients = torch.autograd.grad(
        (tangent.real * weights).sum(),
        (actual_state, actual_matrix),
    )

    reference_state = state.clone().requires_grad_()
    reference_matrix = matrix.clone().requires_grad_()
    _, reference_tangent = torch.func.jvp(
        lambda values, operator: gates._functional_single_qubit_matrix(
            values, operator, 3, 5
        ),
        (reference_state, reference_matrix),
        (state_direction, matrix_direction),
    )
    reference_gradients = torch.autograd.grad(
        (reference_tangent.real * weights).sum(),
        (reference_state, reference_matrix),
    )

    for actual, reference in zip(actual_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(actual, reference, rtol=3e-5, atol=3e-6)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_cuda_native_forward_direction_is_reverse_differentiable() -> None:
    from flagquantum.simulation.kernels.triton.statevector import gates

    torch.manual_seed(654)
    state = torch.randn(1, 32, dtype=torch.complex64, device="cuda")
    matrix = torch.randn(2, 2, dtype=torch.complex64, device="cuda")
    state_direction = torch.randn_like(state, requires_grad=True)
    matrix_direction = torch.randn_like(matrix, requires_grad=True)
    weights = torch.randn(1, 32, device="cuda")

    _, tangent = torch.func.jvp(
        lambda values, operator: gates.single_qubit_matrix(
            values, operator, qubit=3, n_qubits=5
        ),
        (state, matrix),
        (state_direction, matrix_direction),
    )
    gradients = torch.autograd.grad(
        (tangent.real * weights).sum(),
        (state_direction, matrix_direction),
    )

    reference_state_direction = state_direction.detach().clone().requires_grad_()
    reference_matrix_direction = matrix_direction.detach().clone().requires_grad_()
    _, reference_tangent = torch.func.jvp(
        lambda values, operator: gates._functional_single_qubit_matrix(
            values, operator, 3, 5
        ),
        (state, matrix),
        (reference_state_direction, reference_matrix_direction),
    )
    reference_gradients = torch.autograd.grad(
        (reference_tangent.real * weights).sum(),
        (reference_state_direction, reference_matrix_direction),
    )

    for actual, reference in zip(gradients, reference_gradients, strict=True):
        torch.testing.assert_close(actual, reference, rtol=3e-5, atol=3e-6)
