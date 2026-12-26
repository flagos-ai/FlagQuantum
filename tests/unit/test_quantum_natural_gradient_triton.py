"""Productized Triton QNG plan: automatic gate plan, CUDA graph and parity."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.optimization import QNG, QNGOptimizer
from flagquantum.algorithms.optimization.qng_triton import _derive_gate_plan
from flagquantum.errors import CapabilityError
from flagquantum.gradients import metric_tensor

pytestmark = pytest.mark.unit


def test_gate_plan_is_derived_from_circuit_angle_dependencies() -> None:
    def builder(theta: torch.Tensor) -> fq.Circuit:
        return (
            fq.Circuit(2, dtype=torch.complex64)
            .ry(0, theta[0])
            .rz(1, theta[1] * 2.0)
            .cx(0, 1)
            .ry(1, theta[0])
        )

    plan, qubits, dtype = _derive_gate_plan(builder, torch.tensor([0.2, -0.1]))
    assert qubits == 2
    assert dtype == torch.complex64
    assert [(gate.name, gate.parameter, gate.scale) for gate in plan] == [
        ("ry", 0, 1.0),
        ("rz", 1, 2.0),
        ("cx", None, 1.0),
        ("ry", 0, 1.0),
    ]


def test_gate_plan_rejects_a_parameter_that_no_gate_uses() -> None:
    def builder(theta: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(1).ry(0, theta[0])

    with pytest.raises(CapabilityError, match="no parameterized gate"):
        _derive_gate_plan(builder, torch.tensor([0.2, 0.3]))


def test_gate_plan_rejects_a_nonlinear_angle() -> None:
    def builder(theta: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(1).ry(0, theta[0] * theta[0])

    with pytest.raises(CapabilityError, match="affine gate angles"):
        _derive_gate_plan(builder, torch.tensor([0.4]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.gpu
@pytest.mark.triton
def test_triton_qng_plan_metric_and_graph_replay_match_metric_tensor() -> None:
    triton = pytest.importorskip("triton")
    del triton

    def builder(theta: torch.Tensor) -> fq.Circuit:
        return fq.algorithms.hardware_efficient_ansatz(
            2,
            2,
            theta,
            rotations=("ry", "rz"),
            entanglement="linear",
            device=theta.device,
        )

    count = fq.algorithms.hardware_efficient_parameter_count(2, 2, ("ry", "rz"))
    parameters = 0.02 * torch.randn(count, device="cuda")
    options = fq.ExecutionOptions(
        backend="pytorch", method="statevector", precision="complex64", device="cuda"
    )
    baseline = metric_tensor(builder, parameters, options=options)
    plan = QNG(builder, parameters, damping=1e-3)
    first = plan.metric(parameters)
    torch.testing.assert_close(first, baseline, atol=1e-5, rtol=1e-5)

    second_parameters = 0.02 * torch.randn(count, device="cuda")
    second = plan.metric(second_parameters)
    expected_second = metric_tensor(builder, second_parameters, options=options)
    torch.testing.assert_close(second, expected_second, atol=1e-5, rtol=1e-5)
    assert plan._graph is not None

    third_parameters = 0.02 * torch.randn(count, device="cuda")
    third = plan.metric(third_parameters)
    expected_third = metric_tensor(builder, third_parameters, options=options)
    torch.testing.assert_close(third, expected_third, atol=1e-5, rtol=1e-5)

    gradient = torch.randn(count, device="cuda")
    result = plan.direction(third_parameters, gradient)
    system = third.reshape(count, count) + 1e-3 * torch.eye(
        count, device="cuda", dtype=third.dtype
    )
    torch.testing.assert_close(
        system @ result.direction, gradient, atol=1e-4, rtol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.gpu
@pytest.mark.triton
def test_qng_optimizer_steps_from_an_objective() -> None:
    pytest.importorskip("triton")

    def builder(theta: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(2).ry(0, theta[0]).rz(0, theta[1]).cx(0, 1)

    parameters = torch.tensor([0.2, -0.1], device="cuda")
    plan = QNG(builder, parameters, damping=1e-3, use_cuda_graph=False)
    optimizer = QNGOptimizer(plan, lr=0.03)
    before = parameters.clone()
    calls = 0

    def objective(theta: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return (theta * theta).sum()

    direction = plan.direction(parameters, 2.0 * parameters).direction
    updated, cost = optimizer.step_and_cost(objective, parameters)
    assert torch.equal(parameters, before)
    torch.testing.assert_close(updated, parameters - 0.03 * direction)
    torch.testing.assert_close(cost, (parameters * parameters).sum())
    assert calls == 1

    calls = 0
    result = optimizer.minimize(objective, parameters, steps=2)
    assert result.steps == 2
    assert len(result.history) == 2
    assert result.evaluations == 3
    assert calls == 3
    torch.testing.assert_close(result.history[0], float(cost))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.gpu
@pytest.mark.triton
def test_optimize_hybrid_reuses_a_prepared_qng_plan() -> None:
    pytest.importorskip("triton")
    from flagquantum.algorithms.optimization import OptimizationStage

    def builder(theta: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(1).ry(0, theta[0]).rz(0, theta[1])

    initial = torch.tensor([0.3, -0.2], device="cuda")
    plan = QNG(builder, initial, damping=1e-3, use_cuda_graph=False)
    stages = (OptimizationStage("quantum", "qng", steps=2, lr=0.2),)

    result = fq.algorithms.optimization.optimize_hybrid(
        lambda groups: groups["quantum"].square().sum(),
        {"quantum": initial},
        stages,
        qng_plan=plan,
    )
    # Check exact agreement with a manual two-step QNG recursion.
    point = initial.clone()
    manual_history = []
    for _ in range(2):
        leaf = point.detach().clone().requires_grad_(True)
        gradient = torch.autograd.grad((leaf * leaf).sum(), leaf)[0]
        metric = plan.metric(point).reshape(2, 2)
        direction = torch.linalg.solve(
            metric + 1e-3 * torch.eye(2, device="cuda", dtype=metric.dtype),
            gradient,
        )
        point = point - 0.2 * direction
        manual_history.append(float((point * point).sum()))
    torch.testing.assert_close(result.parameters["quantum"], point)
    torch.testing.assert_close(
        torch.tensor(result.history), torch.tensor(manual_history)
    )
    assert all(record.quantum_metric_seconds is not None for record in result.records)
    assert all(record.linear_solve_seconds is not None for record in result.records)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.gpu
@pytest.mark.triton
def test_run_hybrid_vqe_passes_a_qng_plan_through() -> None:
    pytest.importorskip("triton")
    from flagquantum.algorithms.optimization import OptimizationStage
    from flagquantum.algorithms.primitives.hamiltonian import Hamiltonian, pauli_term

    def builder(theta: torch.Tensor) -> fq.Circuit:
        return fq.Circuit(1).rx(0, theta=theta[0])

    initial = torch.tensor([0.17], device="cuda")
    plan = QNG(builder, initial, damping=1e-3, use_cuda_graph=False)
    result = fq.algorithms.run_hybrid_vqe(
        builder,
        initial,
        Hamiltonian([pauli_term(1.0, "Z", (0,))]),
        stages=(OptimizationStage("quantum", "qng", steps=1, lr=0.1),),
        qng_plan=plan,
    )
    assert result.records[0].quantum_metric_seconds is not None
    assert len(result.history) == 1
