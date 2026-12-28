"""Classical angle derivatives and quantum gate shifts compose independently."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.parameter_shift import shift_jacobian, shift_vjp

pytestmark = pytest.mark.unit


def _measure(c):
    return torch.stack(
        [
            fq.run(c, outputs=fq.expectation(op)).expectation().squeeze()
            for op in (fq.X(0), fq.Z(0))
        ]
    )


def test_shared_scaled_and_negated_angle_without_simulator_graph():
    x = fq.Parameter("x")
    c = fq.Circuit(1, dtype="complex128").ry(0, 2 * x).ry(0, -x)
    v = torch.tensor([0.37], dtype=torch.float64)
    calls = []

    def evaluate(job):
        calls.append(job)
        return _measure(job)

    with torch.no_grad():
        j = shift_jacobian(c, v, evaluate)
    assert len(calls) == 4
    torch.testing.assert_close(j, torch.stack([v.cos(), -v.sin()]))
    direction = torch.tensor([0.7, 0.8], dtype=v.dtype)
    torch.testing.assert_close(shift_vjp(c, v, _measure, direction), direction @ j)
    assert c.parameter_names == ("x",)


def test_multifrequency_and_nonlinear_angles():
    a, b = fq.Parameter("a"), fq.Parameter("b")
    c = fq.Circuit(2, dtype="complex128").h(0).cry(0, 1, a).ry(1, a * b).rz(0, b)
    point = torch.tensor([0.2, -0.6], dtype=torch.float64)

    def probs(job):
        return fq.run(job, outputs=fq.probabilities()).probabilities

    def reference(x):
        return probs(c.bind_parameters(dict(zip(c.parameter_names, x, strict=True))))

    result = shift_jacobian(c, point, probs)
    torch.testing.assert_close(
        result,
        torch.autograd.functional.jacobian(reference, point),
        atol=1e-9,
        rtol=1e-8,
    )


def test_invalid_inputs_and_output_shapes():
    c = fq.Circuit(1).rx(0, fq.Parameter("x"))
    v = torch.ones(1)
    with pytest.raises(ValueError, match="one real"):
        shift_jacobian(c, torch.ones(2), _measure)
    with pytest.raises(ValueError, match="shape"):
        shift_vjp(c, v, _measure, torch.ones(1))
    with pytest.raises(TypeError, match="real"):
        shift_jacobian(c, v, lambda _: torch.tensor(1j))
    results = iter([torch.ones(2), torch.ones(1)])
    with pytest.raises(ValueError, match="shape"):
        shift_jacobian(c, v, lambda _: next(results))


def test_directional_derivative_and_unsupported_rule(monkeypatch):
    from flagquantum.algorithms.parameter_shift import shift_jvp

    c = fq.Circuit(1, dtype="complex128").ry(0, fq.Parameter("x"))
    x = torch.tensor([0.34], dtype=torch.float64)
    torch.testing.assert_close(
        shift_jvp(c, x, _measure, 2 * x), 2 * x * torch.cat([x.cos(), -x.sin()])
    )
    with pytest.raises(ValueError, match="direction"):
        shift_jvp(c, x, _measure, torch.ones(2))
    monkeypatch.setattr("flagquantum.algorithms.parameter_shift.OPERATOR_SCHEMAS", {})
    with pytest.raises(ValueError, match="instruction 0"):
        shift_jacobian(c, x, _measure)


def test_plain_circuit_with_mid_measurement_is_dynamic() -> None:
    with pytest.raises(ValueError, match="static"):
        shift_jacobian(
            fq.Circuit(1).rx(0, fq.Parameter("x")).measure(0), torch.ones(1), _measure
        )


def test_shift_jobs_are_bound_and_reconstruct_the_derivative() -> None:
    from flagquantum.algorithms.parameter_shift import shift_jobs

    theta = fq.Parameter("theta")
    c = fq.Circuit(1).ry(0, 2 * theta).ry(0, -theta)
    jobs = list(shift_jobs(c, torch.tensor([0.3])))
    assert len(jobs) == 4
    assert all(not job.is_parameterized() for job, _ in jobs)
    total = sum(_measure(job)[1] * weights for job, weights in jobs)
    torch.testing.assert_close(total, -torch.tensor([0.3]).sin())
