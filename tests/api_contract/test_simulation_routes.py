"""Unified routes preserve public execution and first-order training semantics."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("backend", ["torch", "pytorch", "jax"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_cpu_bell_state_and_serialized_replay(backend, precision):
    if backend == "jax":
        pytest.importorskip("jax")
    circuit = fq.Circuit(2, dtype=getattr(torch, precision)).h(0).cx(0, 1)
    options = fq.ExecutionOptions(backend=backend, device="cpu", mode="statevector")
    direct = fq.run(circuit, options=options)
    restored = fq.ExecutionPlan.from_dict(direct.plan.to_dict())
    replay = fq.run(restored)
    expected = torch.tensor([[1, 0, 0, 1]], dtype=getattr(torch, precision)) / 2**0.5
    torch.testing.assert_close(direct.statevector(), expected)
    torch.testing.assert_close(replay.statevector(), expected)
    assert restored.identity == direct.plan.identity
    if backend == "jax":
        assert direct.runtime["simulation_engine"] == "jax_statevector"


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_named_angle_gradients_and_optimizer_update(backend, precision):
    if backend == "jax":
        pytest.importorskip("jax")
    real = torch.float64 if precision == "complex128" else torch.float32
    angle = torch.nn.Parameter(torch.tensor(0.7, dtype=real))
    circuit = (
        fq.Circuit(2, dtype=getattr(torch, precision))
        .ry(0, fq.Parameter("theta"))
        .cx(0, 1)
    )
    options = fq.ExecutionOptions(backend=backend, device="cpu", require_gradients=True)
    first = fq.run(circuit, options=options, inputs={"theta": angle})
    plan = first.plan
    optimizer = torch.optim.SGD([angle], lr=0.2)
    initial = first.statevector()[0, 3].abs().square()
    initial.backward()
    torch.testing.assert_close(angle.grad, angle.detach().sin() / 2)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    second = fq.run(plan, inputs={"theta": angle})
    loss = second.statevector()[0, 3].abs().square()
    assert loss.detach() < initial.detach()
    loss.backward()
    torch.testing.assert_close(angle.grad, angle.detach().sin() / 2)


@pytest.mark.parametrize(
    "backend,device", [("jax", "flagos"), ("triton", "cpu"), ("triton", "cuda")]
)
def test_invalid_builtin_combinations_fail_before_device_discovery(backend, device):
    with pytest.raises(ValidationError, match="does not support device"):
        fq.plan(
            fq.Circuit(1), options=fq.ExecutionOptions(backend=backend, device=device)
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_tle_flagos_does_not_silently_run_torch(fallback):
    with pytest.raises(CapabilityError, match="FlagOS TLE kernels"):
        fq.run(
            fq.Circuit(1).h(0),
            options=fq.ExecutionOptions(
                backend="triton",
                device="flagos",
                allow_backend_fallback=fallback,
            ),
        )


def test_jax_executor_can_be_replaced_without_changing_public_consumer(monkeypatch):
    pytest.importorskip("jax")
    circuit = fq.Circuit(1).x(0)
    plan = fq.plan(circuit, options=fq.ExecutionOptions(backend="jax", device="cpu"))
    calls = []

    def substitute(program, *, device, precision):
        calls.append((program.n_wires, device, precision))
        return torch.tensor([[0, 1]], dtype=getattr(torch, precision))

    monkeypatch.setattr(
        "flagquantum.runtime.executors.jax.statevector.local.execute_local_jax",
        substitute,
    )
    torch.testing.assert_close(
        fq.run(plan).statevector(), torch.tensor([[0, 1]], dtype=torch.complex64)
    )
    assert calls == [(1, "cpu", "complex64")]


def test_jax_rejects_unified_mps_instead_of_changing_representation():
    with pytest.raises(CapabilityError, match="noiseless statevector"):
        fq.plan(
            fq.Circuit(2),
            options=fq.ExecutionOptions(backend="jax", device="cpu", mode="mps"),
        )


def test_jax_empty_program_returns_zero_basis_state():
    pytest.importorskip("jax")
    result = fq.run(
        fq.Circuit(2), options=fq.ExecutionOptions(backend="jax", device="cpu")
    )
    torch.testing.assert_close(
        result.statevector(), torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64)
    )


def test_jax_dependency_failure_is_actionable(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "jax", None)
    with pytest.raises(CapabilityError, match="JAX device.*unavailable"):
        fq.plan(fq.Circuit(1), options=fq.ExecutionOptions(backend="jax", device="cpu"))
