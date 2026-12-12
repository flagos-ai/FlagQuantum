"""Unified routes preserve public execution and first-order training semantics."""

from __future__ import annotations

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("backend", ["torch", "pytorch", "jax"])
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
@pytest.mark.parametrize("device", ["cpu", "cpu:0"])
def test_cpu_bell_state_and_serialized_replay(backend, precision, device):
    if backend == "jax":
        pytest.importorskip("jax")
    circuit = fq.Circuit(2, dtype=getattr(torch, precision)).h(0).cx(0, 1)
    options = fq.ExecutionOptions(backend=backend, device=device, method="statevector")
    direct = fq.run(circuit, options=options)
    payload = direct.plan.to_dict()
    assert payload["requested_options"]["device"] == device
    assert payload["decision"]["device"] == (device if backend == "jax" else "cpu")
    restored = fq.ExecutionPlan.from_dict(payload)
    replay = fq.run(restored)
    expected = torch.tensor([[1, 0, 0, 1]], dtype=getattr(torch, precision)) / 2**0.5
    torch.testing.assert_close(direct.statevector(), expected)
    torch.testing.assert_close(replay.statevector(), expected)
    assert direct.statevector().device == torch.device("cpu")
    assert replay.statevector().device == torch.device("cpu")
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


@pytest.mark.parametrize("backend,device", [("jax", "flagos"), ("triton", "cpu")])
def test_invalid_builtin_combinations_fail_before_device_discovery(backend, device):
    with pytest.raises(ValidationError, match="does not support device"):
        fq.plan(
            fq.Circuit(1), options=fq.ExecutionOptions(backend=backend, device=device)
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_tle_flagos_does_not_silently_run_torch(fallback, monkeypatch):
    from flagquantum.compute.local.contracts import PlatformUnavailableError

    def unavailable(device):
        raise PlatformUnavailableError("test platform is unavailable")

    with monkeypatch.context() as patch:
        # Resolve the registry while the real platform resolver is still visible.
        patch.setattr(
            "flagquantum.runtime.backend_registry.resolve_platform_device", unavailable
        )
        patch.setattr("flagquantum.compute.local.resolve_platform_device", unavailable)
        with pytest.raises(CapabilityError, match="FlagOS TLE kernels"):
            fq.run(
                fq.Circuit(1).h(0),
                options=fq.ExecutionOptions(
                    backend="triton",
                    device="flagos",
                    allow_backend_fallback=fallback,
                ),
            )

    result = fq.run(
        fq.Circuit(1).x(0), options=fq.ExecutionOptions(backend="torch", device="cpu")
    )
    torch.testing.assert_close(
        result.statevector(), torch.tensor([[0, 1]], dtype=torch.complex64)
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


def test_triton_cuda_executor_replay_does_not_require_flagos(monkeypatch):
    import sys

    from flagquantum.runtime import simulation_routes
    from flagquantum.runtime.executors.statevector import triton_local

    calls = []

    def require_cuda(device):
        assert device == "cuda:0"

    def substitute(program, *, device, precision):
        calls.append((program.n_wires, device, precision))
        return torch.tensor([[0, 1]], dtype=torch.complex64)

    monkeypatch.setitem(sys.modules, "torch_fl", None)
    monkeypatch.setitem(sys.modules, "triton.experimental.tle", None)
    monkeypatch.setattr(simulation_routes, "_require_triton_cuda", require_cuda)
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )
    monkeypatch.setattr(triton_local, "execute_local_triton", substitute)
    plan = fq.plan(
        fq.Circuit(1).x(0),
        options=fq.ExecutionOptions(backend="triton", device="cuda:0"),
    )
    result = fq.run(fq.ExecutionPlan.from_dict(plan.to_dict()))
    torch.testing.assert_close(
        result.statevector(), torch.tensor([[0, 1]], dtype=torch.complex64)
    )
    assert result.runtime["simulation_engine"] == "triton_cuda_statevector"
    assert calls == [(1, "cuda:0", "complex64")]


def test_jax_rejects_unified_mps_instead_of_changing_representation():
    with pytest.raises(CapabilityError, match="noiseless statevector"):
        fq.plan(
            fq.Circuit(2),
            options=fq.ExecutionOptions(backend="jax", device="cpu", method="mps"),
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


@pytest.mark.parametrize("backend", ["jax", "triton"])
@pytest.mark.parametrize(
    "option_changes,message",
    [
        ({"batch_size": 2}, "batch_size=1"),
        ({"method": "mps"}, "noiseless statevector"),
        ({"shots": 10}, "without shots"),
    ],
)
def test_unsupported_workload_fails_before_device_discovery(
    backend, option_changes, message, monkeypatch
):
    def unexpected_discovery(*args, **kwargs):
        pytest.fail("unsupported workload reached device discovery")

    monkeypatch.setattr(
        "flagquantum.compute.local.resolve_platform_device", unexpected_discovery
    )
    monkeypatch.setattr(
        "flagquantum.runtime.executors.jax.statevector.local.require_jax_device",
        unexpected_discovery,
    )
    device = "cpu" if backend == "jax" else "flagos"
    with pytest.raises(CapabilityError, match=message):
        fq.plan(
            fq.Circuit(2, bsz=option_changes.get("batch_size", 1)),
            options=fq.ExecutionOptions(
                backend=backend, device=device, **option_changes
            ),
        )


def test_tle_rejects_complex128_before_device_discovery(monkeypatch):
    def unexpected_discovery(*args, **kwargs):
        pytest.fail("unsupported precision reached device discovery")

    monkeypatch.setattr(
        "flagquantum.compute.local.resolve_platform_device", unexpected_discovery
    )
    with pytest.raises(CapabilityError, match="complex64 only"):
        fq.plan(
            fq.Circuit(1, dtype=torch.complex128),
            options=fq.ExecutionOptions(backend="triton", device="flagos"),
        )


@pytest.mark.parametrize("fallback", [False, True])
def test_jax_cuda_does_not_silently_select_cpu(fallback, monkeypatch):
    import sys
    from types import SimpleNamespace

    requested_platforms = []

    def devices(platform):
        requested_platforms.append(platform)
        if platform == "gpu":
            raise RuntimeError("test CUDA runtime is unavailable")
        pytest.fail("explicit CUDA request attempted CPU discovery")

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(devices=devices))
    with pytest.raises(CapabilityError, match="JAX device.*unavailable"):
        fq.plan(
            fq.Circuit(1),
            options=fq.ExecutionOptions(
                backend="jax", device="cuda", allow_backend_fallback=fallback
            ),
        )
    assert requested_platforms == ["gpu"]
