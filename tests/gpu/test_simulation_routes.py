"""Real hardware route conformance; explicit lane selection fails closed.

FQ_SIMULATION_ROUTE=torch:cuda|jax:cuda|torch:flagos|triton:cuda|triton:flagos selects
one required route. FQ_SIMULATION_DEVICE may select an indexed device.
These tests never substitute an executor or copy execution to CPU.
"""

import os

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError
from flagquantum.runtime.execution_plan_contract import ExecutionPlanContractError

pytestmark = [pytest.mark.gpu, pytest.mark.integration]
ROUTES = [
    ("torch", "cuda"),
    ("jax", "cuda"),
    ("torch", "flagos"),
    ("triton", "cuda"),
    ("triton", "flagos"),
]


@pytest.fixture(params=ROUTES, ids=lambda r: ":".join(r))
def route(request):
    backend, family = request.param
    required = os.environ.get("FQ_SIMULATION_ROUTE")
    if required and required not in {":".join(r) for r in ROUTES}:
        pytest.fail(f"Invalid FQ_SIMULATION_ROUTE: {required}")
    if required and required != f"{backend}:{family}":
        pytest.skip("another dedicated hardware lane")
    device = os.environ.get("FQ_SIMULATION_DEVICE", family)
    if device.split(":", 1)[0] != family:
        pytest.fail("FQ_SIMULATION_DEVICE must match the selected route")
    try:
        from flagquantum.compute.local import resolve_platform_device

        physical_device = resolve_platform_device(device)
        if physical_device.type == "cpu":
            pytest.fail("accelerator route resolved to CPU")
        if physical_device.index is None:
            physical_device = torch.empty(0, device=physical_device).device
        if ":" in device:
            assert physical_device.index == int(device.split(":", 1)[1])
        fq.plan(
            fq.Circuit(1), options=fq.ExecutionOptions(backend=backend, device=device)
        )
    except (
        CapabilityError,
        RuntimeError,
        ImportError,
        ExecutionPlanContractError,
    ) as error:
        if required:
            pytest.fail(f"Required hardware route is unavailable: {error}")
        pytest.skip(str(error))
    return backend, device, physical_device


def test_bell_state_and_replay(route):
    backend, device, physical_device = route
    options = fq.ExecutionOptions(backend=backend, device=device)
    first = fq.run(fq.Circuit(3).h(2).cx(2, 0), options=options)
    restored = fq.ExecutionPlan.from_dict(first.plan.to_dict())
    second = fq.run(restored)
    expected = torch.tensor([[1, 0, 0, 0, 0, 1, 0, 0]], dtype=torch.complex64) / 2**0.5
    for result in (first, second):
        state = result.statevector()
        assert state.device == physical_device
        torch.testing.assert_close(state.cpu(), expected, atol=2e-5, rtol=2e-5)
    if backend == "jax":
        assert first.runtime["simulation_engine"] == "jax_statevector"
        assert first.runtime["jax_platform"] == "gpu"
    if backend == "triton" and device.split(":", 1)[0] == "cuda":
        assert first.runtime["simulation_engine"] == "triton_cuda_statevector"
        assert first.runtime["compiler_target"] == "cuda"
    if backend == "triton" and device.split(":", 1)[0] == "flagos":
        assert first.runtime["simulation_engine"] == "triton_tle_statevector"
        from flagquantum.simulation.kernels.flagtree import require_flagos_tle

        assert require_flagos_tle(device)
        from flagquantum.simulation.kernels.provenance import triton_compiler_provenance

        assert triton_compiler_provenance()[0] == "flagtree"


@pytest.mark.parametrize("rz_wire,control,target", [(4, 4, 0), (4, 0, 4)])
def test_statevector_gate_fusion(route, monkeypatch, rz_wire, control, target):
    backend, device, physical_device = route
    if backend != "triton":
        pytest.skip("requires the Triton fusion path")

    from flagquantum.simulation.statevector import triton_program

    launches = []
    launch = triton_program._launch_rz_cx_ry_cx

    def record_launch(state, rz, ry, phase_wire, control_wire, target_wire):
        launches.append((phase_wire, control_wire, target_wire))
        return launch(state, rz, ry, phase_wire, control_wire, target_wire)

    monkeypatch.setattr(triton_program, "_launch_rz_cx_ry_cx", record_launch)
    circuit = (
        fq.Circuit(5, dtype=torch.complex64)
        .h(control)
        .h(target)
        .rz(rz_wire, 0.31)
        .cx(control, target)
        .ry(target, 0.72)
        .cx(control, target)
    )
    with torch.no_grad():
        expected = fq.run(circuit, options=fq.ExecutionOptions(device="cpu"))
        actual = fq.run(
            circuit, options=fq.ExecutionOptions(backend=backend, device=device)
        )
    assert launches == [(rz_wire, control, target)]
    assert actual.statevector().device == physical_device
    torch.testing.assert_close(
        actual.statevector().cpu(), expected.statevector(), atol=2e-5, rtol=2e-5
    )


def test_training_and_optimizer_update(route):
    backend, device, physical_device = route
    angle = torch.nn.Parameter(torch.tensor(0.7))
    circuit = fq.Circuit(3).ry(2, fq.Parameter("theta")).cx(2, 0).rz(0, 0.41)
    options = fq.ExecutionOptions(
        backend=backend, device=device, require_gradients=True
    )
    first = fq.run(circuit, options=options, inputs={"theta": angle})
    assert first.statevector().device == physical_device
    plan = fq.ExecutionPlan.from_dict(first.plan.to_dict())
    optimizer = torch.optim.SGD([angle], lr=0.2)
    initial = first.statevector()[0, 5].abs().square()
    initial.backward()
    torch.testing.assert_close(
        angle.grad, angle.detach().sin() / 2, atol=2e-5, rtol=2e-5
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss = fq.run(plan, inputs={"theta": angle}).statevector()[0, 5].abs().square()
    assert loss.detach().cpu() < initial.detach().cpu()
    loss.backward()
    torch.testing.assert_close(
        angle.grad, angle.detach().sin() / 2, atol=2e-5, rtol=2e-5
    )


def test_empty_circuit_stays_on_requested_device(route):
    backend, device, physical_device = route
    result = fq.run(
        fq.Circuit(2), options=fq.ExecutionOptions(backend=backend, device=device)
    )
    state = result.statevector()
    assert state.device == physical_device
    torch.testing.assert_close(
        state.cpu(), torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64)
    )


def test_copyable_route_example(route, monkeypatch):
    import importlib
    import sys

    backend, device, _ = route
    family = device.split(":", 1)[0]
    example_name = f"{backend}_{family}"
    if backend == "triton":
        example_name += "_statevector"
    example = importlib.import_module(f"examples.simulation.routes.{example_name}")
    monkeypatch.setattr(sys, "argv", [example.__file__, "--device", device])
    example.main()
