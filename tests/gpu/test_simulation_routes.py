"""Real hardware route conformance; explicit lane selection fails closed.

FQ_SIMULATION_ROUTE=torch:cuda|jax:cuda|torch:flagos|triton:flagos selects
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
ROUTES = [("torch", "cuda"), ("jax", "cuda"), ("torch", "flagos"), ("triton", "flagos")]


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
    return backend, device


def test_bell_state_and_replay(route):
    backend, device = route
    options = fq.ExecutionOptions(backend=backend, device=device)
    first = fq.run(fq.Circuit(3).h(2).cx(2, 0), options=options)
    restored = fq.ExecutionPlan.from_dict(first.plan.to_dict())
    second = fq.run(restored)
    expected = torch.tensor([[1, 0, 0, 0, 0, 1, 0, 0]], dtype=torch.complex64) / 2**0.5
    for result in (first, second):
        state = result.statevector()
        assert state.device.type == device.split(":", 1)[0]
        if ":" in device:
            assert state.device.index == int(device.split(":")[1])
        torch.testing.assert_close(state.cpu(), expected, atol=2e-5, rtol=2e-5)
    if backend == "triton":
        assert first.runtime["simulation_engine"] == "triton_tle_statevector"
        from flagquantum.simulation.kernels.flagtree import require_flagos_tle

        assert require_flagos_tle(device)
        from flagquantum.simulation.kernels.provenance import triton_compiler_provenance

        assert triton_compiler_provenance()[0] == "flagtree"


def test_training_and_optimizer_update(route):
    backend, device = route
    angle = torch.nn.Parameter(torch.tensor(0.7))
    circuit = fq.Circuit(3).ry(2, fq.Parameter("theta")).cx(2, 0).rz(0, 0.41)
    options = fq.ExecutionOptions(
        backend=backend, device=device, require_gradients=True
    )
    first = fq.run(circuit, options=options, inputs={"theta": angle})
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
    backend, device = route
    result = fq.run(
        fq.Circuit(2), options=fq.ExecutionOptions(backend=backend, device=device)
    )
    state = result.statevector()
    assert state.device.type == device.split(":", 1)[0]
    torch.testing.assert_close(
        state.cpu(), torch.tensor([[1, 0, 0, 0]], dtype=torch.complex64)
    )
