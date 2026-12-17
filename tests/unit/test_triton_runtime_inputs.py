"""Contract checks for named Triton plan reuse without a GPU."""

import weakref

import pytest
import torch

import flagquantum as fq
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.runtime import execution_plan_contract as codec
from flagquantum.runtime import simulation_routes
from flagquantum.runtime.executors.statevector import triton_local

pytestmark = pytest.mark.unit


@pytest.fixture
def named(monkeypatch):
    monkeypatch.setattr(simulation_routes, "_require_triton_cuda", lambda _: None)
    monkeypatch.setattr(
        "flagquantum.runtime.backend_registry.resolve_platform_device", torch.device
    )
    angles = []

    def execute(program, **kwargs):
        angles.append(float(program.instructions[0].params["theta"]))
        return torch.tensor([[1, 0]], dtype=torch.complex64)

    monkeypatch.setattr(triton_local, "execute_local_triton", execute)

    def create(angle):
        circuit = fq.Circuit(1, dtype=torch.complex64).ry(0, angle)
        options = fq.ExecutionOptions(
            backend="triton", device="cuda:0", require_gradients=False
        )
        return fq.run(circuit, inputs={"x": 0.25}, options=options).plan

    return create, angles


@pytest.mark.parametrize("restore", [False, True])
def test_validate_each_attempt_without_decoding(named, monkeypatch, restore):
    create, angles = named
    plan = create(fq.Parameter("x"))
    if restore:
        plan = fq.ExecutionPlan.from_json(plan.to_json())
    fq.run(plan, inputs={"x": 0.125})
    monkeypatch.setattr(
        codec, "_inspect_plan_payload", lambda *a, **kw: pytest.fail("decoded twice")
    )
    value = torch.tensor(0.75, dtype=torch.float32)
    ref = weakref.ref(value)
    fq.run(plan, inputs={"x": value})
    del value
    assert ref() is None
    assert angles == [0.25, 0.125, 0.75]
    for bad in (
        {"y": 0.1},
        {"x": float("nan")},
        {"x": torch.tensor(1.0, dtype=torch.float64)},
    ):
        with pytest.raises(ValidationError):
            fq.run(plan, inputs=bad)
    with pytest.raises(CapabilityError):
        fq.run(
            plan,
            inputs={"x": torch.tensor(0.5, dtype=torch.float32, requires_grad=True)},
        )
    assert len(angles) == 3


def test_reject_modified_live_layer(named):
    create, angles = named
    plan = create(fq.Parameter("x"))
    fq.run(plan, inputs={"x": 0.5})
    plan.layers[0].instructions[0].params["theta"] = 0.75
    with pytest.raises(codec.ExecutionPlanContractError):
        fq.run(plan, inputs={"x": 0.625})
    assert angles == [0.25, 0.5]


def test_expression_rechecks_overflow(named):
    create, angles = named
    plan = create(2 * fq.Parameter("x") + 0.125)
    fq.run(plan, inputs={"x": 0.5})
    assert angles == [0.625, 1.125]
    with pytest.raises(ValidationError):
        fq.run(plan, inputs={"x": 3.0e38})
