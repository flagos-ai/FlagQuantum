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


def test_direct_template_first_run_matches_standard_codec(named, monkeypatch):
    create, angles = named
    with monkeypatch.context() as patch:
        patch.setattr(
            codec,
            "_inspect_plan_payload",
            lambda *a, **kw: pytest.fail("decoded new plan"),
        )
        plan = create(fq.Parameter("x"))
    prepared = codec.local_statevector_execution(plan)
    assert prepared is not None and prepared.binding is not None
    assert (
        prepared.program.instructions[0].params
        is not plan.layers[0].instructions[0].params
    )
    monkeypatch.setattr(codec, "_named_snapshot", lambda *a, **kw: (None, None))
    reference = create(fq.Parameter("x"))
    assert plan._contract_payload_json == reference._contract_payload_json
    assert angles == [0.25, 0.25]


def test_direct_names_preserve_expression_and_tensor_checks():
    from flagquantum.runtime import _runtime_inputs as runtime

    x, y = fq.Parameter("x"), fq.Parameter("y")
    c = fq.Circuit(2).rx(0, y).ry(1, x).rx(0, y)
    assert runtime.validate_runtime_program(c.to_ir()) == frozenset({"x", "y"})
    c.rz(0, x + y)
    assert runtime.validate_runtime_program(c.to_ir()) is None
    assert runtime.parameter_names(c.to_ir()) == ("x", "y")
    c.ry(0, torch.tensor(0.2))
    with pytest.raises(CapabilityError, match="tensor literals"):
        runtime.validate_runtime_program(c.to_ir())


def test_runtime_scalar_checks_converted_precision(named):
    create, angles = named
    plan = create(fq.Parameter("x"))
    for value in (
        1e100,
        -1e100,
        torch.tensor(float("inf")),
        torch.tensor(float("nan")),
    ):
        with pytest.raises(ValidationError, match="finite"):
            fq.run(plan, inputs={"x": value})
    assert angles == [0.25]


def test_cached_wiring_preserves_live_environment_checks(named, monkeypatch):
    create, angles = named
    plan = create(fq.Parameter("x"))
    prepared = codec.local_statevector_execution(plan)
    assert prepared is not None and prepared.binding is not None
    wiring = prepared.binding.graph_structure
    assert wiring == (("ry", (0,), ("theta",)),)
    with monkeypatch.context() as changed:
        changed.setenv("FQ_DISTRIBUTED_PROFILE", "development")
        changed.setenv("FQ_LOCAL_WORLD_SIZE", "2")
        with pytest.raises(codec.ExecutionPlanContractError) as captured:
            fq.run(plan, inputs={"x": 0.5})
        assert captured.value.reason_code == "world_size_mismatch"
    first = fq.run(plan, inputs={"x": 0.75})
    second = fq.run(plan, inputs={"x": 0.125})
    assert first.plan is second.plan is plan
    assert first.runtime == second.runtime and first.runtime is not second.runtime
    assert first.measurements == second.measurements == ()
    assert first.compatibility is not second.compatibility
    assert (
        first.compatibility
        == second.compatibility
        == {
            "native_output_adapted": True,
            "source_type": "Tensor",
            "full_state_materialized_by_adapter": False,
        }
    )
    assert prepared.binding.graph_structure is wiring
    assert angles == [0.25, 0.75, 0.125]


@torch.no_grad()
def test_forward_scalar_rounding_and_overflow(named):
    create, angles = named
    plan = create(fq.Parameter("x"))
    for angle in (0.1, -1.0e-40, 1.0000000596046448, 3.4e38):
        fq.run(plan, inputs={"x": angle})
        reference = torch.tensor(angle, dtype=torch.float32)
        fq.run(plan, inputs={"x": reference})
        assert angles[-2:] == [reference.item(), reference.item()]
    for invalid in (1e100, -1e100, float("nan"), float("inf")):
        with pytest.raises(ValidationError, match="finite"):
            fq.run(plan, inputs={"x": invalid})
    with pytest.raises(CapabilityError):
        fq.run(plan, inputs={"x": torch.tensor(0.1, requires_grad=True)})
