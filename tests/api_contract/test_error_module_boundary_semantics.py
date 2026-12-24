from __future__ import annotations

import copy
import io
from collections.abc import Mapping

import pytest
import torch

import flagquantum as fq
import flagquantum.errors as fqe
import flagquantum.training as fqt
from flagquantum.algorithms.quantum_ml.models import HybridQuantumClassifier
from flagquantum.runtime.execution_plan_contract import (
    ExecutionPlanContractError,
)
from flagquantum.runtime.results import normalize_execution_result

pytestmark = pytest.mark.unit


def _build(parameters: torch.Tensor) -> fq.Circuit:
    return fq.Circuit(1).ry(0, parameters[0])


@pytest.mark.parametrize(
    ("error_type", "builtin_type", "category"),
    (
        (fqe.ValidationError, ValueError, "validation"),
        (fqe.PlanningError, ValueError, "planning"),
        (fqe.SerializationError, ValueError, "serialization"),
        (fqe.CompilationError, RuntimeError, "compilation"),
        (fqe.ExecutionError, RuntimeError, "execution"),
        (fqe.CapabilityError, NotImplementedError, "capability"),
    ),
)
def test_error_categories_preserve_builtin_compatibility(
    error_type: type[Exception], builtin_type: type[Exception], category: str
) -> None:
    error = error_type("failure")

    assert isinstance(error, fqe.FlagQuantumError)
    assert isinstance(error, builtin_type)
    assert error.category == category


def test_existing_domain_errors_map_to_stable_categories() -> None:
    with pytest.raises(fqe.ValidationError):
        fq.CircuitIR(n_wires=0, instructions=())
    with pytest.raises(fqe.SerializationError):
        fq.CircuitIR.from_json("not-json")

    plan = fq.plan(fq.Circuit(1))
    payload = copy.deepcopy(plan.to_dict())
    payload["version"] = "0.0"
    with pytest.raises(fqe.PlanningError) as captured:
        fq.ExecutionPlan.from_dict(payload)
    assert isinstance(captured.value, ExecutionPlanContractError)

    with pytest.raises(fqe.ExecutionError):
        fq.ExecutionResult().require_value()
    assert issubclass(fqt.TrainingStateError, fqe.ExecutionError)


def test_validation_and_capability_failures_are_stage_specific() -> None:
    with pytest.raises(fqe.ValidationError):
        fq.ExecutionOptions(batch_size=0)
    with pytest.raises(fqe.ValidationError):
        fq.RuntimePolicy(observable="unknown")  # type: ignore[arg-type]
    with pytest.raises(fqe.CapabilityError):
        fq.plan(
            fq.Circuit(1),
            options=fq.ExecutionOptions(backend="jax", device="cpu", method="mps"),
        )
    with pytest.raises(TypeError):
        fq.plan(object())  # type: ignore[arg-type]


def test_backend_native_failure_is_preserved_as_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = fq.plan(fq.Circuit(1))

    def fail(*args, **kwargs):
        raise OSError("backend-private failure")

    monkeypatch.setattr("flagquantum.runtime.execution.run_native", fail)
    with pytest.raises(fqe.ExecutionError) as captured:
        fq.run(plan)

    assert isinstance(captured.value.__cause__, OSError)
    assert "backend-private failure" not in str(captured.value)

    def broken_builder(parameters: torch.Tensor) -> fq.Circuit:
        raise OSError("builder-private failure")

    module = fq.Module(broken_builder, 1)
    with pytest.raises(fqe.ExecutionError) as module_error:
        module.execute()
    assert isinstance(module_error.value.__cause__, OSError)


def test_module_wrong_python_types_raise_type_error_before_execution() -> None:
    module = fq.Module(_build, 1, init=torch.tensor([0.25]))

    with pytest.raises(TypeError, match="inputs"):
        module.execute(inputs=1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="parameters"):
        module.forward(parameters=[0.25])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="values"):
        module.execute(parameters={"theta": 0.25})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="keys"):
        module.execute(parameters={0: torch.tensor(0.25)})  # type: ignore[dict-item]


def test_module_builder_failures_use_stable_categories() -> None:
    def internal_type_error(parameters: torch.Tensor) -> fq.Circuit:
        raise TypeError("builder-internal type failure")

    with pytest.raises(fqe.ExecutionError) as captured:
        fq.Module(internal_type_error, 1).execute()
    assert isinstance(captured.value.__cause__, TypeError)
    assert "builder-internal type failure" in str(captured.value.__cause__)

    def not_a_circuit(parameters: torch.Tensor) -> object:
        return object()

    with pytest.raises(fqe.ValidationError, match="return a Circuit"):
        fq.Module(not_a_circuit, 1).execute()  # type: ignore[arg-type]

    template = fq.Circuit(1, dtype=torch.complex128).ry(0, fq.Parameter("theta"))
    template_module = fq.Module(template, dtype=torch.float64)
    with pytest.raises(fqe.ValidationError, match="does not accept inputs"):
        template_module.execute(inputs=torch.zeros(1, dtype=torch.float64))

    def dynamic_matrix(parameters: torch.Tensor) -> fq.Circuit:
        value = parameters[0]
        matrix = torch.stack(
            (torch.stack((value, -value)), torch.stack((value, value)))
        )
        return fq.Circuit(1, dtype=torch.complex64).any(0, matrix=matrix)

    with pytest.raises(fqe.CapabilityError, match="dynamic matrices"):
        fq.Module(dynamic_matrix, 1).execute()


def test_module_initializer_and_seed_validate_values() -> None:
    def named(groups: Mapping[str, torch.Tensor]) -> fq.Circuit:
        return fq.Circuit(1).ry(0, groups["theta"])

    with pytest.raises(fqe.ValidationError, match="unknown named parameter"):
        fq.Module(named, parameters={"theta": ()}, init={"bogus": 0.1})
    with pytest.raises(TypeError, match="seed"):
        fq.Module(_build, 1, seed="1")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seed"):
        fq.Module(_build, 1, seed=True)
    with pytest.raises(fqe.ValidationError, match="non-negative"):
        fq.Module(_build, 1, seed=-1)


def test_execution_result_native_conversion_failure_is_wrapped() -> None:
    class NativeOutput:
        state = None

        def to_statevector(self) -> torch.Tensor:
            raise OSError("native conversion failure")

    result = normalize_execution_result(NativeOutput(), mode="statevector")

    with pytest.raises(fqe.ExecutionError) as captured:
        result.to_statevector()
    assert isinstance(captured.value.__cause__, OSError)
    assert "native conversion failure" in str(captured.value.__cause__)

    with pytest.raises(fqe.ExecutionError) as missing:
        fq.ExecutionResult().to_statevector()
    assert missing.value.__cause__ is None

    class NativeValidation:
        state = None

        def to_statevector(self) -> torch.Tensor:
            raise fqe.ValidationError("already stable")

    stable = normalize_execution_result(NativeValidation(), mode="statevector")
    with pytest.raises(fqe.ValidationError, match="already stable"):
        stable.to_statevector()


def test_seed_everything_uses_type_and_validation_categories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for invalid in ("7", True, 1.5):
        with pytest.raises(TypeError, match="seed"):
            fqt.seed_everything(invalid)  # type: ignore[arg-type]
    with pytest.raises(fqe.ValidationError, match="non-negative"):
        fqt.seed_everything(-1)
    with pytest.raises(TypeError, match="boolean"):
        fqt.seed_everything(1, deterministic_algorithms="yes")  # type: ignore[arg-type]

    def fail_seed(seed: int) -> None:
        raise OSError("seed provider failure")

    monkeypatch.setattr(torch, "manual_seed", fail_seed)
    with pytest.raises(fqt.TrainingStateError) as captured:
        fqt.seed_everything(1)
    assert isinstance(captured.value.__cause__, OSError)


def test_training_user_callable_exceptions_propagate_unchanged() -> None:
    class UserError(Exception):
        pass

    module = fq.Module(_build, 1, init=torch.tensor([0.25]))
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    failure = UserError("user callable failure")

    def objective(value: torch.Tensor) -> torch.Tensor:
        raise failure

    with pytest.raises(UserError) as captured:
        fq.train(module, optimizer=optimizer, objective=objective, steps=1)
    assert captured.value is failure

    def inputs(step: int) -> torch.Tensor:
        raise failure

    with pytest.raises(UserError) as captured:
        fq.train(
            module,
            optimizer=optimizer,
            objective=lambda value: value.sum(),
            steps=1,
            inputs=inputs,
        )
    assert captured.value is failure

    def callback(step: int, loss: float, execution: fq.ExecutionResult) -> None:
        raise failure

    with pytest.raises(UserError) as captured:
        fq.train(
            module,
            optimizer=optimizer,
            objective=lambda value: value.sum(),
            steps=1,
            callback=callback,
        )
    assert captured.value is failure

    with pytest.raises(TypeError, match="inputs"):
        fq.train(
            module,
            optimizer=optimizer,
            objective=lambda value: value.sum(),
            steps=1,
            inputs=1.0,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="inputs"):
        fq.train(
            module,
            optimizer=optimizer,
            objective=lambda value: value.sum(),
            steps=1,
            inputs=lambda step: 1.0,  # type: ignore[arg-type,return-value]
        )


def test_native_training_step_failures_are_unified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = fq.Module(_build, 1, init=torch.tensor([0.25]))
    optimizer = torch.optim.SGD(module.parameters(), lr=0.1)

    with pytest.raises(fqe.ExecutionError) as backward_error:
        fq.train(
            module,
            optimizer=optimizer,
            objective=lambda value: value.detach().sum(),
            steps=1,
        )
    assert isinstance(backward_error.value.__cause__, RuntimeError)

    def fail_step(*args: object, **kwargs: object) -> None:
        raise RuntimeError("optimizer adapter failure")

    monkeypatch.setattr(optimizer, "step", fail_step)
    with pytest.raises(fqe.ExecutionError) as step_error:
        fq.train(
            module,
            optimizer=optimizer,
            objective=lambda value: value.sum(),
            steps=1,
        )
    assert isinstance(step_error.value.__cause__, RuntimeError)
    assert "optimizer adapter failure" in str(step_error.value.__cause__)


def test_module_does_not_own_deployment_binding() -> None:
    with pytest.raises(TypeError, match="unexpected keyword"):
        fq.Module(_build, 1, deployment_binding={})  # type: ignore[call-arg]

    module = fq.Module(_build, 1)
    module.set_extra_state(
        {
            "policy": module.policy.to_dict(),
            "deployment_binding": {"provider": "legacy"},
        }
    )
    assert not hasattr(module, "deployment_binding")
    assert set(module.get_extra_state()) == {"policy"}


def test_application_model_owns_and_checkpoints_deployment_binding() -> None:
    source = HybridQuantumClassifier(
        deployment_binding={"provider": "local", "target": "simulator"}
    )
    buffer = io.BytesIO()
    torch.save(source.state_dict(), buffer)
    buffer.seek(0)
    restored = HybridQuantumClassifier(deployment_binding={"provider": "different"})

    restored.load_state_dict(torch.load(buffer, weights_only=True))

    assert restored.deployment_parameters()["binding"] == {
        "provider": "local",
        "target": "simulator",
    }
    assert not hasattr(restored.quantum, "deployment_binding")
