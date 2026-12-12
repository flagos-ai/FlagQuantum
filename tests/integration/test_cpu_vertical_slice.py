from __future__ import annotations

import copy
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.runtime.execution_plan_contract import (
    ExecutionPlanContractError,
)
from flagquantum.simulation.statevector import local, operations

pytestmark = pytest.mark.integration


def test_cpu_statevector_user_example_runs_end_to_end() -> None:
    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [sys.executable, "-m", "examples.simulation.cpu_statevector"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )

    output = completed.stdout
    assert "FlagQuantum CPU statevector check passed" in output
    assert "path: local_statevector" in output
    assert "device: cpu" in output


def test_cpu_statevector_golden_path_is_compiled_executed_and_observable() -> None:
    circuit = fq.Circuit(2).h(0).h(0).h(0).cx(0, 1)
    options = fq.ExecutionOptions(
        method="statevector",
        backend="pytorch",
        device="cpu",
        precision="complex128",
        allow_backend_fallback=False,
    )

    plan = fq.plan(circuit, options=options)
    result = fq.run(plan)

    assert plan.analysis.n_instructions == 2
    assert result.plan is plan
    assert result.state is not None
    assert result.state.device.type == "cpu"
    assert result.state.dtype is torch.complex128
    assert result.native() is result.state
    torch.testing.assert_close(
        result.state,
        torch.tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]], dtype=torch.complex128),
        atol=1e-12,
        rtol=0,
    )

    assert result.runtime["mode"] == "statevector"
    assert result.runtime["execution_path"] == "local_statevector"
    assert result.runtime["simulation_engine"] == "pytorch_statevector"
    assert result.runtime["platform_provider"] == "pytorch_cpu"
    assert result.runtime["device"] == "cpu"
    assert result.runtime["distribution_semantics"] == "single_device_fast_path"
    assert result.provenance["requested_device"] == "cpu"
    assert result.provenance["selected_device"] == "cpu"
    assert result.provenance["cpu_fallback_used"] is False


def test_local_static_entries_execute_ir_without_a_transport_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = fq.Circuit(2).x(0).cx(0, 1)
    options = fq.ExecutionOptions(device="cpu", shots=8, seed=7)
    plan = fq.plan(circuit, options=options, outputs=fq.counts())
    restored = fq.ExecutionPlan.from_json(plan.to_json())

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("local statevector execution rebuilt its program or builder")

    monkeypatch.setattr(fq.ExecutionPlan, "to_dict", forbidden)
    monkeypatch.setattr(CircuitIR, "from_dict", forbidden)
    monkeypatch.setattr(fq.Circuit, "from_ir", forbidden)

    results = (
        fq.run(circuit, options=options, outputs=fq.counts()),
        fq.run(plan),
        fq.run(restored),
        fq.run(restored),
    )
    assert results[1].plan is plan
    assert results[2].plan is results[3].plan is restored
    for result in results:
        assert result.counts == [{"11": 8}]
        assert result.runtime["execution_path"] == "local_statevector"


@pytest.mark.parametrize("input_kind", ["initial_state", "named_angles"])
def test_local_static_replay_binds_fresh_inputs_without_rebuilding_ir(
    monkeypatch: pytest.MonkeyPatch, input_kind: str
) -> None:
    if input_kind == "initial_state":
        circuit = fq.Circuit(1).x(0)
        first_input = {"initial_state": torch.tensor([1, 0], dtype=torch.complex64)}
        next_input = {"initial_state": torch.tensor([0, 1], dtype=torch.complex64)}
    else:
        circuit = fq.Circuit(1).ry(0, fq.Parameter("theta"))
        first_input = {"inputs": {"theta": torch.pi}}
        next_input = {"inputs": {"theta": 0.0}}
    first = fq.run(circuit, **first_input)
    assert first.plan is not None
    restored = fq.ExecutionPlan.from_json(first.plan.to_json())

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("input binding reopened the serialized program")

    monkeypatch.setattr(fq.ExecutionPlan, "to_dict", forbidden)
    monkeypatch.setattr(CircuitIR, "from_dict", forbidden)
    monkeypatch.setattr(fq.Circuit, "from_ir", forbidden)
    expected = torch.tensor([[1, 0]], dtype=torch.complex64)
    for plan in (first.plan, restored):
        torch.testing.assert_close(fq.run(plan, **next_input).statevector(), expected)


def test_static_plan_reuses_preparation_and_keeps_gradients_live() -> None:
    theta = torch.tensor(0.23, dtype=torch.float64, requires_grad=True)
    circuit = (
        fq.Circuit(2, dtype=torch.complex128)
        .ry(0, 0.31)
        .rz(0, 0.42)
        .cx(0, 1)
        .ry(1, theta)
        .rz(1, 0.18)
    )
    plan = fq.plan(circuit)

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        state = fq.run(plan).statevector()
        (gradient,) = torch.autograd.grad(state[0, 0].abs().square(), theta)
        return state, gradient

    with (
        patch.object(
            local,
            "_compile_statevector_program",
            wraps=local._compile_statevector_program,
        ) as compile_program,
        patch.object(
            operations, "_fused_gate_matrix", wraps=operations._fused_gate_matrix
        ) as build_constant,
    ):
        first, first_grad = run()
        builds = compile_program.call_count, build_constant.call_count
        assert min(builds) > 0
        second, second_grad = run()
        assert (compile_program.call_count, build_constant.call_count) == builds

        with torch.no_grad():
            theta.fill_(0.47)
        updated, updated_grad = run()
        assert (compile_program.call_count, build_constant.call_count) == builds

    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    torch.testing.assert_close(first_grad, second_grad, atol=0, rtol=0)
    reference = circuit.state(refresh=True)
    (reference_grad,) = torch.autograd.grad(reference[0, 0].abs().square(), theta)
    torch.testing.assert_close(updated, reference)
    torch.testing.assert_close(updated_grad, reference_grad)


def test_static_plan_separates_inference_and_autograd_preparation() -> None:
    state = torch.tensor([1, 0], dtype=torch.complex128, requires_grad=True)
    circuit = fq.Circuit(1, dtype=torch.complex128).ry(0, 0.31).rz(0, 0.42)
    plan = fq.run(circuit, initial_state=state).plan
    assert plan is not None
    restored = fq.ExecutionPlan.from_json(plan.to_json())

    with (
        torch.inference_mode(),
        patch.object(
            operations, "_fused_gate_matrix", wraps=operations._fused_gate_matrix
        ) as build_constant,
    ):
        inference = fq.run(restored, initial_state=state).statevector()
        assert build_constant.call_count > 0

    result = fq.run(restored, initial_state=state).statevector()
    (gradient,) = torch.autograd.grad(result[0, 0].abs().square(), state)
    torch.testing.assert_close(result, inference)
    expected = torch.autograd.grad(
        fq.run(plan, initial_state=state).statevector()[0, 0].abs().square(), state
    )[0]
    torch.testing.assert_close(gradient, expected)


def test_static_plan_reuses_product_state_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_CPU_PRODUCT_STATE_EXECUTION", "1")
    circuit = fq.Circuit(16)
    for qubit in range(6):
        circuit.ry(qubit, 0.31).rz(qubit, 0.42)
    plan = fq.plan(circuit)
    with (
        patch.object(
            local,
            "execute_product_state_program",
            wraps=local.execute_product_state_program,
        ) as run_product,
        patch.object(
            local,
            "_compile_statevector_program",
            wraps=local._compile_statevector_program,
        ) as compile_program,
        patch.object(
            operations, "_fused_gate_matrix", wraps=operations._fused_gate_matrix
        ) as build_constant,
    ):
        first = fq.run(plan).statevector()
        builds = compile_program.call_count, build_constant.call_count
        assert min(builds) > 0
        second = fq.run(plan).statevector()
        assert run_product.call_count == 2
        assert (compile_program.call_count, build_constant.call_count) == builds
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_cpu_statevector_rejects_a_tampered_plan_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = fq.plan(
        fq.Circuit(1).h(0),
        options=fq.ExecutionOptions(
            method="statevector",
            backend="pytorch",
            device="cpu",
            allow_backend_fallback=False,
        ),
    )
    payload = copy.deepcopy(plan.to_dict())
    payload["decision"]["precision"] = "complex128"
    tampered = replace(plan, _contract_payload_json=json.dumps(payload))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("invalid plan reached numerical execution")

    monkeypatch.setattr("flagquantum.runtime.execution.run_native", forbidden)

    with pytest.raises(ExecutionPlanContractError) as captured:
        fq.run(tampered)

    assert captured.value.reason_code in {
        "environment_incompatible",
        "identity_mismatch",
    }
