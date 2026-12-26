"""Opt-in Module auto-backend selection: decision, reuse and diagnostics."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.training import selection as selection_module
from flagquantum.runtime.training.selection import (
    ModuleAutoBackendRequest,
    select_auto_backend,
)
from flagquantum.runtime.training.selection_evidence import (
    ModuleRouteEvidence,
    RouteCosts,
)

pytestmark = pytest.mark.unit

training_module = importlib.import_module("flagquantum.runtime.training.module_support")


def _request(**overrides: Any) -> ModuleAutoBackendRequest:
    values: dict[str, Any] = {
        "demand": "inputs",
        "expected_calls": 1,
        "method": "statevector",
        "observable": "z_sum",
        "observable_qubits": (0, 1),
        "n_qubits": 2,
        "n_instructions": 5,
        "depth": 3,
        "two_qubit_gates": 1,
        "precision": "complex128",
        "batch_size": 1,
        "jax_available": True,
        "cpu_only": True,
        "named_parameters": False,
        "trainable_constants": False,
        "correctness_debug": False,
        "distributed": False,
        "callable_builder": True,
        "has_captured_builder": True,
    }
    values.update(overrides)
    return ModuleAutoBackendRequest(**values)


def test_auto_selection_waits_for_evidenced_break_even() -> None:
    early = select_auto_backend(_request(expected_calls=1))
    assert early.selected_backend == "pytorch"
    assert early.reason == "expected_calls_below_break_even"
    assert early.recheck_at is not None and early.recheck_at > 1
    assert early.evidence_id is not None
    assert early.summary()["evidence_id"] == early.evidence_id

    at_break_even = select_auto_backend(_request(expected_calls=early.recheck_at))
    assert at_break_even.selected_backend == "jax"
    assert at_break_even.reason == "evidence_break_even_reached"


def test_auto_selection_keeps_pytorch_without_matching_evidence_or_jax() -> None:
    no_evidence = select_auto_backend(
        _request(
            n_qubits=3,
            observable_qubits=(0, 1, 2),
        )
    )
    assert no_evidence.selected_backend == "pytorch"
    assert no_evidence.reason == "no_matching_evidence"
    assert no_evidence.evidence_id is None

    no_jax = select_auto_backend(_request(jax_available=False))
    assert no_jax.selected_backend == "pytorch"
    assert no_jax.reason == "only_pytorch_eligible"
    assert no_jax.excluded["jax"] == "jax_not_installed"


def _build(width: int = 2, depth: int = 1):
    def build(parameters: torch.Tensor, inputs: torch.Tensor) -> fq.Circuit:
        circuit = fq.Circuit(width, dtype=torch.complex128)
        for layer in range(depth):
            for wire in range(width):
                index = 2 * (layer * width + wire)
                circuit.ry(wire, parameters[index] + inputs[wire] * (layer + 1))
                circuit.rz(wire, parameters[index + 1])
            for wire in range(width - 1):
                circuit.cx(wire, wire + 1)
        return circuit

    return build


def _module(backend: str, width: int = 2, depth: int = 1):
    parameters = torch.linspace(-0.3, 0.4, 2 * width * depth, dtype=torch.float64)
    return fq.Module(
        _build(width, depth),
        2 * width * depth,
        dtype=torch.float64,
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(backend=backend),
            observable="z_sum",
            observable_qubits=tuple(range(width)),
        ),
        init=parameters,
    )


def test_auto_module_matches_fixed_routes_and_reports_selection() -> None:
    pytest.importorskip("jax")
    features = torch.linspace(-0.2, 0.5, 2, dtype=torch.float64)

    auto = _module("auto")
    torch_route = _module("pytorch")
    expected = torch_route(features)
    actual = auto(features)

    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    actual.square().mean().backward()
    assert auto.parameters_tensor.grad is not None

    details = auto.execute(features)
    selection = details.runtime["execution_selection"]
    assert selection["expected_calls"] == 1
    assert selection["evidence_id"] is not None
    assert details.compatibility["requested_backend"] == "auto"
    assert details.compatibility["selected_backend"] == "jax"
    assert details.compatibility["fallback_used"] is False


def test_auto_selection_decision_reuses_across_values(monkeypatch) -> None:
    pytest.importorskip("jax")
    original = training_module.select_auto_backend
    calls: list[int] = []

    def counted(request):
        calls.append(request.expected_calls)
        return original(request)

    monkeypatch.setattr(training_module, "select_auto_backend", counted)
    module = _module("auto")
    original_request = type(module)._auto_backend_request
    requests: list[int] = []

    def counted_request(self, *args, **kwargs):
        requests.append(1)
        return original_request(self, *args, **kwargs)

    monkeypatch.setattr(type(module), "_auto_backend_request", counted_request)
    features = torch.linspace(-0.2, 0.5, 2, dtype=torch.float64)
    module(features)
    module(features * 0.5)
    assert calls == [1]
    assert requests == [1]


def test_train_supplies_one_stable_horizon_and_selection_diagnostics() -> None:
    pytest.importorskip("jax")
    module = _module("auto")
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    result = fq.train(
        module,
        optimizer=optimizer,
        objective=lambda value: value.mean(),
        steps=2,
        inputs=torch.linspace(-0.2, 0.5, 2, dtype=torch.float64),
    )
    selection = result.last_execution.runtime["execution_selection"]
    assert selection["expected_calls"] == 2
    assert module._auto_expected_calls is None
    assert module._auto_route_signature is None


def _method_module(method: str, *, width: int = 2):
    def build(parameters: torch.Tensor) -> fq.Circuit:
        circuit = fq.Circuit(width, dtype=torch.complex128)
        for wire in range(width):
            circuit.ry(wire, parameters[0] * (wire + 1) * 0.13)
        for wire in range(width - 1):
            circuit.cx(wire, wire + 1)
        return circuit

    return fq.Module(
        build,
        1,
        dtype=torch.float64,
        policy=fq.RuntimePolicy(
            options=fq.ExecutionOptions(
                method=method,
                memory_limit_bytes=8192 if method == "auto" else None,
            ),
            observable="z_sum",
            observable_qubits=tuple(range(min(width, 3))),
        ),
        init=torch.tensor([0.2]),
    )


def test_method_auto_selects_statevector_or_mps_through_the_shared_planner() -> None:
    auto = _method_module("auto")
    explicit_statevector = _method_module("statevector")
    original_policy = auto.policy
    actual = auto()
    expected = explicit_statevector()
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    assert auto.policy is original_policy
    assert auto.policy.method == "auto"

    result = auto.execute()
    assert result.runtime["mode"] == "statevector"
    assert result.runtime["method_selection"]["selected_backend"] == "statevector"
    assert result.compatibility["requested_method"] == "auto"
    assert result.compatibility["selected_method"] == "statevector"

    auto_mps = _method_module("auto", width=8)
    explicit_mps = _method_module("mps", width=8)
    actual_mps = auto_mps()
    expected_mps = explicit_mps()
    torch.testing.assert_close(actual_mps, expected_mps, atol=1e-10, rtol=1e-10)
    details = auto_mps.execute()
    assert details.runtime["mode"] == "mps"
    assert details.runtime["method_selection"]["selected_backend"] == "mps"


def test_method_auto_train_uses_the_same_resolved_representation() -> None:
    module = _method_module("auto")
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    result = fq.train(
        module,
        optimizer=optimizer,
        objective=lambda value: value.mean(),
        steps=1,
    )
    assert result.last_execution.runtime["mode"] == "statevector"
    assert module.policy.method == "auto"


def _gpu_row(**overrides: Any) -> ModuleRouteEvidence:
    values: dict[str, Any] = {
        "n_qubits": 2,
        "n_instructions": 5,
        "depth": 3,
        "two_qubit_gates": 1,
        "demand": "inputs",
        "evidence_id": "cuda-test/case-00/inputs",
        "pytorch": RouteCosts(1.0, 1.0),
        "jax": RouteCosts(0.4, 0.2),
        "triton": RouteCosts(0.1, 0.05),
        "device_type": "cuda",
        "precision": "complex64",
        "method": "statevector",
    }
    values.update(overrides)
    return ModuleRouteEvidence(**values)


def _gpu_request(**overrides: Any) -> ModuleAutoBackendRequest:
    values: dict[str, Any] = {
        "device_type": "cuda",
        "precision": "complex64",
        "triton_available": True,
    }
    values.update(overrides)
    return _request(**values)


def _install_gpu_row(monkeypatch, row: ModuleRouteEvidence) -> None:
    key = (
        row.device_type,
        row.method,
        row.precision,
        row.n_qubits,
        row.n_instructions,
        row.depth,
        row.two_qubit_gates,
        row.demand,
    )
    monkeypatch.setitem(selection_module.EVIDENCE_BY_KEY, key, row)


def test_cuda_auto_selection_can_choose_triton_from_evidence(monkeypatch) -> None:
    _install_gpu_row(monkeypatch, _gpu_row())
    selection = select_auto_backend(_gpu_request(expected_calls=1))
    assert selection.selected_backend == "triton"
    assert selection.reason == "evidence_break_even_reached"
    assert selection.evidence_id == "cuda-test/case-00/inputs"
    assert selection.excluded == {}


def test_cuda_auto_selection_waits_for_break_even_then_picks_triton(
    monkeypatch,
) -> None:
    _install_gpu_row(
        monkeypatch,
        _gpu_row(triton=RouteCosts(1.1, 0.1), jax=RouteCosts(2.0, 2.0)),
    )
    early = select_auto_backend(_gpu_request(expected_calls=1))
    assert early.selected_backend == "pytorch"
    assert early.reason == "expected_calls_below_break_even"
    assert early.recheck_at == 2

    at_break_even = select_auto_backend(_gpu_request(expected_calls=2))
    assert at_break_even.selected_backend == "triton"
    assert at_break_even.reason == "evidence_break_even_reached"


def test_cuda_auto_selection_reports_missing_evidence_for_eligible_backends(
    monkeypatch,
) -> None:
    _install_gpu_row(monkeypatch, _gpu_row())
    selection = select_auto_backend(
        _gpu_request(precision="complex128", n_instructions=9999)
    )
    assert selection.selected_backend == "pytorch"
    assert selection.reason == "no_matching_evidence"
    assert selection.excluded["triton"] == "no_matching_evidence"
    assert selection.excluded["jax"] == "no_matching_evidence"


def test_cuda_auto_selection_keeps_pytorch_when_triton_is_unavailable(
    monkeypatch,
) -> None:
    _install_gpu_row(monkeypatch, _gpu_row(jax=RouteCosts(2.0, 2.0)))
    selection = select_auto_backend(_gpu_request(triton_available=False))
    assert selection.selected_backend == "pytorch"
    assert selection.reason == "candidate_steady_state_not_faster"
    assert selection.excluded["triton"] == "triton_not_available"


def test_cuda_selection_evidence_is_complete_and_keys_are_unique() -> None:
    from flagquantum.runtime.training.selection_evidence_cuda import (
        CUDA_EVIDENCE,
        CUDA_EVIDENCE_BY_KEY,
    )

    assert len(CUDA_EVIDENCE) == len(CUDA_EVIDENCE_BY_KEY) == 400
    assert {row.precision for row in CUDA_EVIDENCE} == {
        "complex64",
        "complex128",
    }
    assert {row.method for row in CUDA_EVIDENCE} == {
        "statevector",
        "mps",
        "tensor_network",
        "density_matrix",
    }
    assert all(row.device_type == "cuda" for row in CUDA_EVIDENCE)
    assert sum(row.triton is not None for row in CUDA_EVIDENCE) == 350


def test_every_execution_method_has_cuda_auto_evidence_for_both_precisions() -> None:
    """New methods must not silently inherit the conservative PyTorch fallback."""

    from flagquantum.runtime.options import _METHODS
    from flagquantum.runtime.training.selection_evidence_cuda import CUDA_EVIDENCE

    required = set(_METHODS) - {"auto", "stabilizer"}
    observed = {(row.method, row.precision) for row in CUDA_EVIDENCE}
    missing = {
        (method, precision)
        for method in required
        for precision in ("complex64", "complex128")
        if (method, precision) not in observed
    }
    assert not missing, (
        "new ExecutionOptions method(s) need matching CUDA auto evidence: "
        f"{sorted(missing)}. Re-run benchmarks.module_execution_matrix for the "
        "method and append rows to selection_evidence_cuda.py."
    )

    for method in required:
        for precision in ("complex64", "complex128"):
            rows = [
                row
                for row in CUDA_EVIDENCE
                if row.method == method and row.precision == precision
            ]
            assert len(rows) == 50, (method, precision, len(rows))
            assert {row.demand for row in rows} == {
                "parameters",
                "inputs",
                "both",
                "no_grad",
                "inference",
            }

            request = ModuleAutoBackendRequest(
                device_type="cuda",
                precision=precision,
                method=method,
                n_qubits=2,
                n_instructions=5,
                depth=3,
                two_qubit_gates=1,
                demand="inputs",
                expected_calls=1,
                observable="z_sum",
                observable_qubits=(0, 1),
                batch_size=1,
                jax_available=True,
                triton_available=True,
                cpu_only=False,
                named_parameters=False,
                trainable_constants=False,
                correctness_debug=False,
                distributed=False,
                callable_builder=True,
                has_captured_builder=True,
            )
            first = select_auto_backend(request)
            calls = first.recheck_at or 1
            from dataclasses import replace

            chosen = select_auto_backend(replace(request, expected_calls=calls))
            assert chosen.selected_backend != "pytorch", (
                method,
                precision,
                chosen,
            )
            assert (chosen.evidence_id or "").endswith("/case-00/inputs")
