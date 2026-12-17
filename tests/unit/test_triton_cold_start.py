"""Cold-start boundaries for the public Triton CUDA execution path."""

from __future__ import annotations

import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch

from flagquantum.compute.local import pytorch
from flagquantum.runtime import _run, plan_execution, planner
from flagquantum.runtime.options import ExecutionOptions

pytestmark = pytest.mark.unit


def test_options_do_not_load_training_or_torch() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import flagquantum as fq
assert fq.ExecutionOptions(backend='triton').backend == 'triton'
assert 'flagquantum.runtime.training' not in sys.modules
assert 'torch' not in sys.modules
from flagquantum.runtime import contracts
assert set(contracts.__all__) <= set(dir(contracts))
assert contracts.Module is fq.Module
assert contracts.ExecutionResult is fq.ExecutionResult
""",
        ],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "device,initialized,reserved,capturing",
    [
        ("cuda", False, 0, False),
        ("cuda:1", True, 0, False),
        ("cuda:0", True, 1024, False),
        ("cuda:0", True, 0, True),
        ("cuda:bad", True, 0, False),
    ],
)
def test_no_worker_outside_cold_current_device(
    monkeypatch, device, initialized, reserved, capturing
) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: reserved)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    worker = Mock()
    monkeypatch.setattr(pytorch, "Thread", worker)
    assert pytorch.start_cuda_context(device) is None
    worker.assert_not_called()


def test_context_worker_is_best_effort(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    allocate = Mock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr(torch, "empty", allocate)
    worker = pytorch.start_cuda_context("cuda")
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    allocate.assert_called_once_with(
        1, dtype=torch.uint8, device=torch.device("cuda:1")
    )
    monkeypatch.setattr(
        pytorch.Thread, "start", Mock(side_effect=RuntimeError("no thread"))
    )
    assert pytorch.start_cuda_context("cuda:1") is None


@pytest.mark.parametrize("fail", [False, True])
def test_worker_joins_before_execution_or_planning_failure(monkeypatch, fail) -> None:
    events = []
    worker = Mock()
    worker.join.side_effect = lambda: events.append("join")

    def start(device):
        events.append(device)
        return worker

    def plan(*args, **kwargs):
        events.append("plan")
        if fail:
            raise ValueError("invalid circuit")
        return object()

    monkeypatch.setattr(pytorch, "start_cuda_context", start)
    monkeypatch.setattr(planner, "plan", plan)
    monkeypatch.setattr(
        plan_execution, "execute_plan", lambda *a, **kw: events.append("execute")
    )
    opts = ExecutionOptions(backend="triton", device="cuda:0")
    if fail:
        with pytest.raises(ValueError, match="invalid circuit"):
            _run.run(object(), options=opts)
        assert events == ["cuda:0", "plan", "join"]
    else:
        _run.run(object(), options=opts)
        assert events == ["cuda:0", "plan", "join", "execute"]


@pytest.mark.parametrize(
    "backend,device",
    [("triton", "flagos:0"), ("pytorch", "cuda:0"), ("pytorch", "cpu")],
)
def test_other_routes_skip_context_worker(monkeypatch, backend, device) -> None:
    start = Mock()
    monkeypatch.setattr(pytorch, "start_cuda_context", start)
    monkeypatch.setattr(planner, "plan", Mock())
    monkeypatch.setattr(plan_execution, "execute_plan", Mock())
    _run.run(object(), options=ExecutionOptions(backend=backend, device=device))
    start.assert_not_called()


def test_import_does_not_probe_accelerators_and_first_registration_keeps_builtins() -> (
    None
):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from unittest.mock import patch
from dataclasses import replace
with patch("flagquantum.compute.local.discover_platform_devices", return_value=()) as probe:
    from flagquantum.runtime import backend_registry as registry
    from flagquantum.runtime.execution import run
    probe.assert_not_called()
    custom = replace(registry._live_triton_capabilities(), name="custom")
    registry.register_backend(custom, "alias")
    assert registry.get_backend_capabilities("alias") is custom
    assert {"pytorch", "torch", "jax", "triton", "custom"} <= registry.list_backends().keys()
    assert registry.unregister_backend("custom")
    assert "alias" not in registry.list_backends()
    probe.assert_called_once()
""",
        ],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "available,index,reserved,capturing,allocated",
    [
        (True, 0, 0, False, True),
        (False, 0, 0, False, False),
        (True, 1, 0, False, False),
        (True, 0, 1024, False, False),
        (True, 0, 0, True, False),
    ],
)
def test_explicit_cold_cuda_probe_runs_in_worker(
    monkeypatch, available, index, reserved, capturing, allocated
) -> None:
    from threading import current_thread

    calls = []

    def probe():
        calls.append(current_thread())
        return available

    monkeypatch.setattr(torch.version, "cuda", "12.6")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", probe)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: index)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: reserved)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    allocate = Mock()
    monkeypatch.setattr(torch, "empty", allocate)
    worker = pytorch.start_cuda_context("cuda:0")
    assert worker is not None
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert calls == [worker]
    assert allocate.called == allocated


def test_static_execution_imports_only_load_optional_features_on_demand() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import flagquantum as fq
circuit = fq.Circuit(2).h(0).cx(0, 1)
from flagquantum.compiler import compile, estimate_resources, translate
from flagquantum.runtime.plan_execution import execute_plan
from flagquantum.runtime.executors.statevector.triton_auto_graph import run_adaptive
compile(circuit)
estimate_resources(circuit)
deferred = {
    "flagquantum.core.ir.program.model",
    "flagquantum.core.rydberg",
    "flagquantum.compiler.lowering.target_legalization",
    "flagquantum.compiler.lowering.basis_conversion",
    "flagquantum.compiler.formats.openqasm",
    "flagquantum.compiler.formats.qcis",
    "flagquantum.compiler.formats.qir",
    "flagquantum.runtime.target_capability_matching",
    "flagquantum.runtime._plan_targets",
    "flagquantum.compute.local.cpu_target_capabilities",
    "flagquantum.compiler.registers.lookup.unary_iteration",
    "flagquantum.simulation.statevector.triton_bound_layers",
}
assert not deferred.intersection(sys.modules), deferred.intersection(sys.modules)
assert "OPENQASM" in translate(circuit)
assert "flagquantum.compiler.formats.openqasm" in sys.modules
assert "flagquantum.compiler.formats.qcis" not in sys.modules
assert "flagquantum.compiler.formats.qir" not in sys.modules
""",
        ],
        check=True,
        timeout=60,
    )


def test_circuit_construction_defers_compiler_services():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import flagquantum as fq
circuit = fq.Circuit(2).h(0).cx(0, 1)
import flagquantum.compiler as compiler
assert "flagquantum.compiler.pipeline" not in sys.modules
assert "flagquantum.compiler.topology.layout_planning" not in sys.modules
assert "flagquantum.runtime.planner" not in sys.modules
assert set(compiler.__all__) <= set(dir(compiler))
from flagquantum.compiler.pipeline import compile
assert compiler.compile is compile
assert callable(compiler.translate)
assert all(getattr(compiler, name) is not None for name in compiler.__all__)
""",
        ],
        check=True,
        timeout=60,
    )
