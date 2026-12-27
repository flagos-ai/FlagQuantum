from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import flagquantum as fq
import flagquantum.runtime as fqr
import flagquantum.runtime.parity as parity
import flagquantum.simulation.mps as fqmps
from flagquantum.errors import ExecutionError
from flagquantum.runtime.distributed import (
    LocalTensor,
    resolve_distributed_backend_policy,
)
from flagquantum.runtime.execution import run_advanced
from flagquantum.runtime.executors.statevector import (
    simulate_distributed_statevector_local,
)
from flagquantum.runtime.executors.statevector.models import (
    LocalDistributedStatevectorResult,
)
from flagquantum.runtime.parity import (
    local_distributed_development_preflight,
    require_development_production_parity,
    validate_development_production_parity,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.distributed,
    pytest.mark.distributed_cpu,
]


@pytest.mark.parametrize("atol", [float("nan"), float("inf"), float("-inf"), -1.0])
def test_parity_rejects_invalid_tolerance(atol: float) -> None:
    with pytest.raises(ValueError, match="atol must be finite and non-negative"):
        validate_development_production_parity(fq.Circuit(2), atol=atol)


def test_parity_accepts_zero_tolerance() -> None:
    assert validate_development_production_parity(fq.Circuit(2), atol=0.0).passed


@pytest.mark.parametrize(
    "mode", ["distributed_statevector", "distributed_mps", "distributed_tensor_network"]
)
@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf")])
def test_parity_rejects_nonfinite_states(
    monkeypatch: pytest.MonkeyPatch, mode: str, invalid_value: float
) -> None:
    original_run = parity.run_native

    def faulty_backend(*args: Any, **kwargs: Any) -> Any:
        result = original_run(*args, **kwargs)
        if isinstance(result, torch.Tensor):
            return torch.full_like(result, invalid_value)
        state, plan = result
        corrupted = torch.full_like(state.state(), invalid_value)
        return SimpleNamespace(summary=state.summary, state=lambda: corrupted), plan

    monkeypatch.setattr(parity, "run_native", faulty_backend)
    circuit = fq.Circuit(3).gate("h", 0).gate("cx", (0, 1))
    report = validate_development_production_parity(circuit, mode=mode)
    assert not report.passed
    assert any("non-finite" in error for error in report.errors)
    with pytest.raises(RuntimeError, match="non-finite"):
        require_development_production_parity(circuit, mode=mode)


def test_distributed_backend_policy_defaults_to_development_without_torchrun(
    monkeypatch,
):
    monkeypatch.delenv("FQ_DISTRIBUTED_PROFILE", raising=False)
    monkeypatch.delenv("FQ_JAX_DISTRIBUTED_BACKEND", raising=False)
    monkeypatch.delenv("FQ_TORCH_DISTRIBUTED_BACKEND", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    policy = resolve_distributed_backend_policy()

    assert policy.profile == "development"
    assert policy.jax_backend == "pmap_local_cpu"
    assert policy.torch_backend == "local_tensor"
    assert policy.requires_torchrun is False
    assert policy.requires_gpu is False


def test_distributed_backend_policy_uses_env_for_production(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")
    monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", "8")

    policy = resolve_distributed_backend_policy()

    assert policy.profile == "production"
    assert policy.jax_backend == "pmap"
    assert policy.torch_backend == "torch_distributed"
    assert policy.local_world_size == 8
    assert policy.requires_torchrun is True
    assert policy.requires_gpu is True


def test_distributed_backend_policy_allows_explicit_backend_overrides(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    monkeypatch.setenv("FQ_JAX_DISTRIBUTED_BACKEND", "pmap_local_cpu")
    monkeypatch.setenv("FQ_TORCH_DISTRIBUTED_BACKEND", "local_tensor")

    policy = resolve_distributed_backend_policy()

    assert policy.summary()["source"]["FQ_DISTRIBUTED_PROFILE"] == "development"
    assert policy.jax_backend == "pmap_local_cpu"
    assert policy.torch_backend == "local_tensor"


def test_distributed_backend_policy_empty_mapping_is_isolated(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")
    monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("WORLD_SIZE", "8")

    policy = resolve_distributed_backend_policy(env={})

    assert policy.profile == "development"
    assert policy.local_world_size == 1
    assert policy.source["FQ_DISTRIBUTED_PROFILE"] is None
    assert policy.source["FQ_LOCAL_WORLD_SIZE"] is None
    assert policy.source["WORLD_SIZE"] is None


def test_distributed_backend_policy_skips_whitespace_local_world_size():
    policy = resolve_distributed_backend_policy(
        env={
            "FQ_DISTRIBUTED_PROFILE": "auto",
            "FQ_LOCAL_WORLD_SIZE": "   ",
            "WORLD_SIZE": " 4 ",
        }
    )

    assert policy.profile == "production"
    assert policy.local_world_size == 4


def test_distributed_backend_policy_prefers_local_world_size_override():
    policy = resolve_distributed_backend_policy(
        env={
            "FQ_DISTRIBUTED_PROFILE": "production",
            "FQ_LOCAL_WORLD_SIZE": "2",
            "WORLD_SIZE": "8",
        }
    )

    assert policy.local_world_size == 2
    assert policy.effective_world_size == 8


@pytest.mark.parametrize(
    ("environment", "variable"),
    [
        (
            {
                "FQ_DISTRIBUTED_PROFILE": "production",
                "WORLD_SIZE": "not-an-int",
            },
            "WORLD_SIZE",
        ),
        (
            {
                "FQ_DISTRIBUTED_PROFILE": "production",
                "FQ_LOCAL_WORLD_SIZE": "not-an-int",
                "WORLD_SIZE": "4",
            },
            "FQ_LOCAL_WORLD_SIZE",
        ),
    ],
)
def test_distributed_backend_policy_rejects_invalid_integer_environment(
    environment: dict[str, str], variable: str
):
    with pytest.raises(ValueError, match=variable):
        resolve_distributed_backend_policy(env=environment)


def test_local_tensor_simulates_rank_sharded_pytorch_tensor():
    tensor = torch.arange(12, dtype=torch.float32).reshape(6, 2)

    local = LocalTensor.from_tensor(tensor, world_size=3, dim=0)
    doubled = local.map_shards(lambda shard, rank: shard + rank)

    expected = torch.cat(
        [
            tensor[0:2] + 0,
            tensor[2:4] + 1,
            tensor[4:6] + 2,
        ],
        dim=0,
    )
    assert local.world_size == 3
    assert torch.equal(local.full_tensor(), tensor)
    assert torch.equal(doubled.full_tensor(), expected)
    assert local.summary()["backend"] == "local_tensor"


def test_local_distributed_statevector_summary_uses_development_policy(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(3)
    circuit.h(0).x(2)

    result = simulate_distributed_statevector_local(circuit, world_size=2)
    summary = result.summary()

    assert summary["distributed_backend_policy"]["profile"] == "development"
    assert summary["distributed_backend_policy"]["jax_backend"] == "pmap_local_cpu"
    assert summary["distributed_backend_policy"]["torch_backend"] == "local_tensor"


def test_circuit_run_development_distributed_statevector_is_transparent(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(3)
    circuit.h(0).x(2).cx(0, 2)

    result = run_advanced(
        circuit,
        mode="distributed_statevector",
        world_size=2,
        device="cpu",
    )
    plan = result.plan

    assert isinstance(result, fq.ExecutionResult)
    assert result.compatibility["source_type"] == "LocalDistributedStatevectorResult"
    assert result.summary()["distributed_backend_policy"]["profile"] == "development"
    assert result.plan.world_size == 2
    assert plan.recommended_mode == "distributed_statevector"
    assert torch.allclose(result.state, circuit.state(), atol=1e-6)


def test_distributed_statevector_uses_one_explicit_complex128_precision(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(2, dtype=torch.complex64).ry(0, theta=0.371).cx(0, 1)

    result = run_advanced(
        circuit,
        mode="distributed_statevector",
        world_size=2,
        device="cpu",
        dtype=torch.complex128,
    )

    assert result.state is not None
    assert result.state.dtype == torch.complex128
    assert result.plan.runtime_config["complex_dtype"] == "complex128"
    assert result.plan.state_bytes == 4 * torch.complex128.itemsize


def test_distributed_statevector_uses_env_local_world_size_without_code_change(
    monkeypatch,
):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", "3")
    circuit = fq.Circuit(3)
    circuit.h(0).x(2)

    result = run_advanced(
        circuit,
        mode="distributed_statevector",
        device="cpu",
    )
    plan = result.plan

    assert isinstance(result, fq.ExecutionResult)
    assert result.compatibility["source_type"] == "LocalDistributedStatevectorResult"
    assert result.plan.world_size == 3
    assert plan.world_size == 3
    assert result.summary()["world_size"] == 3
    assert torch.allclose(result.state, circuit.state(), atol=1e-6)


def test_circuit_run_development_distributed_statevector_measure(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)

    measured, plan = fqr.run_native(
        circuit,
        mode="distributed_statevector",
        world_size=2,
        device="cpu",
        measure=True,
        return_plan=True,
    )

    assert plan.recommended_mode == "distributed_statevector"
    assert measured.shape == (1, 2)
    assert torch.allclose(measured, circuit.expectation_z(), atol=1e-6)


def test_circuit_run_single_rank_uses_statevector_backend_result(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)

    result = run_advanced(
        circuit,
        mode="distributed_statevector",
        world_size=1,
        device="cpu",
    )
    qdev = result.native()
    plan = result.plan

    assert isinstance(qdev, LocalDistributedStatevectorResult)
    assert qdev.backend_policy.profile == "development"
    assert torch.allclose(qdev.state, circuit.state(), atol=1e-6)
    assert plan.recommended_mode == "local"


def test_distributed_statevector_backend_override_is_consumed_before_device(
    monkeypatch,
):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(2)
    circuit.h(0).cx(0, 1)

    result = run_advanced(
        circuit,
        mode="distributed_statevector",
        world_size=1,
        device="cpu",
        torch_backend="local_tensor",
        jax_backend="pmap_local_cpu",
    )
    qdev = result.native()
    plan = result.plan

    assert qdev.backend_policy.torch_backend == "local_tensor"
    assert qdev.backend_policy.jax_backend == "pmap_local_cpu"
    assert qdev.plan.world_size == 1
    assert plan.world_size == 1


def test_production_statevector_uses_torch_distributed_executor(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")
    circuit = fq.Circuit(1).x(0)
    sentinel = object()
    captured = {}

    def execute(program, **options):
        captured["program"] = program
        captured["options"] = options
        return sentinel

    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.execute_torch_distributed_statevector",
        execute,
    )

    result, plan = fqr.run_native(
        circuit,
        mode="distributed_statevector",
        world_size=1,
        device="cpu",
        return_plan=True,
    )

    assert result is sentinel
    assert captured["program"].n_wires == 1
    assert captured["options"]["device"] == "cpu"
    assert captured["options"]["dtype"] == torch.complex64
    assert plan.world_size == 1


def test_production_statevector_only_builds_requested_report(monkeypatch):
    from flagquantum.runtime import execution

    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")
    circuit = fq.Circuit(3).h(0).cx(0, 2)
    calls = []
    build = execution.build_plan

    def record(program, **options):
        calls.append(options)
        return build(program, **options)

    monkeypatch.setattr(execution, "build_plan", record)
    options = dict(mode="distributed_statevector", world_size=1, device="cpu")
    result = fqr.run_native(circuit, **options)
    assert calls == []
    reported, plan = fqr.run_native(circuit, return_plan=True, **options)
    assert len(calls) == 1 and plan.world_size == 1
    assert result.plan == reported.plan
    torch.testing.assert_close(result.shard_state.amplitudes, circuit.state())
    torch.testing.assert_close(
        result.shard_state.amplitudes, reported.shard_state.amplitudes
    )


def test_production_statevector_requires_initialized_process_group(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")

    with pytest.raises(ExecutionError, match="initialized torch.distributed"):
        fqr.run_native(
            fq.Circuit(2).h(0),
            mode="distributed_statevector",
            world_size=2,
            device="cpu",
        )


def test_distributed_mps_run_uses_backend_policy_transparently(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 1).rx(2, theta=0.2)

    result = run_advanced(
        circuit,
        mode="distributed_mps",
        world_size=2,
        max_bond=4,
    )
    plan = result.plan
    summary = result.summary()

    assert plan.recommended_mode == "distributed_mps"
    assert summary["distributed_backend_policy"]["profile"] == "development"
    assert summary["distributed_backend_policy"]["torch_backend"] == "local_tensor"
    assert summary["executor"] == "local_tensor_development_simulator"
    assert summary["mps_execution"] == "local_tensor_site_sharded_simulator"
    assert summary["scalability_claim_allowed"] is False


def test_distributed_mps_uses_env_local_world_size_without_code_change(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", "3")
    circuit = fq.Circuit(6)
    circuit.h(0).cx(0, 1).rx(2, theta=0.2).cx(3, 4).rz(5, theta=-0.1)

    result = run_advanced(
        circuit,
        mode="distributed_mps",
        max_bond=4,
    )
    plan = result.plan
    summary = result.summary()

    assert plan.world_size == 3
    assert summary["world_size"] == 3
    assert summary["executor"] == "local_tensor_development_simulator"
    assert summary["local_tensor_wires_by_rank"] == {0: (0, 1), 1: (2, 3), 2: (4, 5)}
    assert torch.allclose(
        result.to_statevector(),
        fqmps.run_mps(circuit, max_bond=4).to_statevector(),
        atol=1e-6,
    )


def test_distributed_tensor_network_run_uses_backend_policy_transparently(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 1).rz(2, theta=0.4)

    result = run_advanced(
        circuit,
        mode="distributed_tensor_network",
        world_size=2,
        max_intermediate_size=8,
    )
    plan = result.plan
    summary = result.summary()

    assert plan.recommended_mode == "distributed_tensor_network"
    assert summary["distributed_backend_policy"]["profile"] == "development"
    assert summary["distributed_backend_policy"]["torch_backend"] == "local_tensor"
    assert summary["executor"] == "local_tensor_development_simulator"
    assert summary["communication_tiers"]["model"] == "local_simulated_all_reduce"
    assert summary["scalability_claim_allowed"] is False


def test_distributed_tensor_network_uses_env_local_world_size_without_code_change(
    monkeypatch,
):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", "3")
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 1).rz(2, theta=0.4)

    result = run_advanced(
        circuit,
        mode="distributed_tensor_network",
        max_intermediate_size=8,
    )
    plan = result.plan
    summary = result.summary()

    assert plan.world_size == 3
    assert summary["world_size"] == 3
    assert set(summary["tasks_by_rank"]) == {0, 1, 2}
    assert summary["executor"] == "local_tensor_development_simulator"
    assert torch.allclose(
        result.to_statevector(),
        run_advanced(circuit, mode="tensor_network").to_statevector(),
        atol=1e-6,
    )


def test_explicit_local_modes_ignore_distributed_env_world_size(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", "4")
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 1).rz(2, theta=0.4)

    state_plan = run_advanced(circuit, mode="statevector").plan
    mps_plan = run_advanced(circuit, mode="mps", max_bond=4).plan
    tn_plan = run_advanced(circuit, mode="tensor_network").plan

    assert state_plan.world_size == 1
    assert mps_plan.world_size == 1
    assert tn_plan.world_size == 1


def test_development_production_statevector_parity_contract():
    circuit = fq.Circuit(3)
    circuit.h(0).x(2).cx(0, 2).rz(1, theta=0.3)

    report = require_development_production_parity(
        circuit,
        mode="distributed_statevector",
        world_size=2,
        device="cpu",
        atol=1e-6,
    )
    summary = report.summary()

    assert summary["passed"] is True
    assert summary["development_signature"] == summary["production_signature"]
    assert summary["numerical_reference_error"] <= 1e-6
    assert (
        summary["development_signature"]["distribution_semantics"]
        == "sharded_across_ranks"
    )


def test_development_production_mps_parity_contract():
    circuit = fq.Circuit(4)
    circuit.h(0).cx(0, 1).rx(2, theta=0.2).cx(2, 3)

    report = validate_development_production_parity(
        circuit,
        mode="distributed_mps",
        world_size=2,
        max_bond=8,
        atol=1e-6,
    )
    summary = report.summary()

    assert summary["passed"] is True
    assert summary["development_signature"] == summary["production_signature"]
    assert summary["numerical_reference_error"] <= 1e-6


def test_development_production_tensor_network_parity_contract():
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 1).rz(2, theta=0.4)

    report = validate_development_production_parity(
        circuit,
        mode="distributed_tensor_network",
        world_size=2,
        max_intermediate_size=8,
        atol=1e-6,
    )
    summary = report.summary()

    assert summary["passed"] is True
    assert summary["development_signature"] == summary["production_signature"]
    assert summary["numerical_reference_error"] <= 1e-6


def test_local_distributed_development_preflight_default_program():
    report = local_distributed_development_preflight(world_size=2)
    summary = report.summary()

    assert summary["passed"] is True
    assert summary["development_policy"]["profile"] == "development"
    assert summary["production_policy"]["profile"] == "production"
    assert set(summary["parity_reports"]) == {
        "distributed_statevector",
        "distributed_mps",
        "distributed_tensor_network",
    }
    assert all(item["passed"] for item in summary["parity_reports"].values())


def test_local_distributed_development_preflight_accepts_custom_program():
    circuit = fq.Circuit(3)
    circuit.h(0).cx(0, 1).rz(2, theta=0.5)

    report = local_distributed_development_preflight(
        circuit,
        world_size=2,
        modes=("distributed_statevector",),
    )

    assert report.passed is True
    assert report.modes == ("distributed_statevector",)
    assert report.parity_reports["distributed_statevector"].passed is True


@pytest.mark.parametrize(
    "resolver_name", ("_resolve_policy_from_options", "_peek_policy_from_options")
)
@pytest.mark.parametrize("invalid_policy", ("production", {"profile": "production"}))
def test_execution_rejects_invalid_backend_policy_objects(
    resolver_name: str, invalid_policy: object
) -> None:
    from flagquantum.runtime import execution

    resolver = getattr(execution, resolver_name)
    with pytest.raises(
        TypeError, match="distributed_backend_policy must be a DistributedBackendPolicy"
    ):
        resolver({"distributed_backend_policy": invalid_policy})


def test_shared_policy_resolver_preserves_override_provenance() -> None:
    from flagquantum.runtime.distributed.backend_policy import _resolve_backend_policy

    original = resolve_distributed_backend_policy(profile="development")
    source_before = dict(original.source)
    options: dict[str, Any] = {
        "distributed_backend_policy": original,
        "jax_backend": "pmap",
        "torch_backend": "torch_distributed",
        "unrelated": 17,
    }

    resolved = _resolve_backend_policy(options)

    assert resolved.jax_backend == "pmap"
    assert resolved.torch_backend == "torch_distributed"
    assert resolved.source == {
        **source_before,
        "runtime_jax_backend": "pmap",
        "runtime_torch_backend": "torch_distributed",
    }
    assert original.source == source_before
    assert original.jax_backend == "pmap_local_cpu"
    assert original.torch_backend == "local_tensor"
    assert options == {"unrelated": 17}


def test_replay_world_size_tracks_live_policy(monkeypatch):
    from flagquantum.runtime.distributed import backend_policy as policy

    for name in ("WORLD_SIZE", "FQ_LOCAL_WORLD_SIZE", "FQ_DISTRIBUTED_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(policy.dist, "is_available", lambda: True)
    monkeypatch.setattr(policy.dist, "is_initialized", lambda: False)
    assert policy._replay_world_size(admitted_cuda=True) == 1
    monkeypatch.setattr(policy.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(policy.dist, "get_world_size", lambda: 4)
    assert policy._replay_world_size(admitted_cuda=True) == 4
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "development")
    monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", "2")
    assert policy._replay_world_size(admitted_cuda=True) == 2
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "invalid")
    with pytest.raises(ValueError):
        policy._replay_world_size(admitted_cuda=True)


@pytest.mark.parametrize(
    ("override", "group_kind", "expected"),
    [
        (None, "implicit", 8),
        ("1", "implicit", 1),
        ("4", "implicit", 4),
        (None, "custom", 16),
        (None, "world", 8),
        ("4", "world", 4),
    ],
)
def test_production_statevector_resolves_torchrun_placement(
    monkeypatch, override, group_kind, expected
):
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.delenv("FQ_DISTRIBUTED_PROFILE", raising=False)
    monkeypatch.delenv("FQ_LOCAL_WORLD_SIZE", raising=False)
    if override is not None:
        monkeypatch.setenv("FQ_LOCAL_WORLD_SIZE", override)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 16)
    world = object()
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=world))
    group = {"implicit": None, "world": world, "custom": object()}[group_kind]
    captured = {}

    def execute(program, **options):
        captured.update(options)

    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.execute_torch_distributed_statevector",
        execute,
    )
    fqr.run_native(
        fq.Circuit(24).h(0).cx(0, 23),
        mode="distributed_statevector",
        device="cpu",
        process_group=group,
    )
    assert captured["local_world_size"] == expected
    assert captured.get("process_group") is group


@pytest.mark.parametrize("legacy", [False, True])
def test_production_layout_options_reach_executor(monkeypatch, legacy):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")
    captured = {}

    def execute(program, **options):
        captured.update(options)

    monkeypatch.setattr(
        "flagquantum.runtime.executors.statevector.execute_torch_distributed_statevector",
        execute,
    )
    config = dict(
        qubit_layout="communication_aware",
        preferred_local_qubits=(1,),
        persistent_qubit_layout=False,
    )
    supplied = (
        {k.replace("qubit", "wire"): v for k, v in config.items()} if legacy else config
    )
    with pytest.warns(DeprecationWarning, match="0.4.0") if legacy else nullcontext():
        fqr.run_native(
            fq.Circuit(2).h(1),
            mode="distributed_statevector",
            device="cpu",
            world_size=1,
            **supplied,
        )
    assert all(captured[k] == v for k, v in config.items())
    assert not any("wire" in k for k in captured)


def test_production_layout_rejects_ambiguous_names(monkeypatch):
    monkeypatch.setenv("FQ_DISTRIBUTED_PROFILE", "production")
    with pytest.raises(ExecutionError, match="persistent_qubit_layout"):
        fqr.run_native(
            fq.Circuit(2).h(1),
            mode="distributed_statevector",
            device="cpu",
            world_size=1,
            persistent_qubit_layout=True,
            persistent_wire_layout=False,
        )
