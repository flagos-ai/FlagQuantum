"""Contract tests for the fixed-workload MPS forward strong-scaling suite."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import platform
import statistics
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from benchmarks import build_mps_forward_strong_scaling_report as report
from benchmarks import mps_forward_strong_scaling as runner
from benchmarks.mps_forward_scaling_core import (
    CircuitCase,
    ReferenceState,
    candidate_norm_squared,
    compare_candidate_to_reference,
    compute_reference_state,
    evolve_dense_reference,
    evolve_mps_reference,
    gate_digest,
    gates_for,
    load_manifest,
    manifest_sha256,
    mps_inner_product,
    precision_cases,
    precision_cases_for_world,
    primary_case,
    reference_metadata,
    validate_manifest,
)

pytestmark = pytest.mark.benchmark_contract

MANIFEST_PATH = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "manifests"
    / "mps_forward_strong_scaling_v1.json"
)
SOURCE_COMMIT = "80c2e05b531279edb761eaa54e0e57cb02ea0a65"


def _manifest() -> dict[str, Any]:
    manifest, _ = load_manifest(MANIFEST_PATH)
    return copy.deepcopy(manifest)


@functools.lru_cache(maxsize=1)
def _gate_table() -> tuple[dict[str, int], dict[str, str]]:
    manifest, _ = load_manifest(MANIFEST_PATH)
    cases = (primary_case(manifest), *precision_cases(manifest))
    counts: dict[str, int] = {}
    digests: dict[str, str] = {}
    for case in cases:
        count, digest = runner._expected_gate_summary(case)
        counts[case.name] = count
        digests[case.name] = digest
    return counts, digests


def _gate_counts() -> dict[str, int]:
    return dict(_gate_table()[0])


def _gate_digests() -> dict[str, str]:
    return dict(_gate_table()[1])


def _synthetic_correctness_case(
    case: CircuitCase,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    prefix = "large_workload_" if case.role == "primary" else ""
    fidelity_limit = float(manifest["tolerances"][f"{prefix}fidelity_error"])
    norm_limit = float(manifest["tolerances"][f"{prefix}norm_squared_error"])
    if case.wires <= 16:
        reference = {
            "method": "independent_dense_statevector_complex128",
            "independent": True,
            "exact_circuit": True,
            "cap_applied": False,
            "discarded_weight": 0.0,
            "max_bond_reached": None,
            "norm_squared": 1.0,
        }
        candidate_max_bond = min(case.cap, 4)
    else:
        reference = {
            "method": "independent_cpu_mps_complex128",
            "independent": True,
            "exact_circuit": False,
            "cap_applied": True,
            "discarded_weight": 0.002,
            "max_bond_reached": min(case.cap, 32),
            "norm_squared": 0.998,
        }
        candidate_max_bond = min(case.cap, 48)
    reference_norm = float(reference["norm_squared"])
    candidate_norm = reference_norm * (1.0 + 1.0e-7)
    overlap_squared = reference_norm * candidate_norm * (1.0 - 1.0e-8)
    fidelity = overlap_squared / (reference_norm * candidate_norm)
    norm_absolute = abs(candidate_norm - reference_norm)
    tolerances = {
        "fidelity_error": fidelity_limit,
        "norm_squared_relative_error": norm_limit,
    }
    comparison = {
        "passed": True,
        "all_values_finite": True,
        "candidate_norm_squared": candidate_norm,
        "reference_norm_squared": reference_norm,
        "norm_squared_absolute_error": norm_absolute,
        "norm_squared_relative_error": norm_absolute / reference_norm,
        "overlap_absolute_squared": overlap_squared,
        "state_fidelity": fidelity,
        "fidelity_error": abs(1.0 - fidelity),
        "tolerances": dict(tolerances),
    }
    counts = _gate_counts()
    digests = _gate_digests()
    return {
        "name": case.name,
        "role": case.role,
        "passed": True,
        "error": None,
        "reference": reference,
        "comparison": comparison,
        "tolerances": tolerances,
        "gate_count": counts[case.name],
        "gate_digest_sha256": digests[case.name],
        "candidate_max_bond": candidate_max_bond,
    }


def _synthetic_correctness(
    manifest: dict[str, Any], *, world_size: int
) -> dict[str, Any]:
    primary = primary_case(manifest)
    cases = [_synthetic_correctness_case(primary, manifest)]
    cases.extend(
        _synthetic_correctness_case(case, manifest)
        for case in precision_cases_for_world(manifest, world_size)
    )
    return runner._correctness_summary(cases)


def _transport_counters(
    *,
    rank: int,
    world_size: int,
    local_world_size: int,
    hosts: list[str],
    transport_mode: str,
    fallback_ranks: frozenset[int],
) -> tuple[dict[str, int] | None, dict[str, dict[str, int]], str]:
    host = hosts[rank]
    same_host_peers = [
        other for other in range(world_size) if other != rank and hosts[other] == host
    ]
    cross_host_neighbors = [
        other
        for other in (rank - 1, rank + 1)
        if 0 <= other < world_size and hosts[other] != host
    ]
    deferred_fallback = transport_mode == "cuda-ipc-deferred-nccl"
    fallback_primitive = (
        "torch.distributed_point_to_point_deferred"
        if deferred_fallback
        else "torch.distributed_point_to_point"
    )
    ipc_mode = transport_mode in ("cuda-ipc", "cuda-ipc-deferred-nccl")
    if not ipc_mode or not same_host_peers:
        return None, {}, fallback_primitive
    boundary_messages = 0 if world_size == 1 else 4
    boundary_bytes = 0 if world_size == 1 else 512
    use_fallback = bool(cross_host_neighbors) or rank in fallback_ranks
    fallback_messages = 2 if use_fallback else 0
    fallback_bytes = 256 if use_fallback else 0
    ipc_messages = boundary_messages - fallback_messages
    ipc_bytes = boundary_bytes - fallback_bytes
    stats = {
        "cuda_ipc_messages_sent": ipc_messages // 2,
        "cuda_ipc_messages_received": ipc_messages - ipc_messages // 2,
        "cuda_ipc_bytes_sent": ipc_bytes // 2,
        "cuda_ipc_bytes_received": ipc_bytes - ipc_bytes // 2,
        "fallback_messages_sent": fallback_messages // 2,
        "fallback_messages_received": fallback_messages - fallback_messages // 2,
        "fallback_bytes_sent": fallback_bytes // 2,
        "fallback_bytes_received": fallback_bytes - fallback_bytes // 2,
        "drain_count": 1,
    }
    peer = same_host_peers[0]
    link_stats = {
        str(peer): {
            "logical_messages_sent": ipc_messages // 2,
            "logical_messages_received": ipc_messages - ipc_messages // 2,
            "payload_bytes_sent": ipc_bytes // 2,
            "payload_bytes_received": ipc_bytes - ipc_bytes // 2,
        }
    }
    primitives = ["cuda_ipc_tensor"]
    if use_fallback:
        primitives.append(fallback_primitive)
    return stats, link_stats, "+".join(primitives)


def _synthetic_rank_records(
    manifest: dict[str, Any],
    *,
    world_size: int,
    transport_mode: str = "nccl",
    local_world_size: int | None = None,
    iteration_seconds: float = 0.2,
    fallback_ranks: frozenset[int] = frozenset(),
) -> list[dict[str, Any]]:
    primary = primary_case(manifest)
    if local_world_size is None:
        local_world_size = world_size
    if local_world_size <= 0 or world_size % local_world_size != 0:
        raise ValueError("world size must be divisible by local world size")
    node_count = world_size // local_world_size
    hosts = [f"node-{rank // local_world_size}" for rank in range(world_size)]
    iterations = int(manifest["timing"]["iterations"])
    ownership = [
        list(
            range(
                rank * primary.wires // world_size,
                (rank + 1) * primary.wires // world_size,
            )
        )
        for rank in range(world_size)
    ]
    total_gates = _gate_counts()[primary.name]
    base_local, remainder = divmod(total_gates, world_size)
    local_gate_counts = [
        base_local + (1 if rank < remainder else 0) for rank in range(world_size)
    ]
    bond_dimensions = [
        min(primary.cap, 1 + index % primary.cap) for index in range(primary.wires - 1)
    ]
    local_tensor_bytes = [4096 for _ in range(world_size)]
    canonical_messages = [3 for _ in range(world_size)]
    canonical_bytes = [40 for _ in range(world_size)]
    canonical_temporary_bytes = [0 for _ in range(world_size)]
    records: list[dict[str, Any]] = []
    for rank in range(world_size):
        node_rank = rank // local_world_size
        local_rank = rank % local_world_size
        hostname = hosts[rank]
        stats, link_stats, primitive = _transport_counters(
            rank=rank,
            world_size=world_size,
            local_world_size=local_world_size,
            hosts=hosts,
            transport_mode=transport_mode,
            fallback_ranks=fallback_ranks,
        )
        boundary_messages = 0 if world_size == 1 else 4
        boundary_bytes = 0 if world_size == 1 else 512
        communication_messages = boundary_messages + canonical_messages[rank]
        communication_bytes = boundary_bytes + canonical_bytes[rank]
        accounting = {
            "rank": rank,
            "boundary_messages": boundary_messages,
            "boundary_bytes": boundary_bytes,
            "rebalance_messages": 0,
            "rebalance_bytes": 0,
            "canonicalization_messages_by_rank": list(canonical_messages),
            "canonicalization_bytes_by_rank": list(canonical_bytes),
            "communication_messages": communication_messages,
            "communication_bytes": communication_bytes,
            "communication_primitive": primitive,
        }
        host_samples = [
            iteration_seconds * (1.0 + 0.01 * index) for index in range(iterations)
        ]
        device_samples = [value * 0.8 for value in host_samples]
        iteration_accounting = [
            {
                "rank_seconds": host_samples[index],
                "device_seconds": device_samples[index],
                "result_accounting": copy.deepcopy(accounting),
                "transport_stats": None if stats is None else dict(stats),
            }
            for index in range(iterations)
        ]
        allocated_samples = [1024 * 1024 * (16 + rank) for _ in range(iterations)]
        reserved_samples = [value * 2 for value in allocated_samples]
        execution = {
            "executor": "pytorch_native_rank_owned_mps_forward_v1",
            "state_mode": "distributed_mps",
            "distribution_semantics": (
                "single_device_fast_path" if world_size == 1 else "sharded_across_ranks"
            ),
            "backend": "nccl",
            "world_size": world_size,
            "local_world_size": local_world_size,
            "node_count": node_count,
            "rank": rank,
            "rank_placement": {
                "rank": rank,
                "local_rank": local_rank,
                "node_rank": node_rank,
            },
            "rank_ownership": {
                "rank": rank,
                "world_size": world_size,
                "ownership": copy.deepcopy(ownership),
                "local_tensor_wires": list(ownership[rank]),
                "local_tensor_count": len(ownership[rank]),
            },
            "local_gate_count": local_gate_counts[rank],
            "boundary_gate_count": 0,
            "boundary_messages": boundary_messages,
            "boundary_bytes": boundary_bytes,
            "rebalance_messages": 0,
            "rebalance_bytes": 0,
            "rebalance_count": 0,
            "partition_history": [copy.deepcopy(ownership)],
            "bond_dimensions": list(bond_dimensions),
            "orthogonality_center": 0,
            "mixed_canonical_residual": 0.0,
            "state_norms": [1.0 for _ in range(world_size)],
            "communication_messages": communication_messages,
            "communication_bytes": communication_bytes,
            "communication_primitive": primitive,
            "collective_communication_backend": "nccl",
            "instruction_schedule": {
                "policy": "input_order",
                "wave_count": _gate_counts()[primary.name],
                "reordered_instruction_count": 0,
                "execution_order": list(range(_gate_counts()[primary.name])),
            },
            "local_tensor_bytes_by_rank": list(local_tensor_bytes),
            "canonicalization_messages_by_rank": list(canonical_messages),
            "canonicalization_bytes_by_rank": list(canonical_bytes),
            "canonicalization_temporary_bytes_by_rank": list(canonical_temporary_bytes),
            "truncation_error": 0.0,
            "truncation_semantics": "manifest_cutoff",
            "full_mps_reconstruction_count": 0,
            "full_state_materialization": False,
            "scalability_claim_allowed": False,
            "blockers": ["unsigned_development_run_not_release_evidence"],
            "layer_drain_count": 0,
            "gate_matrix_materialization": "prebuilt_cpu_to_device_once",
            "layer_cache_empty_at_return": True,
        }
        records.append(
            {
                "rank": rank,
                "local_rank": local_rank,
                "node_rank": node_rank,
                "hostname": hostname,
                "device": "cuda:0",
                "device_name": "NVIDIA A800-SXM4-80GB",
                "device_capability": "8.0",
                "device_total_memory_bytes": 85899345920,
                "local_world_size": local_world_size,
                "world_size": world_size,
                "runtime": {
                    "torch_version": str(torch.__version__),
                    "torch_cuda_version": str(torch.version.cuda),
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                    "mps_environment": {
                        "FQ_MPS_AUTO": "1",
                        "FQ_TRITON_MPS_QR_RECOVERY": "1",
                    },
                    "svd_driver": "auto",
                },
                "factorization_stats": {
                    "scope": runner.FACTORIZATION_STATS_SCOPE,
                    "gram_eigh": {
                        "selected": 12,
                        "selected_fp64": 0,
                        "fp64_retries": 0,
                        "fallbacks": 0,
                        "ineligible_requests": 0,
                        "nonfinite_outputs": 0,
                    },
                    "svd_fallback": {
                        "requested_driver_failures": 0,
                        "gesvd_driver_fallbacks": 0,
                        "isolated_gesvd_retries": 0,
                        "isolated_gesvd_matrices": 0,
                        "nonfinite_svd_outputs": 0,
                    },
                },
                "gate_digests_sha256": _gate_digests(),
                "host_samples_seconds": host_samples,
                "device_samples_seconds": device_samples,
                "memory_allocated_samples_bytes": allocated_samples,
                "memory_reserved_samples_bytes": reserved_samples,
                "peak_allocated_bytes": max(allocated_samples),
                "peak_reserved_bytes": max(reserved_samples),
                "iteration_accounting": iteration_accounting,
                "last_result_accounting": copy.deepcopy(accounting),
                "last_iteration_transport_stats": (
                    None if stats is None else dict(stats)
                ),
                "last_iteration_link_stats": copy.deepcopy(link_stats),
                "last_iteration_exchange_stats": {},
                "execution": execution,
            }
        )
    return records


def _synthetic_artifact(
    manifest: dict[str, Any],
    *,
    world_size: int,
    switch_profile: str = "pinned",
    transport_mode: str = "nccl",
    local_world_size: int | None = None,
    iteration_seconds: float = 0.2,
    fallback_ranks: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    _, manifest_digest = load_manifest(MANIFEST_PATH)
    records = _synthetic_rank_records(
        manifest,
        world_size=world_size,
        transport_mode=transport_mode,
        local_world_size=local_world_size,
        iteration_seconds=iteration_seconds,
        fallback_ranks=fallback_ranks,
    )
    if switch_profile == "clean":
        for row in records:
            row["runtime"].update(switch_profile="clean", mps_environment={})
    payload = runner._build_payload(
        args=SimpleNamespace(transport=transport_mode, mps_switches=switch_profile),
        manifest_path=MANIFEST_PATH,
        manifest=manifest,
        manifest_digest=manifest_digest,
        primary=primary_case(manifest),
        precision=precision_cases_for_world(manifest, world_size),
        gate_counts=_gate_counts(),
        gate_digests=_gate_digests(),
        rank_records=records,
        correctness=_synthetic_correctness(manifest, world_size=world_size),
    )
    return payload


def _blockers(
    payload: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[str, ...]:
    return runner.validate_payload(payload, manifest)


# ---------------------------------------------------------------------------
# Manifest contract
# ---------------------------------------------------------------------------


def test_manifest_loads_with_stable_canonical_digest():
    manifest, digest = load_manifest(MANIFEST_PATH)
    raw_text = MANIFEST_PATH.read_text(encoding="utf-8")
    raw = json.loads(raw_text)

    assert validate_manifest(copy.deepcopy(raw)) == raw
    assert manifest_sha256(raw) == digest
    assert manifest_sha256(manifest) == digest
    reordered = {key: raw[key] for key in reversed(list(raw))}
    assert manifest_sha256(reordered) == digest

    changed = copy.deepcopy(raw)
    changed["workload"]["seed"] += 1
    changed["workload"]["name"] = (
        f"tfim-{changed['workload']['wires']}"
        f"-d{changed['workload']['depth']}"
        f"-c{changed['workload']['cap']}"
        f"-s{changed['workload']['seed']}"
    )
    assert manifest_sha256(changed) != digest


def test_manifest_rejects_unknown_and_missing_keys():
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    extra = copy.deepcopy(raw)
    extra["unexpected"] = True
    with pytest.raises(ValueError, match="open_positions|keys differ"):
        validate_manifest(extra)

    missing = copy.deepcopy(raw)
    del missing["timing"]["statistic"]
    with pytest.raises(ValueError, match="keys differ"):
        validate_manifest(missing)


def test_manifest_rejects_nonfinite_json_text(tmp_path: Path):
    text = MANIFEST_PATH.read_text(encoding="utf-8")
    nan_text = text.replace('"cutoff": 0.0', '"cutoff": NaN', 1)
    assert '"cutoff": NaN' in nan_text
    poisoned = tmp_path / "nan_manifest.json"
    poisoned.write_text(nan_text, encoding="utf-8")

    with pytest.raises(ValueError, match="non-finite JSON constant"):
        load_manifest(poisoned)

    with pytest.raises(ValueError):
        manifest_sha256({"value": float("inf")})


def _mutate_wrong_schema(raw: dict[str, Any]) -> None:
    raw["schema_version"] = "flagquantum.mps_forward_strong_scaling.suite.v2"


def _mutate_wrong_dtype(raw: dict[str, Any]) -> None:
    raw["dtype"] = "torch.complex128"


def _mutate_negative_cutoff(raw: dict[str, Any]) -> None:
    raw["cutoff"] = -0.1


def _mutate_rebalance(raw: dict[str, Any]) -> None:
    raw["rebalance_threshold"] = 0.5


def _mutate_unknown_family(raw: dict[str, Any]) -> None:
    raw["workload"]["family"] = "zzz"
    raw["workload"]["name"] = (
        f"zzz-{raw['workload']['wires']}-d{raw['workload']['depth']}"
        f"-c{raw['workload']['cap']}-s{raw['workload']['seed']}"
    )


def _mutate_duplicate_name(raw: dict[str, Any]) -> None:
    raw["precision_cases"][1] = copy.deepcopy(raw["precision_cases"][0])


def _mutate_missing_baseline_world(raw: dict[str, Any]) -> None:
    raw["world_sizes"] = [world for world in raw["world_sizes"] if world != 1]


def _mutate_world_above_wires(raw: dict[str, Any]) -> None:
    raw["world_sizes"].append(128)


def _mutate_iterations_below_minimum(raw: dict[str, Any]) -> None:
    raw["timing"]["iterations"] = 2
    raw["timing"]["min_iterations"] = 3


def _mutate_wrong_statistic(raw: dict[str, Any]) -> None:
    raw["timing"]["statistic"] = "mean"


def _mutate_target_above_one(raw: dict[str, Any]) -> None:
    raw["targets"]["strong_scaling_efficiency"]["8"] = 1.1


def _mutate_non_integer_target_world(raw: dict[str, Any]) -> None:
    raw["targets"]["strong_scaling_efficiency"]["eight"] = 0.7


@pytest.mark.parametrize(
    "mutator",
    [
        _mutate_wrong_schema,
        _mutate_wrong_dtype,
        _mutate_negative_cutoff,
        _mutate_rebalance,
        _mutate_unknown_family,
        _mutate_duplicate_name,
        _mutate_missing_baseline_world,
        _mutate_world_above_wires,
        _mutate_iterations_below_minimum,
        _mutate_wrong_statistic,
        _mutate_target_above_one,
        _mutate_non_integer_target_world,
    ],
)
def test_manifest_rejects_invalid_cases_and_targets(mutator):
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mutator(raw)
    with pytest.raises(ValueError):
        validate_manifest(raw)


# ---------------------------------------------------------------------------
# Deterministic circuits and independent references
# ---------------------------------------------------------------------------


def test_gate_generation_is_deterministic_and_digest_sensitive():
    manifest, _ = load_manifest(MANIFEST_PATH)
    for case in (primary_case(manifest), *precision_cases(manifest)):
        first = gates_for(case)
        second = gates_for(case)
        assert len(first) == len(second)
        assert gate_digest(first) == gate_digest(second)
        assert all(
            left[0] == right[0] and torch.equal(left[1], right[1])
            for left, right in zip(first, second, strict=True)
        )
        perturbed = [(wires, matrix.clone()) for wires, matrix in first]
        wires, matrix = perturbed[0]
        perturbed[0] = (wires, matrix * torch.tensor(0.5, dtype=matrix.dtype))
        assert gate_digest(perturbed) != gate_digest(first)


def test_ghz_dense_reference_is_exact_bell_ladder():
    case = CircuitCase(
        name="ghz-6-d1-c2-s1",
        family="ghz",
        wires=6,
        depth=1,
        cap=2,
        seed=1,
        role="precision",
    )
    gates = gates_for(case)
    reference = evolve_dense_reference(case, gates)
    amplitudes = reference.tensors[0]

    assert len(gates) == 6
    assert reference.method == "independent_dense_statevector_complex128"
    assert reference.exact_circuit is True
    assert reference.cap_applied is False
    assert reference.max_bond_reached is None
    expected = torch.zeros(2**6, dtype=torch.complex128)
    expected[0] = 1 / 2**0.5
    expected[-1] = 1 / 2**0.5
    # Gate operands are fixed as complex64 in the manifest, so the promoted
    # complex128 statevector carries only the rounding of those inputs.
    assert torch.allclose(amplitudes, expected, atol=5e-8, rtol=0.0)
    assert reference.norm_squared == pytest.approx(1.0, abs=5e-8)


def test_precision_suite_capped_mps_matches_dense_reference_to_machine_precision():
    manifest, _ = load_manifest(MANIFEST_PATH)
    for case in precision_cases(manifest):
        gates = gates_for(case)
        dense = compute_reference_state(case, gates, cutoff=0.0)
        mps = evolve_mps_reference(case, gates, cutoff=0.0)

        assert dense.mode == "dense"
        assert mps.mode == "mps"
        assert mps.cap_applied is True
        assert mps.max_bond_reached is not None
        assert 1 <= mps.max_bond_reached <= case.cap
        assert mps.discarded_weight >= 0.0
        assert len(mps.tensors) == case.wires
        assert all(
            tensor.shape[1] == 2 and tensor.dtype == torch.complex128
            for tensor in mps.tensors
        )
        assert mps.tensors[0].shape[0] == 1
        assert mps.tensors[-1].shape[2] == 1

        comparison = compare_candidate_to_reference(
            candidate_tensors=mps.tensors,
            reference=dense,
            fidelity_tolerance=1e-10,
            norm_squared_tolerance=1e-10,
        )
        assert comparison["passed"] is True
        assert comparison["fidelity_error"] <= 1e-10
        assert comparison["norm_squared_relative_error"] <= 1e-10


def test_withheld_brickwork_grid_has_nontrivial_bond_dimensions():
    case = CircuitCase(
        name="brickwork-6-d4-c8-s77",
        family="brickwork",
        wires=6,
        depth=4,
        cap=8,
        seed=77,
        role="precision",
    )
    gates = gates_for(case)
    dense = evolve_dense_reference(case, gates)
    mps = evolve_mps_reference(case, gates, cutoff=0.0)

    assert mps.max_bond_reached is not None
    assert 1 < mps.max_bond_reached <= 8
    comparison = compare_candidate_to_reference(
        candidate_tensors=mps.tensors,
        reference=dense,
        fidelity_tolerance=1e-12,
        norm_squared_tolerance=1e-12,
    )
    assert comparison["passed"] is True
    assert comparison["fidelity_error"] <= 1e-12


def test_tfim_reference_preserves_complex_phases_and_flags_truncation():
    case = CircuitCase(
        name="tfim-8-d4-c2-s302",
        family="tfim",
        wires=8,
        depth=4,
        cap=2,
        seed=302,
        role="precision",
    )
    gates = gates_for(case)
    assert any(float(matrix.imag.abs().max()) > 0.1 for _, matrix in gates)

    dense = evolve_dense_reference(case, gates)
    truncated = evolve_mps_reference(case, gates, cutoff=0.0)
    assert truncated.max_bond_reached == 2
    assert truncated.discarded_weight > 0.0
    assert truncated.norm_squared < 1.0

    tight = compare_candidate_to_reference(
        candidate_tensors=truncated.tensors,
        reference=dense,
        fidelity_tolerance=1e-12,
        norm_squared_tolerance=1e-12,
    )
    assert tight["passed"] is False
    assert tight["state_fidelity"] < 1.0
    assert tight["fidelity_error"] == pytest.approx(1.0 - tight["state_fidelity"])

    metadata = reference_metadata(truncated)
    assert metadata["independent"] is True
    assert metadata["exact_circuit"] is False
    assert metadata["cap_applied"] is True
    assert metadata["discarded_weight"] == truncated.discarded_weight


def test_primary_64_wire_reference_respects_cap_and_discard_accounting():
    manifest, _ = load_manifest(MANIFEST_PATH)
    case = primary_case(manifest)
    gates = gates_for(case)
    reference = compute_reference_state(
        case,
        gates,
        cutoff=float(manifest["cutoff"]),
    )

    assert reference.mode == "mps"
    assert reference.method == "independent_cpu_mps_complex128"
    assert reference.exact_circuit is False
    assert reference.cap_applied is True
    assert reference.max_bond_reached == case.cap
    assert reference.discarded_weight > 0.0
    # The primary circuit must exercise capping without entering a strongly
    # truncated regime where tiny backend-order differences in SVD rounding
    # change the retained subspace and dominate the independent comparison.
    assert reference.discarded_weight < 1e-4
    assert reference.norm_squared == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < reference.norm_squared < 1.0
    assert len(reference.tensors) == case.wires
    assert all(
        tensor.shape[0] <= case.cap and tensor.shape[2] <= case.cap
        for tensor in reference.tensors
    )
    assert candidate_norm_squared(reference.tensors) == pytest.approx(
        reference.norm_squared,
        rel=1e-12,
    )
    assert all(bool(torch.isfinite(tensor).all()) for tensor in reference.tensors)


def test_dense_reference_rejects_wire_counts_above_the_tested_range():
    case = CircuitCase(
        name="ghz-17-d1-c2-s1",
        family="ghz",
        wires=17,
        depth=1,
        cap=2,
        seed=1,
        role="precision",
    )
    gates = gates_for(case)
    with pytest.raises(ValueError, match="limited to 16 wires"):
        evolve_dense_reference(case, gates)


# ---------------------------------------------------------------------------
# MPS inner products and tolerance gates
# ---------------------------------------------------------------------------


def _dense_from_mps(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
    state = tensors[0][0]
    for tensor in tensors[1:]:
        state = torch.tensordot(state, tensor, dims=([-1], [0]))
    return state.reshape(-1)


def _random_mps(
    bonds: list[int],
    *,
    seed: int,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    tensors = []
    for left, right in zip(bonds[:-1], bonds[1:], strict=True):
        real = torch.randn(left, 2, right, generator=generator, dtype=torch.float64)
        imag = torch.randn(left, 2, right, generator=generator, dtype=torch.float64)
        tensors.append(torch.complex(real, imag).to(torch.complex128))
    return tuple(tensors)


def test_mps_inner_product_matches_dense_for_unequal_bonds_and_non_orthogonal_states():
    bra_bonds = [1, 2, 3, 2, 1]
    ket_bonds = [1, 1, 2, 1, 1]
    bra = _random_mps(bra_bonds, seed=11)
    ket = _random_mps(ket_bonds, seed=29)
    assert len(bra) == len(ket) == 4
    assert bra[1].shape == (2, 2, 3)
    assert ket[1].shape == (1, 2, 2)

    dense_bra = _dense_from_mps(bra)
    dense_ket = _dense_from_mps(ket)
    expected = torch.vdot(dense_bra, dense_ket)
    actual = mps_inner_product(bra, ket)

    assert actual.dtype == torch.complex128
    assert torch.allclose(actual, expected, atol=1e-10, rtol=1e-10)
    conjugate = mps_inner_product(ket, bra)
    assert torch.allclose(conjugate, actual.conj(), atol=1e-10, rtol=1e-10)
    assert actual.imag.abs() > 1e-3

    norm_squared = mps_inner_product(bra, bra)
    assert norm_squared.imag.abs() < 1e-10
    norms = float(norm_squared.real)
    dense_norm = float(torch.vdot(dense_bra, dense_bra).real)
    assert abs(norms - dense_norm) <= 1e-10 * max(1.0, abs(dense_norm))
    assert norms > 0.0


def test_mps_inner_product_accepts_complex64_candidates_with_unequal_bonds():
    bra = tuple(tensor.to(torch.complex64) for tensor in _random_mps([1, 2, 1], seed=3))
    ket = tuple(tensor.to(torch.complex64) for tensor in _random_mps([1, 3, 1], seed=5))
    value = mps_inner_product(bra, ket)
    assert value.dtype == torch.complex128
    expected = torch.vdot(
        _dense_from_mps(tuple(t.to(torch.complex128) for t in bra)),
        _dense_from_mps(tuple(t.to(torch.complex128) for t in ket)),
    )
    assert torch.allclose(value, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_mps_inner_product_rejects_nonfinite_tensors(bad_value: float):
    tensors = [
        torch.zeros(1, 2, 1, dtype=torch.complex128),
        torch.zeros(1, 2, 1, dtype=torch.complex128),
    ]
    tensors[0][0, 0, 0] = complex(bad_value, 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        mps_inner_product(tensors, tensors)


def test_mps_inner_product_rejects_structurally_invalid_tensors():
    valid = _random_mps([1, 2, 1], seed=7)
    with pytest.raises(ValueError, match="at least one site"):
        mps_inner_product((), ())
    with pytest.raises(ValueError, match="different site counts"):
        mps_inner_product(valid, valid[:1])
    with pytest.raises(ValueError, match=r"shape \[left, 2, right\]"):
        mps_inner_product((valid[0].reshape(2, 2), *valid[1:]), valid)
    with pytest.raises(ValueError, match=r"shape \[left, 2, right\]"):
        mps_inner_product((valid[0].reshape(1, 4, 1), *valid[1:]), valid)
    broken_bond = (
        torch.zeros(1, 2, 3, dtype=torch.complex128),
        torch.zeros(2, 2, 1, dtype=torch.complex128),
    )
    with pytest.raises(ValueError, match="bond .* shapes do not match"):
        mps_inner_product(broken_bond, broken_bond)
    bad_final = (
        torch.zeros(1, 2, 1, dtype=torch.complex128),
        torch.zeros(1, 2, 2, dtype=torch.complex128),
    )
    with pytest.raises(ValueError, match="final bond"):
        mps_inner_product(bad_final, bad_final)


def _ghz_reference_tensors() -> tuple[torch.Tensor, ...]:
    case = CircuitCase(
        name="ghz-4-d1-c2-s2",
        family="ghz",
        wires=4,
        depth=1,
        cap=2,
        seed=2,
        role="precision",
    )
    gates = gates_for(case)
    return evolve_mps_reference(case, gates, cutoff=0.0).tensors


def test_compare_candidate_rejects_normalization_drift_and_phase_error():
    tensors = _ghz_reference_tensors()
    dense = evolve_dense_reference(
        CircuitCase(
            name="ghz-4-d1-c2-s2",
            family="ghz",
            wires=4,
            depth=1,
            cap=2,
            seed=2,
            role="precision",
        ),
        gates_for(
            CircuitCase(
                name="ghz-4-d1-c2-s2",
                family="ghz",
                wires=4,
                depth=1,
                cap=2,
                seed=2,
                role="precision",
            )
        ),
    )
    baseline = compare_candidate_to_reference(
        candidate_tensors=tensors,
        reference=dense,
        fidelity_tolerance=1e-6,
        norm_squared_tolerance=1e-6,
    )
    assert baseline["passed"] is True
    assert baseline["state_fidelity"] == pytest.approx(1.0, abs=1e-12)

    scaled = (2.0 * tensors[0], *tensors[1:])
    drift = compare_candidate_to_reference(
        candidate_tensors=scaled,
        reference=dense,
        fidelity_tolerance=1e-6,
        norm_squared_tolerance=1e-6,
    )
    assert drift["state_fidelity"] == pytest.approx(1.0, abs=1e-12)
    assert drift["candidate_norm_squared"] == pytest.approx(4.0, abs=1e-6)
    assert drift["norm_squared_relative_error"] == pytest.approx(3.0, abs=1e-6)
    assert drift["passed"] is False

    flipped = [tensor.clone() for tensor in tensors]
    flipped[-1][:, 1, :] *= -1.0
    phase_error = compare_candidate_to_reference(
        candidate_tensors=tuple(flipped),
        reference=dense,
        fidelity_tolerance=1e-6,
        norm_squared_tolerance=1e-6,
    )
    assert phase_error["fidelity_error"] == pytest.approx(1.0, abs=1e-12)
    assert phase_error["passed"] is False

    shifted = tuple(tensor * torch.exp(torch.tensor(0.3j)) for tensor in tensors)
    global_phase = compare_candidate_to_reference(
        candidate_tensors=shifted,
        reference=dense,
        fidelity_tolerance=1e-6,
        norm_squared_tolerance=1e-6,
    )
    assert global_phase["passed"] is True


def test_compare_candidate_rejects_nonfinite_candidates_and_invalid_inputs():
    tensors = _ghz_reference_tensors()
    dense = evolve_dense_reference(
        CircuitCase(
            name="ghz-4-d1-c2-s2",
            family="ghz",
            wires=4,
            depth=1,
            cap=2,
            seed=2,
            role="precision",
        ),
        gates_for(
            CircuitCase(
                name="ghz-4-d1-c2-s2",
                family="ghz",
                wires=4,
                depth=1,
                cap=2,
                seed=2,
                role="precision",
            )
        ),
    )
    poisoned = [tensor.clone() for tensor in tensors]
    poisoned[1][0, 0, 0] = complex(float("nan"), 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        compare_candidate_to_reference(
            candidate_tensors=tuple(poisoned),
            reference=dense,
            fidelity_tolerance=1e-3,
            norm_squared_tolerance=1e-3,
        )
    with pytest.raises(ValueError, match="fidelity tolerance"):
        compare_candidate_to_reference(
            candidate_tensors=tensors,
            reference=dense,
            fidelity_tolerance=-1.0,
            norm_squared_tolerance=1e-3,
        )
    with pytest.raises(ValueError, match="norm tolerance"):
        compare_candidate_to_reference(
            candidate_tensors=tensors,
            reference=dense,
            fidelity_tolerance=1e-3,
            norm_squared_tolerance=float("nan"),
        )
    wrong_size = ReferenceState(
        method="independent_dense_statevector_complex128",
        exact_circuit=True,
        cap_applied=False,
        tensors=(torch.zeros(8, dtype=torch.complex128),),
        norm_squared=0.0,
        discarded_weight=0.0,
        max_bond_reached=None,
        mode="dense",
    )
    with pytest.raises(ValueError, match="dense reference size"):
        compare_candidate_to_reference(
            candidate_tensors=tensors,
            reference=wrong_size,
            fidelity_tolerance=1e-3,
            norm_squared_tolerance=1e-3,
        )
    unknown_mode = ReferenceState(
        method="unknown",
        exact_circuit=False,
        cap_applied=False,
        tensors=tensors,
        norm_squared=1.0,
        discarded_weight=0.0,
        max_bond_reached=None,
        mode="other",
    )
    with pytest.raises(ValueError, match="unknown reference mode"):
        compare_candidate_to_reference(
            candidate_tensors=tensors,
            reference=unknown_mode,
            fidelity_tolerance=1e-3,
            norm_squared_tolerance=1e-3,
        )


# ---------------------------------------------------------------------------
# Artifact contract
# ---------------------------------------------------------------------------


def test_measured_environment_clears_inherited_mps_switches(monkeypatch):
    monkeypatch.setenv("FQ_MPS_AUTO", "0")
    monkeypatch.setenv("FQ_MPS_SVD_DRIVER", "gesvd")
    monkeypatch.setenv("FQ_MPS_CUSTOM_OVERRIDE", "enabled")
    monkeypatch.setenv("FQ_TRITON_MPS_DISPATCH", "1")
    monkeypatch.setenv("UNRELATED_ENVIRONMENT", "preserved")

    measured = runner.configure_measured_environment()

    assert measured == {
        "FQ_MPS_AUTO": "1",
        "FQ_TRITON_MPS_QR_RECOVERY": "1",
    }
    assert os.environ["FQ_MPS_AUTO"] == "1"
    assert os.environ["FQ_TRITON_MPS_QR_RECOVERY"] == "1"
    assert os.environ["UNRELATED_ENVIRONMENT"] == "preserved"
    assert not any(
        key.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
        for key in os.environ
        if key not in runner.MEASURED_MPS_ENVIRONMENT
    )


def test_environment_record_is_required_and_pinned():
    manifest = _manifest()
    original = _synthetic_artifact(manifest, world_size=2)

    missing = copy.deepcopy(original)
    del missing["environment"]
    assert "missing_environment_record" in _blockers(missing, manifest)

    unpinned = copy.deepcopy(original)
    unpinned["environment"]["mps_switches"]["FQ_MPS_AUTO"] = "0"
    blockers = _blockers(unpinned, manifest)
    assert "mps_auto_route_not_pinned" in blockers
    assert "environment_mps_switches_mismatch" in blockers


def test_rank_environment_and_factorization_stats_are_required_and_consistent():
    manifest = _manifest()
    original = _synthetic_artifact(manifest, world_size=2)

    missing_rank_environment = copy.deepcopy(original)
    del missing_rank_environment["rank_records"][1]["runtime"]["mps_environment"]
    blockers = _blockers(missing_rank_environment, manifest)
    assert "invalid_rank_mps_environment" in blockers
    assert "heterogeneous_mps_environment" in blockers

    inconsistent_rank_environment = copy.deepcopy(original)
    inconsistent_rank_environment["rank_records"][1]["runtime"]["mps_environment"][
        "FQ_MPS_TRAINING_ROTATIONS"
    ] = "torch"
    assert "heterogeneous_mps_environment" in _blockers(
        inconsistent_rank_environment, manifest
    )

    missing_stats = copy.deepcopy(original)
    del missing_stats["rank_records"][0]["factorization_stats"]
    assert "missing_rank_factorization_stats" in _blockers(missing_stats, manifest)

    invalid_stats = copy.deepcopy(original)
    invalid_stats["rank_records"][0]["factorization_stats"]["gram_eigh"][
        "selected"
    ] = True
    assert "invalid_rank_factorization_stats" in _blockers(invalid_stats, manifest)


def test_complete_world_1_and_world_2_artifacts_validate():
    manifest = _manifest()
    for world_size in (1, 2, 4):
        payload = _synthetic_artifact(manifest, world_size=world_size)
        assert payload["validation_blockers"] == []
        assert payload["world_size"] == world_size
        assert payload["scalability_claim_allowed"] is False
        assert payload["release_gate_allowed"] is False
        assert payload["distribution_semantics"] == "sharded_across_ranks"
        assert payload["node_count"] == 1
        assert _blockers(payload, manifest) == ()


def test_world_16_artifact_records_ineligible_precision_cases_explicitly():
    manifest = _manifest()
    payload = _synthetic_artifact(manifest, world_size=16)

    assert payload["validation_blockers"] == []
    assert [case["name"] for case in payload["precision_cases"]] == [
        "ghz-16-d1-c2-s1602",
        "brickwork-16-d6-c256-s1616",
    ]
    assert {case["name"] for case in payload["skipped_precision_cases"]} == {
        "ghz-8-d1-c2-s802",
        "brickwork-8-d8-c16-s808",
        "brickwork-12-d8-c64-s1212",
    }
    assert all(
        case["reason"] == "world_size_exceeds_rank_owned_sites"
        for case in payload["skipped_precision_cases"]
    )
    assert _blockers(payload, manifest) == ()


def test_cuda_ipc_single_node_artifacts_validate_with_link_accounting():
    manifest = _manifest()
    for world_size in (2, 4):
        payload = _synthetic_artifact(
            manifest,
            world_size=world_size,
            transport_mode="cuda-ipc",
        )
        assert payload["validation_blockers"] == []
        partition = payload["communication"]["partitioned_by_rank"]
        assert [row["transport_mode"] for row in partition] == ["cuda-ipc"] * world_size
        assert all(row["cuda_ipc_messages"] > 0 for row in partition)
        assert all(row["fallback_messages"] == 0 for row in partition)
        assert all(row["transport_drain_count"] == 1 for row in partition)
        assert all(
            row["communication_primitive"] == "cuda_ipc_tensor" for row in partition
        )
        assert _blockers(payload, manifest) == ()


def test_cuda_ipc_mixed_node_requires_cross_host_fallback_on_boundary_ranks():
    manifest = _manifest()
    payload = _synthetic_artifact(
        manifest,
        world_size=8,
        transport_mode="cuda-ipc",
        local_world_size=4,
    )
    assert payload["node_count"] == 2
    assert payload["validation_blockers"] == []
    partition = payload["communication"]["partitioned_by_rank"]
    for row in partition:
        rank = row["rank"]
        if rank in (3, 4):
            assert row["fallback_messages"] == 2
            assert row["cuda_ipc_messages"] == 2
            assert row["communication_primitive"] == (
                "cuda_ipc_tensor+torch.distributed_point_to_point"
            )
        else:
            assert row["fallback_messages"] == 0
            assert row["cuda_ipc_messages"] == 4
    assert _blockers(payload, manifest) == ()

    missing_fallback = copy.deepcopy(payload)
    for rank_record in missing_fallback["rank_records"]:
        if rank_record["rank"] not in (3, 4):
            continue
        stats = rank_record["last_iteration_transport_stats"]
        stats["cuda_ipc_messages_sent"] = 2
        stats["cuda_ipc_messages_received"] = 2
        stats["cuda_ipc_bytes_sent"] = 256
        stats["cuda_ipc_bytes_received"] = 256
        stats["fallback_messages_sent"] = 0
        stats["fallback_messages_received"] = 0
        stats["fallback_bytes_sent"] = 0
        stats["fallback_bytes_received"] = 0
        for entry in rank_record["iteration_accounting"]:
            entry["transport_stats"] = dict(stats)
        for link in rank_record["last_iteration_link_stats"].values():
            link["logical_messages_sent"] = 2
            link["logical_messages_received"] = 2
            link["payload_bytes_sent"] = 256
            link["payload_bytes_received"] = 256
    blockers = _blockers(missing_fallback, manifest)
    assert "cross_host_boundary_missing_fallback" in blockers


def test_cuda_ipc_deferred_nccl_multi_node_artifact_validates():
    manifest = _manifest()
    payload = _synthetic_artifact(
        manifest,
        world_size=8,
        transport_mode="cuda-ipc-deferred-nccl",
        local_world_size=4,
    )
    assert payload["transport_mode"] == "cuda-ipc-deferred-nccl"
    assert payload["communication_scope"] == (
        "same_host_cuda_ipc_with_cross_host_deferred_nccl_fallback"
    )
    assert (
        "deferred_nccl_transport_is_experimental_opt_in"
        in payload["scalability_blockers"]
    )
    assert payload["validation_blockers"] == []
    partition = payload["communication"]["partitioned_by_rank"]
    for row in partition:
        assert row["transport_drain_count"] == 1
        if row["rank"] in (3, 4):
            assert row["fallback_messages"] == 2
            assert row["communication_primitive"] == (
                "cuda_ipc_tensor+torch.distributed_point_to_point_deferred"
            )
        else:
            assert row["fallback_messages"] == 0
            assert row["communication_primitive"] == "cuda_ipc_tensor"
    assert _blockers(payload, manifest) == ()

    stale_primitive = copy.deepcopy(payload)
    for rank_record in stale_primitive["rank_records"]:
        if rank_record["rank"] not in (3, 4):
            continue
        for accounting in [
            rank_record["last_result_accounting"],
            rank_record["execution"],
            *(
                entry["result_accounting"]
                for entry in rank_record["iteration_accounting"]
            ),
        ]:
            accounting["communication_primitive"] = (
                "cuda_ipc_tensor+torch.distributed_point_to_point"
            )
    assert "fallback_primitive_missing" in _blockers(stale_primitive, manifest)


def test_cuda_ipc_deferred_nccl_single_node_artifact_validates():
    manifest = _manifest()
    payload = _synthetic_artifact(
        manifest,
        world_size=4,
        transport_mode="cuda-ipc-deferred-nccl",
    )
    assert payload["validation_blockers"] == []
    partition = payload["communication"]["partitioned_by_rank"]
    assert all(row["fallback_messages"] == 0 for row in partition)
    assert all(row["communication_primitive"] == "cuda_ipc_tensor" for row in partition)
    assert _blockers(payload, manifest) == ()


def test_rank_coverage_placement_and_ownership_tampering_is_rejected():
    manifest = _manifest()
    original = _synthetic_artifact(manifest, world_size=2)

    missing = copy.deepcopy(original)
    missing["rank_records"] = missing["rank_records"][:1]
    assert "incomplete_rank_records" in _blockers(missing, manifest)

    wrong_order = copy.deepcopy(original)
    wrong_order["rank_records"] = list(reversed(wrong_order["rank_records"]))
    assert "invalid_rank_order" in _blockers(wrong_order, manifest)

    wrong_placement = copy.deepcopy(original)
    wrong_placement["rank_placement"][0]["local_rank"] = 1
    assert "rank_placement_mismatch" in _blockers(wrong_placement, manifest)

    wrong_node_rank = _synthetic_artifact(
        manifest,
        world_size=2,
        local_world_size=1,
    )
    wrong_node_rank["rank_records"][1]["node_rank"] = 0
    assert "invalid_node_rank" in _blockers(wrong_node_rank, manifest)

    wrong_ownership = copy.deepcopy(original)
    wrong_ownership["ownership_by_rank"] = [[0, 1, 2], [3, 4]]
    assert "invalid_rank_ownership" in _blockers(wrong_ownership, manifest)

    wrong_execution_ownership = copy.deepcopy(original)
    wrong_execution_ownership["rank_records"][0]["execution"]["rank_ownership"][
        "local_tensor_wires"
    ] = [0, 1]
    assert "rank_execution_ownership_mismatch" in _blockers(
        wrong_execution_ownership, manifest
    )

    wrong_execution_placement = copy.deepcopy(original)
    wrong_execution_placement["rank_records"][0]["execution"]["rank_placement"][
        "node_rank"
    ] = 1
    assert "rank_execution_placement_mismatch" in _blockers(
        wrong_execution_placement, manifest
    )


def test_timing_memory_and_execution_tampering_is_rejected():
    manifest = _manifest()
    original = _synthetic_artifact(manifest, world_size=2)

    forged_median = copy.deepcopy(original)
    forged_median["timing"]["median_seconds"] += 0.01
    assert "invalid_reported_timing" in _blockers(forged_median, manifest)

    forged_sample = copy.deepcopy(original)
    forged_sample["rank_records"][0]["host_samples_seconds"][0] += 0.05
    assert "iteration_accounting_host_time_mismatch" in _blockers(
        forged_sample, manifest
    )

    forged_imbalance = copy.deepcopy(original)
    forged_imbalance["rank_imbalance"]["ratio"] *= 1.5
    assert "invalid_rank_imbalance" in _blockers(forged_imbalance, manifest)

    invalid_memory = copy.deepcopy(original)
    invalid_memory["rank_records"][0]["peak_reserved_bytes"] = 1
    assert "rank_peak_reserved_below_allocated" in _blockers(invalid_memory, manifest)

    empty_footprint = copy.deepcopy(original)
    for row in empty_footprint["rank_records"]:
        row["execution"]["local_tensor_bytes_by_rank"] = [0, 0]
    assert "empty_rank_tensor_footprint" in _blockers(empty_footprint, manifest)

    leakage = copy.deepcopy(original)
    leakage["rank_records"][0]["execution"]["full_state_materialization"] = True
    assert "production_executor_materialized_full_state" in _blockers(leakage, manifest)

    scalar_claim = copy.deepcopy(original)
    scalar_claim["scalability_claim_allowed"] = True
    scalar_claim["release_gate_allowed"] = True
    blockers = _blockers(scalar_claim, manifest)
    assert "development_artifact_must_reject_scalability_claim" in blockers
    assert "development_artifact_must_reject_release" in blockers

    missing_schedule = copy.deepcopy(original)
    del missing_schedule["rank_records"][0]["execution"]["instruction_schedule"]
    assert "incomplete_rank_execution_summary" in _blockers(missing_schedule, manifest)

    non_object_schedule = copy.deepcopy(original)
    non_object_schedule["rank_records"][0]["execution"]["instruction_schedule"] = None
    assert "invalid_instruction_schedule" in _blockers(non_object_schedule, manifest)

    bad_schedule_order = copy.deepcopy(original)
    schedule = bad_schedule_order["rank_records"][0]["execution"][
        "instruction_schedule"
    ]
    schedule["execution_order"][0] = schedule["execution_order"][1]
    assert "invalid_instruction_execution_order" in _blockers(
        bad_schedule_order, manifest
    )

    bad_reorder_count = copy.deepcopy(original)
    bad_reorder_count["rank_records"][0]["execution"]["instruction_schedule"][
        "reordered_instruction_count"
    ] = 1
    assert "instruction_schedule_reorder_mismatch" in _blockers(
        bad_reorder_count, manifest
    )

    bad_wave_count = copy.deepcopy(original)
    bad_wave_count["rank_records"][0]["execution"]["instruction_schedule"][
        "wave_count"
    ] = (_gate_counts()[primary_case(manifest).name] + 1)
    assert "invalid_instruction_schedule_wave_count" in _blockers(
        bad_wave_count, manifest
    )


def test_communication_partition_tampering_and_missing_cuda_ipc_accounting_are_rejected():
    manifest = _manifest()
    original = _synthetic_artifact(
        manifest,
        world_size=2,
        transport_mode="cuda-ipc",
    )

    wrong_partition = copy.deepcopy(original)
    wrong_partition["communication"]["partitioned_by_rank"][0][
        "communication_bytes"
    ] += 1
    assert "communication_partition_mismatch" in _blockers(wrong_partition, manifest)

    wrong_link = copy.deepcopy(original)
    wrong_link["rank_records"][0]["last_iteration_link_stats"]["1"][
        "logical_messages_sent"
    ] += 1
    assert "cuda_ipc_link_message_mismatch" in _blockers(wrong_link, manifest)

    missing_stats = copy.deepcopy(original)
    row = missing_stats["rank_records"][0]
    row["last_iteration_transport_stats"] = None
    for entry in row["iteration_accounting"]:
        entry["transport_stats"] = None
    blockers = _blockers(missing_stats, manifest)
    assert "transport_stats_missing_for_reported_route" in blockers

    nccl_with_ipc_stats = _synthetic_artifact(manifest, world_size=2)
    forged_stats = {
        "cuda_ipc_messages_sent": 1,
        "cuda_ipc_messages_received": 1,
        "cuda_ipc_bytes_sent": 64,
        "cuda_ipc_bytes_received": 64,
        "fallback_messages_sent": 0,
        "fallback_messages_received": 0,
        "fallback_bytes_sent": 0,
        "fallback_bytes_received": 0,
        "drain_count": 1,
    }
    nccl_row = nccl_with_ipc_stats["rank_records"][0]
    nccl_row["last_iteration_transport_stats"] = dict(forged_stats)
    for entry in nccl_row["iteration_accounting"]:
        entry["transport_stats"] = dict(forged_stats)
    assert "nccl_run_reported_cuda_ipc_transport_stats" in _blockers(
        nccl_with_ipc_stats, manifest
    )

    single_host_fallback = copy.deepcopy(original)
    for row in single_host_fallback["rank_records"]:
        stats = row["last_iteration_transport_stats"]
        stats["cuda_ipc_messages_sent"] = 1
        stats["cuda_ipc_messages_received"] = 1
        stats["cuda_ipc_bytes_sent"] = 128
        stats["cuda_ipc_bytes_received"] = 128
        stats["fallback_messages_sent"] = 1
        stats["fallback_messages_received"] = 1
        stats["fallback_bytes_sent"] = 128
        stats["fallback_bytes_received"] = 128
        for entry in row["iteration_accounting"]:
            entry["transport_stats"] = dict(stats)
        row["last_iteration_link_stats"]["1"] = {
            "logical_messages_sent": 1,
            "logical_messages_received": 1,
            "payload_bytes_sent": 128,
            "payload_bytes_received": 128,
        }
        for target in (
            row["last_result_accounting"],
            *[entry["result_accounting"] for entry in row["iteration_accounting"]],
            row["execution"],
        ):
            target["communication_primitive"] = (
                "cuda_ipc_tensor+torch.distributed_point_to_point"
            )
    assert "single_host_run_used_cross_host_fallback" in _blockers(
        single_host_fallback, manifest
    )


def test_mixed_node_interior_rank_fallback_is_rejected():
    manifest = _manifest()
    payload = _synthetic_artifact(
        manifest,
        world_size=8,
        transport_mode="cuda-ipc",
        local_world_size=4,
        fallback_ranks=frozenset({1}),
    )
    blockers = _blockers(payload, manifest)
    assert "interior_rank_used_cross_host_fallback" in blockers


def test_correctness_tampering_is_rejected():
    manifest = _manifest()
    original = _synthetic_artifact(manifest, world_size=1)

    missing_case = copy.deepcopy(original)
    missing_case["correctness"]["cases"].pop()
    assert "incomplete_correctness_cases" in _blockers(missing_case, manifest)

    inconsistent_fidelity = copy.deepcopy(original)
    primary_name = primary_case(manifest).name
    primary_case_result = next(
        case
        for case in inconsistent_fidelity["correctness"]["cases"]
        if case["name"] == primary_name
    )
    primary_case_result["comparison"]["state_fidelity"] += 1e-4
    assert f"fidelity_inconsistent_{primary_name}" in _blockers(
        inconsistent_fidelity, manifest
    )

    gate_violation = copy.deepcopy(original)
    primary_case_result = next(
        case
        for case in gate_violation["correctness"]["cases"]
        if case["name"] == primary_name
    )
    comparison = primary_case_result["comparison"]
    comparison["state_fidelity"] = 0.9
    comparison["fidelity_error"] = 0.1
    comparison["passed"] = True
    assert f"fidelity_gate_violation_{primary_name}" in _blockers(
        gate_violation, manifest
    )

    failed_case = copy.deepcopy(original)
    failed_case["correctness"]["cases"][0]["passed"] = False
    failed_case["correctness"]["passed"] = True
    blockers = _blockers(failed_case, manifest)
    assert "correctness_summary_inconsistent" in blockers
    assert "correctness_failed" in blockers

    forged_reference = copy.deepcopy(original)
    forged_reference["correctness"]["cases"][0]["reference"]["independent"] = False
    assert f"reference_not_independent_{primary_name}" in _blockers(
        forged_reference, manifest
    )


def test_manifest_binding_tampering_is_rejected():
    manifest = _manifest()
    original = _synthetic_artifact(manifest, world_size=1)

    forged_digest = copy.deepcopy(original)
    forged_digest["manifest"]["sha256"] = "0" * 64
    assert "manifest_sha256_mismatch" in _blockers(forged_digest, manifest)

    forged_gate = copy.deepcopy(original)
    forged_gate["gate_digests_sha256"][primary_case(manifest).name] = "0" * 64
    assert "gate_digest_mismatch" in _blockers(forged_gate, manifest)

    previously_failed = copy.deepcopy(original)
    previously_failed["validation_blockers"] = ["forged_previous_failure"]
    assert "artifact_previously_failed_validation" in _blockers(
        previously_failed, manifest
    )

    invalid_root = _blockers([], manifest)  # type: ignore[arg-type]
    assert invalid_root == ("invalid_payload_root",)


# ---------------------------------------------------------------------------
# Report aggregation
# ---------------------------------------------------------------------------


def _write_artifact(tmp_path: Path, name: str, payload: dict[str, Any]) -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(payload, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _synthetic_cuquantum_artifact(
    *,
    ratios: tuple[float, ...] = (3.0, 2.0),
    source_revision: str = SOURCE_COMMIT,
) -> dict[str, Any]:
    iterations = 31
    target = 1.5
    results: list[dict[str, Any]] = []
    for index, ratio in enumerate(ratios):
        cuquantum_median = 30.0 + index
        flagquantum_median = cuquantum_median / ratio
        results.append(
            {
                "name": f"synthetic-{index}",
                "accuracy_passed": True,
                "timing_complete": True,
                "fastest_qualified_cuquantum": "gesvd",
                "qualified_cuquantum_drivers": ["gesvd"],
                "samples_ms": {
                    "cuquantum.gesvd": [cuquantum_median] * iterations,
                    "flagquantum": [flagquantum_median] * iterations,
                },
                "median_ms": {
                    "cuquantum.gesvd": cuquantum_median,
                    "flagquantum": flagquantum_median,
                },
                "speedup_vs_fastest_qualified_cuquantum": (
                    cuquantum_median / flagquantum_median
                ),
            }
        )
    case_ratios = [row["speedup_vs_fastest_qualified_cuquantum"] for row in results]
    geomean = statistics.geometric_mean(case_ratios)
    return {
        "schema_version": "flagquantum.mps_cuquantum_forward.report.v1",
        "source_revision": source_revision,
        "world_size": 1,
        "local_world_size": 1,
        "node_count": 1,
        "distribution_semantics": "single_device_fast_path",
        "communication_bytes": 0,
        "cuquantum_version": "26.12.0",
        "warmup": 2,
        "iterations": iterations,
        "scalability_claim_allowed": False,
        "results": results,
        "summary": {
            "cases_total": len(results),
            "cases_accuracy_passed": len(results),
            "accuracy_passed": True,
            "timing_complete": True,
            "certified_set_complete": True,
            "cuquantum_geomean_speedup": geomean,
            "cuquantum_minimum_speedup": min(case_ratios),
            "single_node_target": target,
            "single_node_target_met": geomean >= target,
            "arbitrary_circuit_claim_allowed": False,
            "scalability_claim_allowed": False,
            "release_gate_allowed": False,
            "claim_scope": "synthetic single-device contract fixture",
        },
    }


def test_report_aggregates_measured_worlds_and_keeps_release_blockers(tmp_path: Path):
    manifest = _manifest()
    world_1 = _synthetic_artifact(manifest, world_size=1, iteration_seconds=0.2)
    world_2 = _synthetic_artifact(manifest, world_size=2, iteration_seconds=0.11)
    paths = [
        _write_artifact(tmp_path, "world_2.json", world_2),
        _write_artifact(tmp_path, "world_1.json", world_1),
    ]

    report_payload = report.build_report(
        manifest_path=MANIFEST_PATH,
        artifact_paths=paths,
        source_commit=SOURCE_COMMIT,
    )

    assert report_payload["schema_version"] == report.SCHEMA
    assert report_payload["scalability_claim_allowed"] is False
    assert report_payload["release_gate_allowed"] is False
    assert report_payload["non_release_evidence"] is True
    assert report_payload["measured_world_sizes"] == [1, 2]
    assert report_payload["missing_manifest_world_sizes"] == [4, 8, 16]
    assert report_payload["all_manifest_world_sizes_measured"] is False
    assert report_payload["all_strong_scaling_targets_passed"] is False
    assert report_payload["workload"]["name"] == primary_case(manifest).name
    assert report_payload["manifest"]["sha256"] == manifest_sha256(manifest)

    baseline_median = world_1["timing"]["median_seconds"]
    sharded_median = world_2["timing"]["median_seconds"]
    results = {row["world_size"]: row for row in report_payload["world_results"]}
    assert results[1]["median_seconds"] == pytest.approx(baseline_median)
    assert results[1]["speedup_over_world_1"] == pytest.approx(1.0)
    assert results[2]["speedup_over_world_1"] == pytest.approx(
        baseline_median / sharded_median
    )
    assert results[2]["strong_scaling_efficiency"] == pytest.approx(
        baseline_median / sharded_median / 2.0
    )

    strong_targets = {
        target["world_size"]: target
        for target in report_payload["strong_scaling_targets"]
    }
    assert set(strong_targets) == {8, 16}
    assert strong_targets[8]["status"] == "not_measured"
    assert strong_targets[8]["passed"] is False
    assert strong_targets[8]["blocker"] == "strong_scaling_world_8_not_measured"
    assert strong_targets[16]["status"] == "not_measured"

    weak_targets = report_payload["weak_scaling_targets"]
    assert [target["world_size"] for target in weak_targets] == [64]
    assert weak_targets[0]["status"] == "not_measured"
    assert weak_targets[0]["passed"] is False

    single_card = report_payload["single_card_cuquantum"]
    assert single_card["status"] == "not_measured"
    assert single_card["passed"] is False
    assert single_card["observed_geomean_speedup"] is None
    regression = report_payload["certified_regression"]
    assert regression["status"] == "not_measured"
    assert regression["passed"] is False

    blockers = report_payload["scalability_blockers"]
    assert "single_card_cuquantum_comparison_not_integrated" in blockers
    assert "certified_regression_baseline_not_integrated" in blockers
    assert "manifest_world_size_4_not_measured" in blockers
    assert "manifest_world_size_8_not_measured" in blockers
    assert "strong_scaling_world_8_not_measured" in blockers
    assert "weak_scaling_world_64_not_measured" in blockers
    assert "weak_scaling_64_rank_measurement_not_observed" in blockers
    assert report_payload["certified_strong_scaling_world_sizes"] == []
    assert report_payload["hardware"]["measured_ranks_max"] == 2
    assert [item["world_size"] for item in report_payload["input_artifacts"]] == [1, 2]


def test_report_integrates_single_card_cuquantum_comparison(tmp_path: Path):
    manifest = _manifest()
    world_1 = _synthetic_artifact(manifest, world_size=1)
    world_1_path = _write_artifact(tmp_path, "world_1.json", world_1)
    cuquantum = _synthetic_cuquantum_artifact()
    cuquantum_path = _write_artifact(tmp_path, "cuquantum.json", cuquantum)

    report_payload = report.build_report(
        manifest_path=MANIFEST_PATH,
        artifact_paths=[world_1_path],
        source_commit=SOURCE_COMMIT,
        cuquantum_artifact_path=cuquantum_path,
    )

    single_card = report_payload["single_card_cuquantum"]
    assert single_card["status"] == "passed"
    assert single_card["passed"] is True
    assert single_card["observed_geomean_speedup"] == pytest.approx(
        cuquantum["summary"]["cuquantum_geomean_speedup"]
    )
    assert single_card["observed_minimum_speedup"] == pytest.approx(min(3.0, 2.0))
    assert single_card["cases_total"] == 2
    assert single_card["cases_accuracy_passed"] == 2
    assert single_card["source_revision"] == SOURCE_COMMIT
    assert single_card["blocker"] is None
    assert (
        single_card["artifact"]["sha256"]
        == hashlib.sha256(cuquantum_path.read_bytes()).hexdigest()
    )
    assert (
        "single_card_cuquantum_comparison_not_integrated"
        not in report_payload["scalability_blockers"]
    )
    assert (
        "certified_regression_baseline_not_integrated"
        in report_payload["scalability_blockers"]
    )
    assert report_payload["scalability_claim_allowed"] is False
    assert report_payload["release_gate_allowed"] is False

    output = tmp_path / "report-with-cuquantum.json"
    exit_code = report.main(
        [
            "--manifest",
            str(MANIFEST_PATH),
            "--input",
            str(world_1_path),
            "--cuquantum-input",
            str(cuquantum_path),
            "--output",
            str(output),
            "--source-commit",
            SOURCE_COMMIT,
        ]
    )
    assert exit_code == 0
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["single_card_cuquantum"]["status"] == "passed"


def test_report_records_single_card_cuquantum_below_target_as_failed(tmp_path: Path):
    manifest = _manifest()
    world_1 = _synthetic_artifact(manifest, world_size=1)
    world_1_path = _write_artifact(tmp_path, "world_1.json", world_1)
    cuquantum = _synthetic_cuquantum_artifact(ratios=(1.2, 1.1))
    cuquantum_path = _write_artifact(tmp_path, "slow_cuquantum.json", cuquantum)

    report_payload = report.build_report(
        manifest_path=MANIFEST_PATH,
        artifact_paths=[world_1_path],
        source_commit=SOURCE_COMMIT,
        cuquantum_artifact_path=cuquantum_path,
    )

    single_card = report_payload["single_card_cuquantum"]
    assert single_card["status"] == "failed"
    assert single_card["passed"] is False
    assert single_card["observed_geomean_speedup"] == pytest.approx(
        cuquantum["summary"]["cuquantum_geomean_speedup"]
    )
    assert single_card["blocker"] == "single_card_cuquantum_target_not_met"
    assert (
        "single_card_cuquantum_target_not_met" in report_payload["scalability_blockers"]
    )
    assert (
        "single_card_cuquantum_comparison_not_integrated"
        not in report_payload["scalability_blockers"]
    )


def test_report_rejects_inconsistent_cuquantum_artifacts(tmp_path: Path):
    manifest = _manifest()
    world_1 = _synthetic_artifact(manifest, world_size=1)
    world_1_path = _write_artifact(tmp_path, "world_1.json", world_1)

    def write(name: str, payload: dict[str, Any]) -> Path:
        return _write_artifact(tmp_path, name, payload)

    wrong_revision = _synthetic_cuquantum_artifact(source_revision="0" * 40)
    with pytest.raises(ValueError, match="source revision"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path],
            source_commit=SOURCE_COMMIT,
            cuquantum_artifact_path=write("wrong_revision.json", wrong_revision),
        )

    tampered_speedup = _synthetic_cuquantum_artifact()
    tampered_speedup["results"][0]["speedup_vs_fastest_qualified_cuquantum"] += 0.5
    with pytest.raises(ValueError, match="inconsistent speedup"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path],
            source_commit=SOURCE_COMMIT,
            cuquantum_artifact_path=write("tampered_speedup.json", tampered_speedup),
        )

    incomplete = _synthetic_cuquantum_artifact()
    incomplete["results"][0]["timing_complete"] = False
    with pytest.raises(ValueError, match="incomplete timing"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path],
            source_commit=SOURCE_COMMIT,
            cuquantum_artifact_path=write("incomplete.json", incomplete),
        )

    not_single_device = _synthetic_cuquantum_artifact()
    not_single_device["world_size"] = 8
    with pytest.raises(ValueError, match="single-device"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path],
            source_commit=SOURCE_COMMIT,
            cuquantum_artifact_path=write("sharded.json", not_single_device),
        )

    claimed = _synthetic_cuquantum_artifact()
    claimed["summary"]["scalability_claim_allowed"] = True
    with pytest.raises(ValueError, match="scalability_claim_allowed"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path],
            source_commit=SOURCE_COMMIT,
            cuquantum_artifact_path=write("claimed.json", claimed),
        )


def test_report_records_transport_mode_per_world(tmp_path: Path):
    manifest = _manifest()
    world_1 = _synthetic_artifact(
        manifest,
        world_size=1,
        transport_mode="nccl",
    )
    world_8 = _synthetic_artifact(
        manifest,
        world_size=8,
        transport_mode="cuda-ipc",
    )
    paths = [
        _write_artifact(tmp_path, "world_1.json", world_1),
        _write_artifact(tmp_path, "world_8.json", world_8),
    ]

    report_payload = report.build_report(
        manifest_path=MANIFEST_PATH,
        artifact_paths=paths,
        source_commit=SOURCE_COMMIT,
    )

    assert report_payload["transport_mode"] == "mixed"
    assert report_payload["transport_modes_by_world"] == {
        "1": "nccl",
        "8": "cuda-ipc",
    }
    assert [row["transport_mode"] for row in report_payload["world_results"]] == [
        "nccl",
        "cuda-ipc",
    ]


def test_report_marks_below_target_strong_scaling_as_failed(tmp_path: Path):
    manifest = _manifest()
    world_1 = _synthetic_artifact(manifest, world_size=1, iteration_seconds=0.2)
    world_8_slow = _synthetic_artifact(manifest, world_size=8, iteration_seconds=0.05)
    world_8_fast = _synthetic_artifact(manifest, world_size=8, iteration_seconds=0.02)
    slow_paths = [
        _write_artifact(tmp_path, "slow_1.json", world_1),
        _write_artifact(tmp_path, "slow_8.json", world_8_slow),
    ]
    slow_report = report.build_report(
        manifest_path=MANIFEST_PATH,
        artifact_paths=slow_paths,
        source_commit=SOURCE_COMMIT,
    )
    slow_target = next(
        target
        for target in slow_report["strong_scaling_targets"]
        if target["world_size"] == 8
    )
    assert slow_target["status"] == "failed"
    assert slow_target["passed"] is False
    assert slow_target["measured_efficiency"] == pytest.approx(0.5, abs=1e-3)
    assert slow_target["blocker"] == ("strong_scaling_efficiency_below_target_world_8")
    assert (
        "strong_scaling_efficiency_below_target_world_8"
        in slow_report["scalability_blockers"]
    )

    fast_dir = tmp_path / "fast"
    fast_dir.mkdir()
    fast_paths = [
        _write_artifact(fast_dir, "fast_1.json", world_1),
        _write_artifact(fast_dir, "fast_8.json", world_8_fast),
    ]
    fast_report = report.build_report(
        manifest_path=MANIFEST_PATH,
        artifact_paths=fast_paths,
        source_commit=SOURCE_COMMIT,
    )
    fast_target = next(
        target
        for target in fast_report["strong_scaling_targets"]
        if target["world_size"] == 8
    )
    assert fast_target["status"] == "passed"
    assert fast_target["passed"] is True
    assert fast_target["blocker"] is None
    assert fast_report["certified_strong_scaling_world_sizes"] == [8]
    assert fast_report["all_strong_scaling_targets_passed"] is False
    assert fast_report["scalability_claim_allowed"] is False
    assert fast_report["release_gate_allowed"] is False


def test_report_rejects_missing_baseline_duplicates_and_invalid_artifacts(
    tmp_path: Path,
):
    manifest = _manifest()
    world_1 = _synthetic_artifact(manifest, world_size=1)
    world_2 = _synthetic_artifact(manifest, world_size=2)
    world_2_duplicate_file = _write_artifact(tmp_path, "world_2_again.json", world_2)
    world_2_path = _write_artifact(tmp_path, "world_2.json", world_2)
    world_1_path = _write_artifact(tmp_path, "world_1.json", world_1)

    with pytest.raises(ValueError, match="at least one scaling artifact"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[],
            source_commit=SOURCE_COMMIT,
        )
    with pytest.raises(ValueError, match="source commit"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path],
            source_commit="",
        )
    with pytest.raises(ValueError, match="world_size=1 artifact is required"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_2_path],
            source_commit=SOURCE_COMMIT,
        )
    with pytest.raises(ValueError, match="duplicate artifact path"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path, world_1_path],
            source_commit=SOURCE_COMMIT,
        )
    with pytest.raises(ValueError, match="duplicate world size 2"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[world_1_path, world_2_path, world_2_duplicate_file],
            source_commit=SOURCE_COMMIT,
        )

    tampered = copy.deepcopy(world_1)
    tampered["timing"]["median_seconds"] += 0.01
    tampered_path = _write_artifact(tmp_path, "tampered_1.json", tampered)
    with pytest.raises(ValueError, match="failed validation"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[tampered_path],
            source_commit=SOURCE_COMMIT,
        )

    with pytest.raises(FileNotFoundError):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[tmp_path / "missing.json"],
            source_commit=SOURCE_COMMIT,
        )


def test_report_rejects_nonfinite_artifacts_and_writes_cli_output(tmp_path: Path):
    manifest = _manifest()
    world_1 = _synthetic_artifact(manifest, world_size=1)
    world_1_path = _write_artifact(tmp_path, "world_1.json", world_1)

    poisoned = tmp_path / "poisoned.json"
    poisoned.write_text(
        world_1_path.read_text(encoding="utf-8").replace(
            '"median_seconds": ',
            '"median_seconds": NaN, "unused_median_seconds": ',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-finite JSON constant"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=[poisoned],
            source_commit=SOURCE_COMMIT,
        )

    output = tmp_path / "report.json"
    exit_code = report.main(
        [
            "--manifest",
            str(MANIFEST_PATH),
            "--input",
            str(world_1_path),
            "--output",
            str(output),
            "--source-commit",
            SOURCE_COMMIT,
        ]
    )
    assert exit_code == 0
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["source_commit"] == SOURCE_COMMIT
    assert written["scalability_claim_allowed"] is False
    assert written["release_gate_allowed"] is False
    assert not output.with_suffix(output.suffix + ".tmp").exists()


# ---------------------------------------------------------------------------
# Runner helper behavior
# ---------------------------------------------------------------------------


class _GatheredMPS:
    def __init__(self, tensors: tuple[torch.Tensor, ...]) -> None:
        self.tensors = tensors


class _FakeResult:
    def __init__(
        self, execution: dict[str, Any], tensors: tuple[torch.Tensor, ...]
    ) -> None:
        self._summary = {
            **execution,
            "forward_tensor_lifetime": {
                "layer_drain_count": execution["layer_drain_count"],
                "gate_matrix_materialization": execution["gate_matrix_materialization"],
                "layer_cache_empty_at_return": execution["layer_cache_empty_at_return"],
            },
        }
        self.tensors = tensors

    def summary(self) -> dict[str, Any]:
        return dict(self._summary)


def test_cpu_candidate_unbatches_rank_zero_and_rejects_unexpected_materialization(
    monkeypatch,
):
    manifest = _manifest()
    records = _synthetic_rank_records(manifest, world_size=1)
    execution = records[0]["execution"]
    tensors = (
        torch.randn(1, 1, 2, 2, dtype=torch.complex128),
        torch.randn(1, 2, 2, 1, dtype=torch.float64),
    )
    monkeypatch.setattr(
        runner,
        "gather_mps_for_validation",
        lambda result: _GatheredMPS(result.tensors),
    )
    result = _FakeResult(execution, tensors)
    candidate, summary = runner._cpu_candidate(result, rank=0)
    assert candidate is not None
    assert len(candidate) == 2
    assert candidate[0].shape == (1, 2, 2)
    assert candidate[1].shape == (2, 2, 1)
    assert all(tensor.dtype == torch.complex64 for tensor in candidate)
    assert all(tensor.device.type == "cpu" for tensor in candidate)
    assert all(tensor.is_contiguous() for tensor in candidate)
    assert summary["rank"] == 0
    assert summary["layer_cache_empty_at_return"] is True

    monkeypatch.setattr(runner, "gather_mps_for_validation", lambda result: None)
    candidate, summary = runner._cpu_candidate(result, rank=1)
    assert candidate is None
    assert summary["rank"] == 0

    monkeypatch.setattr(
        runner,
        "gather_mps_for_validation",
        lambda result: _GatheredMPS(result.tensors),
    )
    with pytest.raises(RuntimeError, match="a non-destination rank materialized"):
        runner._cpu_candidate(result, rank=1)

    monkeypatch.setattr(runner, "gather_mps_for_validation", lambda result: None)
    with pytest.raises(RuntimeError, match="rank 0 did not materialize"):
        runner._cpu_candidate(result, rank=0)

    bad_shape = (
        torch.zeros(1, 2, 2, dtype=torch.complex64),
        torch.zeros(1, 2, 2, 1, dtype=torch.complex64),
    )
    monkeypatch.setattr(
        runner,
        "gather_mps_for_validation",
        lambda result: _GatheredMPS(result.tensors),
    )
    bad_result = _FakeResult(execution, bad_shape)
    with pytest.raises(RuntimeError, match=r"shape \[1, left, 2, right\]"):
        runner._cpu_candidate(bad_result, rank=0)


def test_clean_mps_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_AUTO", "1")
    monkeypatch.setenv("FQ_MPS_SVD_DRIVER", "gesvd")
    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    monkeypatch.setenv("UNRELATED_ENVIRONMENT", "preserved")
    assert runner.parse_args([]).mps_switches == "pinned"
    args = runner.parse_args(["--mps-switches", "clean"])
    assert runner.configure_measured_environment(args.mps_switches) == {}
    assert os.environ["UNRELATED_ENVIRONMENT"] == "preserved"


def test_clean_requires_explicit_uniform_rank_evidence() -> None:
    manifest = _manifest()
    payload = _synthetic_artifact(manifest, world_size=2, switch_profile="clean")
    assert payload["validation_blockers"] == []
    assert "switch_profile_mismatch" in _blockers(payload, manifest)
    runtime = payload["rank_records"][1]["runtime"]
    del runtime["switch_profile"]
    assert "rank_switch_profile_mismatch" in runner.validate_payload(
        payload, manifest, switch_profile="clean"
    )
    runtime["switch_profile"] = "clean"
    runtime["mps_environment"]["FQ_TRITON_MPS_QR_RECOVERY"] = "1"
    assert "invalid_rank_mps_environment" in runner.validate_payload(
        payload, manifest, switch_profile="clean"
    )


def test_scaling_report_rejects_mixed_switch_profiles(tmp_path: Path) -> None:
    manifest = _manifest()
    paths = [
        _write_artifact(
            tmp_path,
            f"{world}.json",
            _synthetic_artifact(manifest, world_size=world, switch_profile="clean"),
        )
        for world in (1, 2)
    ]
    result = report.build_report(
        manifest_path=MANIFEST_PATH,
        artifact_paths=paths,
        source_commit=SOURCE_COMMIT,
        switch_profile="clean",
    )
    assert result["switch_profile"] == "clean"
    assert result["mps_switches"] == {}
    legacy = _synthetic_artifact(manifest, world_size=1)
    del legacy["environment"]["switch_profile"]
    assert not _blockers(legacy, manifest)
    paths[0] = _write_artifact(tmp_path, "legacy.json", legacy)
    for profile in ("clean", "pinned"):
        with pytest.raises(ValueError, match="switch_profile_mismatch"):
            report.build_report(
                manifest_path=MANIFEST_PATH,
                artifact_paths=paths,
                source_commit=SOURCE_COMMIT,
                switch_profile=profile,
            )


@pytest.mark.parametrize("mixed_ranks", [True, False])
def test_report_requires_uniform_primary_driver(
    tmp_path: Path, mixed_ranks: bool
) -> None:
    manifest = _manifest()
    one = _synthetic_artifact(manifest, world_size=1)
    two = _synthetic_artifact(manifest, world_size=2)
    two["rank_records"][0]["runtime"]["svd_driver"] = "gesvd"
    if not mixed_ranks:
        two["rank_records"][1]["runtime"]["svd_driver"] = "gesvd"
    two["environment"]["svd_drivers"] = ["auto", "gesvd"] if mixed_ranks else ["gesvd"]
    paths = [
        _write_artifact(tmp_path, "one.json", one),
        _write_artifact(tmp_path, "two.json", two),
    ]
    with pytest.raises(ValueError, match="primary SVD driver"):
        report.build_report(
            manifest_path=MANIFEST_PATH,
            artifact_paths=paths,
            source_commit=SOURCE_COMMIT,
        )
