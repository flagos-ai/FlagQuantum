#!/usr/bin/env python3
"""Validate distributed MPS pure-forward correctness for 2 or 4 ranks.

The acceptance suite compares the rank-owned forward executor against:

* the single-device public ``run_mps`` path under the same bond/cutoff policy;
* the dense ``Circuit.state()`` reference for exact runs;
* canonicalization, truncation, error-budget, and fail-closed contracts.

This script is correctness-only. It deliberately does not record timings and
does not support performance or scalability claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.mps_forward_cuquantum import (  # noqa: E402
    GateSpec,
    _build_gate_specs,
    _build_symbolic_circuit,
    _relative_l2,
)
from flagquantum.core.ir.circuit import ensure_circuit_ir  # noqa: E402
from flagquantum.runtime.executors.mps.errors import (  # noqa: E402
    NonlocalMPSCompilationError,
)
from flagquantum.runtime.executors.mps.forward import (  # noqa: E402
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.runtime.executors.mps.transport import (  # noqa: E402
    mps_forward_transport_plan_cache_stats,
    mps_p2p_stats,
    reset_mps_p2p_stats,
)
from flagquantum.simulation.mps.entrypoints import run_mps  # noqa: E402


SCHEMA = "flagquantum.benchmark.mps_forward_distributed_correctness.v1"
EVIDENCE_CLASS = "local_non_release"
DTYPE = torch.complex64
BATCH_SIZE = 1
DEFAULT_DEPTH = 2
BASE_CASE_QUBITS = (2, 4, 6, 8)

TOLERANCES = {
    "distributed_vs_single_relative_l2": 5e-5,
    "exact_distributed_vs_dense_relative_l2": 5e-4,
    "exact_single_vs_dense_relative_l2": 5e-4,
    "state_norm_abs": 5e-4,
    "canonical_residual_abs": 5e-4,
    "discarded_weight_abs": 1e-4,
    "discarded_weight_rel": 1e-4,
    "summary_truncation_abs": 1e-12,
}

SOURCE_FILES = (
    "benchmarks/mps_forward_distributed_correctness.py",
    "benchmarks/mps_forward_cuquantum.py",
    "flagquantum/runtime/executors/mps/forward.py",
    "flagquantum/runtime/executors/mps/distribution.py",
    "flagquantum/runtime/executors/mps/canonicalization.py",
    "flagquantum/runtime/executors/mps/compiled_layers.py",
    "flagquantum/runtime/executors/mps/records.py",
    "flagquantum/runtime/executors/mps/state.py",
    "flagquantum/runtime/executors/mps/transport.py",
    "flagquantum/runtime/executors/mps/factorization.py",
    "flagquantum/simulation/mps/entrypoints.py",
    "flagquantum/simulation/mps/state.py",
    "flagquantum/simulation/mps/local.py",
    "flagquantum/simulation/mps/factorization.py",
    "flagquantum/simulation/mps/models.py",
    "flagquantum/simulation/mps/rank_local.py",
)

ENVIRONMENT_KEYS = (
    "FQ_MPS_SPATIAL_BUCKET",
    "FQ_MPS_ONE_SITE_ABSORB",
    "FQ_MPS_FIXED_RANK_QR",
    "FQ_TRITON_MPS_TWO_SITE",
    "FQ_TRITON_MPS_ONE_SITE",
)

SINGLE_REFERENCE_ENVIRONMENT = {
    "FQ_MPS_SPATIAL_BUCKET": "0",
    "FQ_MPS_ONE_SITE_ABSORB": "0",
}


@dataclass(frozen=True)
class CaseSpec:
    name: str
    family: str
    n_qubits: int
    depth: int = DEFAULT_DEPTH
    custom_gates: tuple[GateSpec, ...] = ()
    max_bond: int | None = None
    cutoff: float = 0.0
    rebalance_threshold: float = float("inf")
    rebalance_interval: int = 1
    compile_site_kernels: bool = False
    global_error_budget: float | None = None
    error_budget_policy: str = "enforce"
    truncation_gradient_policy: str = "unsupported"
    expected_error_type: str | None = None
    expected_error_substring: str | None = None
    require_positive_truncation: bool = False
    require_rebalance_migration: bool = False
    require_boundary_gate: bool = True
    expected_budget_satisfied: bool | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def rejects(self) -> bool:
        return self.expected_error_type is not None

    @property
    def exact(self) -> bool:
        return self.max_bond is None and self.cutoff == 0.0

    def parameters(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "n_qubits": self.n_qubits,
            "depth": self.depth,
            "custom_gates": [
                {
                    "name": gate.name,
                    "wires": list(gate.wires),
                    "theta": gate.theta,
                }
                for gate in self.custom_gates
            ],
            "max_bond": self.max_bond,
            "cutoff": self.cutoff,
            "rebalance_threshold": (
                "inf"
                if math.isinf(self.rebalance_threshold)
                else self.rebalance_threshold
            ),
            "rebalance_interval": self.rebalance_interval,
            "compile_site_kernels": self.compile_site_kernels,
            "global_error_budget": self.global_error_budget,
            "error_budget_policy": self.error_budget_policy,
            "truncation_gradient_policy": self.truncation_gradient_policy,
            "expected_error_type": self.expected_error_type,
            "expected_error_substring": self.expected_error_substring,
            "require_positive_truncation": self.require_positive_truncation,
            "require_rebalance_migration": self.require_rebalance_migration,
            "require_boundary_gate": self.require_boundary_gate,
            "expected_budget_satisfied": self.expected_budget_satisfied,
            "tags": list(self.tags),
        }


def _reverse_cx_gates(n_qubits: int) -> list[GateSpec]:
    pairs: list[tuple[int, int]] = []
    candidates = (
        (1, 0),
        (n_qubits - 1, n_qubits - 2),
        (n_qubits // 2, n_qubits // 2 - 1),
    )
    for left, right in candidates:
        if left == right or (left, right) in pairs:
            continue
        pairs.append((left, right))
    return [GateSpec("cx", pair) for pair in pairs]


def _case_gates(spec: CaseSpec) -> list[GateSpec]:
    if spec.custom_gates:
        return list(spec.custom_gates)
    gates = _build_gate_specs(
        spec.n_qubits,
        spec.depth,
        family=spec.family,
    )
    gates.extend(_reverse_cx_gates(spec.n_qubits))
    return gates


def _build_case_circuit(spec: CaseSpec, device: torch.device) -> Any:
    return _build_symbolic_circuit(
        spec.n_qubits,
        _case_gates(spec),
        device=device,
    )


def _boundary_gate_participation_by_rank(
    circuit: Any,
    ownership: tuple[tuple[int, ...], ...],
) -> dict[int, int]:
    """Count boundary gates that exchange payload with each participating rank."""

    ir = ensure_circuit_ir(circuit)
    wire_owner = {
        int(wire): rank
        for rank, shard in enumerate(ownership)
        for wire in shard
    }
    counts = {rank: 0 for rank in range(len(ownership))}
    for instruction in ir.instructions:
        wires = tuple(int(wire) for wire in instruction.wires)
        if len(wires) != 2:
            continue
        owners = {wire_owner[wire] for wire in wires}
        if len(owners) != 2:
            continue
        for rank in owners:
            counts[rank] += 1
    return counts


def _base_cases(expected_world_size: int = 2) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for family in ("mixed", "tfim"):
        for n_qubits in BASE_CASE_QUBITS:
            if n_qubits < expected_world_size:
                continue
            cases.extend(
                (
                    CaseSpec(
                        name=f"{family}_n{n_qubits}_exact_eager_no_rebalance",
                        family=family,
                        n_qubits=n_qubits,
                        rebalance_threshold=float("inf"),
                        tags=("exact", "eager", "reverse_wire_coverage"),
                    ),
                    CaseSpec(
                        name=f"{family}_n{n_qubits}_bond2_eager_no_rebalance",
                        family=family,
                        n_qubits=n_qubits,
                        max_bond=2,
                        rebalance_threshold=float("inf"),
                        tags=("bounded_bond", "eager", "reverse_wire_coverage"),
                    ),
                    CaseSpec(
                        name=f"{family}_n{n_qubits}_exact_eager_rebalance",
                        family=family,
                        n_qubits=n_qubits,
                        rebalance_threshold=1.5,
                        rebalance_interval=1,
                        tags=("exact", "eager", "rebalance_path"),
                    ),
                    CaseSpec(
                        name=f"{family}_n{n_qubits}_bond2_eager_rebalance",
                        family=family,
                        n_qubits=n_qubits,
                        max_bond=2,
                        rebalance_threshold=1.5,
                        rebalance_interval=1,
                        tags=("bounded_bond", "eager", "rebalance_path"),
                    ),
                )
            )
            if family == "tfim":
                cases.append(
                    CaseSpec(
                        name=f"tfim_n{n_qubits}_exact_compiled_no_rebalance",
                        family=family,
                        n_qubits=n_qubits,
                        rebalance_threshold=float("inf"),
                        compile_site_kernels=True,
                        tags=("exact", "compiled_site_layers"),
                    )
                )
    return cases


def _build_case_matrix(
    expected_world_size: int = 2,
) -> tuple[CaseSpec, ...]:
    cases = _base_cases(expected_world_size)

    if expected_world_size == 2:
        rebalance_gates = tuple(
            [
                GateSpec("ry", (qubit,), 0.31 + 0.07 * qubit)
                for qubit in range(4)
            ]
            + [
                GateSpec("rxx", (qubit, qubit + 1), 0.41 + 0.09 * qubit)
                for qubit in range(3)
            ]
            + _reverse_cx_gates(8)
        )
    else:
        # The 4-rank layout keeps a stable middle-block imbalance across three
        # confirmation checks, then crosses the migrated boundary at 2|3.
        rebalance_gates = tuple(
            [
                GateSpec("ry", (qubit,), 0.31 + 0.07 * qubit)
                for qubit in range(8)
            ]
            + [
                GateSpec("rxx", (2, 3), 0.41),
                GateSpec("rxx", (3, 4), 0.43),
                GateSpec("rxx", (4, 5), 0.47),
                GateSpec("rxx", (5, 6), 0.51),
                GateSpec("rxx", (2, 3), 0.53),
                GateSpec("rxx", (2, 3), 0.59),
                GateSpec("rxx", (2, 3), 0.61),
            ]
        )
    cases.append(
        CaseSpec(
            name="rebalance_migration_n8_exact",
            family="custom",
            n_qubits=8,
            depth=1,
            custom_gates=rebalance_gates,
            rebalance_threshold=1.5,
            rebalance_interval=1,
            require_rebalance_migration=True,
            require_boundary_gate=False,
            tags=("exact", "rebalance_migration"),
        )
    )
    cases.append(
        CaseSpec(
            name="mixed_n4_bond1_report_only_budget_zero",
            family="mixed",
            n_qubits=4,
            depth=1,
            max_bond=1,
            rebalance_threshold=float("inf"),
            global_error_budget=0.0,
            error_budget_policy="report_only",
            require_positive_truncation=True,
            expected_budget_satisfied=False,
            tags=("bounded_bond", "error_budget_report_only"),
        )
    )

    cases.extend(
        (
            CaseSpec(
                name="reject_nonadjacent_cx",
                family="custom",
                n_qubits=4,
                depth=1,
                custom_gates=(GateSpec("cx", (0, 2)),),
                rebalance_threshold=float("inf"),
                expected_error_type=NonlocalMPSCompilationError.__name__,
                expected_error_substring="not one-site or adjacent two-site",
                tags=("fail_closed", "nonadjacent_gate"),
            ),
            CaseSpec(
                name="reject_exact_gradient_after_truncation",
                family="custom",
                n_qubits=4,
                depth=1,
                custom_gates=(
                    GateSpec("ry", (1,), 0.9),
                    GateSpec("cx", (1, 2)),
                ),
                max_bond=1,
                rebalance_threshold=float("inf"),
                truncation_gradient_policy="exact",
                expected_error_type="RuntimeError",
                expected_error_substring=(
                    "exact truncation-gradient policy cannot describe a "
                    "truncated forward"
                ),
                tags=("fail_closed", "truncation_gradient_policy"),
            ),
            CaseSpec(
                name="reject_zero_error_budget_enforce",
                family="custom",
                n_qubits=4,
                depth=1,
                custom_gates=(
                    GateSpec("ry", (1,), 0.9),
                    GateSpec("cx", (1, 2)),
                ),
                max_bond=1,
                rebalance_threshold=float("inf"),
                global_error_budget=0.0,
                error_budget_policy="enforce",
                expected_error_type="RuntimeError",
                expected_error_substring=(
                    "distributed MPS truncation error exceeded "
                    "global_error_budget"
                ),
                tags=("fail_closed", "global_error_budget"),
            ),
            CaseSpec(
                name="reject_compiled_with_finite_rebalance",
                family="tfim",
                n_qubits=4,
                depth=1,
                rebalance_threshold=1.5,
                compile_site_kernels=True,
                expected_error_type="ValueError",
                expected_error_substring=(
                    "compiled site buckets require rebalance_threshold=inf"
                ),
                tags=("fail_closed", "compiled_site_layers"),
            ),
        )
    )
    return tuple(cases)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_hashes() -> dict[str, str]:
    return {
        relative: _sha256(ROOT / relative)
        for relative in SOURCE_FILES
    }


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.splitlines()
        return {
            "commit": commit,
            "dirty": bool(status),
            "status_entries": status,
        }
    except (OSError, subprocess.SubprocessError):
        return {
            "commit": None,
            "dirty": None,
            "status_entries": None,
        }


def _runtime_versions() -> dict[str, Any]:
    triton_version = None
    try:
        import triton

        triton_version = getattr(triton, "__version__", None)
    except ImportError:
        pass
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton_version,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite float in evidence: {value!r}")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported evidence value type: {type(value).__name__}")


def _device_record(device: torch.device, rank: int, local_rank: int) -> dict[str, Any]:
    record: dict[str, Any] = {
        "rank": rank,
        "local_rank": local_rank,
        "device": str(device),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        record.update(
            {
                "name": torch.cuda.get_device_name(device),
                "compute_capability": list(
                    torch.cuda.get_device_capability(device)
                ),
                "total_memory_bytes": int(properties.total_memory),
                "multi_processor_count": int(properties.multi_processor_count),
            }
        )
    else:
        record.update(
            {
                "name": platform.processor() or "cpu",
                "compute_capability": None,
                "total_memory_bytes": None,
                "multi_processor_count": None,
            }
        )
    return record


def _all_gather_json_object(value: Any) -> list[Any]:
    gathered: list[Any] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, value)
    return gathered


@contextmanager
def _pinned_single_reference_environment() -> Iterator[None]:
    previous = {
        name: os.environ.get(name) for name in SINGLE_REFERENCE_ENVIRONMENT
    }
    os.environ.update(SINGLE_REFERENCE_ENVIRONMENT)
    try:
        yield
    finally:
        for name, old_value in previous.items():
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


def _truncation_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    weights = [float(record["discarded_weight"]) for record in records]
    methods = Counter(str(record.get("method", "unknown")) for record in records)
    return {
        "record_count": len(records),
        "positive_count": sum(weight > 0.0 for weight in weights),
        "total_discarded_weight": float(sum(weights)),
        "finite": all(math.isfinite(weight) for weight in weights),
        "methods": dict(sorted(methods.items())),
    }


def _single_truncation_stats(state: Any) -> dict[str, Any]:
    records = list(state.truncation_records)
    weights = [float(record.discarded_weight) for record in records]
    methods = Counter(str(record.source) for record in records)
    return {
        "record_count": len(records),
        "positive_count": sum(weight > 0.0 for weight in weights),
        "total_discarded_weight": float(sum(weights)),
        "finite": all(math.isfinite(weight) for weight in weights),
        "sources": dict(sorted(methods.items())),
    }


def _validate_reject_case(
    spec: CaseSpec,
    rank_results: list[dict[str, Any]],
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    assert spec.expected_error_type is not None
    assert spec.expected_error_substring is not None
    for result in rank_results:
        rank = int(result["rank"])
        if result.get("ok"):
            failures.append(f"rank {rank}: expected failure, but execution succeeded")
            continue
        actual_type = result.get("error_type")
        actual_message = str(result.get("error_message", ""))
        if actual_type != spec.expected_error_type:
            failures.append(
                f"rank {rank}: expected {spec.expected_error_type}, "
                f"got {actual_type}"
            )
        if spec.expected_error_substring not in actual_message:
            failures.append(
                f"rank {rank}: error message does not contain expected text"
            )
    comparisons = {
        "expected_outcome": "error",
        "expected_error_type": spec.expected_error_type,
        "expected_error_substring": spec.expected_error_substring,
        "all_ranks_raised_expected_error": not failures,
    }
    return failures, comparisons


def _validate_success_case(
    spec: CaseSpec,
    *,
    circuit: Any,
    gathered: Any,
    rank_results: list[dict[str, Any]],
    expected_backend: str,
    device: torch.device,
) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    rank_summaries = [result["result_summary"] for result in rank_results]
    summary = rank_summaries[0]
    world_size = len(rank_results)
    summary_rebalance_checks = int(
        summary.get("rebalance_check_count", -1)
    )

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    check(
        summary_rebalance_checks >= 0,
        "missing or negative rank-0 rebalance check count",
    )
    if math.isinf(float(spec.rebalance_threshold)):
        check(
            summary_rebalance_checks == 0,
            "infinite rebalance threshold must skip footprint checks",
        )

    expected_initial_ownership = tuple(
        tuple(
            range(
                rank * spec.n_qubits // world_size,
                (rank + 1) * spec.n_qubits // world_size,
            )
        )
        for rank in range(world_size)
    )
    boundary_participation = _boundary_gate_participation_by_rank(
        circuit,
        expected_initial_ownership,
    )

    for rank_result, rank_summary in zip(
        rank_results, rank_summaries, strict=True
    ):
        rank = int(rank_result["rank"])
        check(rank_summary["rank"] == rank, f"rank {rank}: summary rank mismatch")
        check(
            rank_summary["world_size"] == world_size,
            f"rank {rank}: unexpected world size",
        )
        check(
            rank_summary["executor"]
            == "pytorch_native_rank_owned_mps_forward_v1",
            f"rank {rank}: unexpected executor",
        )
        check(
            rank_summary["distribution_semantics"] == "sharded_across_ranks",
            f"rank {rank}: expected sharded execution",
        )
        check(
            rank_summary["backend"] == expected_backend,
            f"rank {rank}: backend mismatch",
        )
        check(
            rank_summary["full_mps_reconstruction_count"] == 0,
            f"rank {rank}: production path materialized a full MPS",
        )
        check(
            rank_summary["full_state_materialization"] is False,
            f"rank {rank}: production path materialized a full state",
        )
        check(
            rank_summary["scalability_claim_allowed"] is False,
            f"rank {rank}: scalability claim must stay disabled",
        )
        rank_rebalance_checks = int(
            rank_summary.get("rebalance_check_count", -1)
        )
        check(
            rank_rebalance_checks >= 0,
            f"rank {rank}: missing or negative rebalance check count",
        )
        check(
            rank_rebalance_checks == summary_rebalance_checks,
            (
                f"rank {rank}: rebalance check count differs from rank 0: "
                f"{rank_rebalance_checks} vs {summary_rebalance_checks}"
            ),
        )
        check(
            rank_summary["forward_tensor_lifetime"]["layer_cache_empty_at_return"]
            is True,
            f"rank {rank}: compiled layer cache was not drained",
        )
        if spec.compile_site_kernels:
            check(
                int(rank_summary["forward_tensor_lifetime"]["layer_drain_count"])
                > 0,
                f"rank {rank}: compiled case drained no layers",
            )
        if spec.require_boundary_gate:
            check(
                int(rank_summary["boundary_gate_count"]) > 0,
                f"rank {rank}: no rank-boundary gate executed",
            )
        history = tuple(
            tuple(tuple(int(wire) for wire in shard) for shard in ownership)
            for ownership in rank_summary["partition_history"]
        )
        check(
            bool(history) and history[0] == expected_initial_ownership,
            f"rank {rank}: initial ownership mismatch",
        )
        check(
            bool(history)
            and tuple(
                wire for shard in history[-1] for wire in shard
            )
            == tuple(range(spec.n_qubits)),
            f"rank {rank}: final ownership does not cover the chain",
        )
        check(
            tuple(rank_summary["bond_dimensions"])
            == tuple(summary["bond_dimensions"]),
            f"rank {rank}: bond dimensions differ from rank 0",
        )
        check(
            tuple(rank_summary["state_norms"])
            == tuple(summary["state_norms"]),
            f"rank {rank}: canonical norms differ from rank 0",
        )
        check(
            float(rank_summary["truncation_error"])
            == float(summary["truncation_error"]),
            f"rank {rank}: truncation totals differ from rank 0",
        )
        check(
            history == tuple(
                tuple(
                    tuple(int(wire) for wire in shard)
                    for shard in ownership
                )
                for ownership in summary["partition_history"]
            ),
            f"rank {rank}: partition history differs from rank 0",
        )
        cold_summary = rank_result.get("cold_result_summary")
        hot_summary = rank_result.get("hot_result_summary")
        cold_p2p = rank_result.get("cold_mps_p2p_stats")
        hot_p2p = rank_result.get("hot_mps_p2p_stats")
        cold_plan_cache = rank_result.get("cold_transport_plan_cache")
        hot_plan_cache = rank_result.get("hot_transport_plan_cache")
        cold_hot_fields_present = all(
            isinstance(value, dict)
            for value in (
                cold_summary,
                hot_summary,
                cold_p2p,
                hot_p2p,
                cold_plan_cache,
                hot_plan_cache,
            )
        )
        check(
            cold_hot_fields_present,
            f"rank {rank}: missing cold/hot transport-plan diagnostics",
        )
        if not cold_hot_fields_present:
            continue
        assert cold_summary is not None
        assert hot_summary is not None
        assert cold_p2p is not None
        assert hot_p2p is not None
        assert cold_plan_cache is not None
        assert hot_plan_cache is not None
        cold_rebalances = int(cold_summary["rebalance_count"])
        hot_rebalances = int(hot_summary["rebalance_count"])
        cold_rebalance_checks = int(
            cold_summary.get("rebalance_check_count", -1)
        )
        hot_rebalance_checks = int(
            hot_summary.get("rebalance_check_count", -1)
        )
        boundary_count = int(rank_summary["boundary_gate_count"])
        check(
            cold_rebalances == hot_rebalances,
            (
                f"rank {rank}: cold/hot rebalance counts differ: "
                f"{cold_rebalances} vs {hot_rebalances}"
            ),
        )
        check(
            cold_rebalance_checks >= 0
            and cold_rebalance_checks == hot_rebalance_checks,
            (
                f"rank {rank}: cold/hot rebalance check counts differ: "
                f"{cold_rebalance_checks} vs {hot_rebalance_checks}"
            ),
        )
        if math.isinf(float(spec.rebalance_threshold)):
            check(
                cold_rebalance_checks == 0
                and hot_rebalance_checks == 0,
                (
                    f"rank {rank}: infinite threshold recorded footprint "
                    "checks"
                ),
            )
        check(
            int(cold_summary["boundary_gate_count"]) == boundary_count,
            f"rank {rank}: cold/hot boundary gate counts differ",
        )
        check(
            tuple(cold_summary["bond_dimensions"])
            == tuple(hot_summary["bond_dimensions"]),
            f"rank {rank}: cold/hot bond dimensions differ",
        )
        check(
            tuple(cold_summary["state_norms"])
            == tuple(hot_summary["state_norms"]),
            f"rank {rank}: cold/hot canonical norms differ",
        )
        if cold_rebalances == 0 and hot_rebalances == 0:
            check(
                cold_plan_cache["plan_count"] == 1,
                (
                    f"rank {rank}: cold run did not commit a transport plan "
                    f"(plan_count={cold_plan_cache['plan_count']})"
                ),
            )
            check(
                hot_plan_cache["plan_count"] == 1,
                (
                    f"rank {rank}: hot run lost the committed transport plan "
                    f"(plan_count={hot_plan_cache['plan_count']})"
                ),
            )
            check(
                cold_plan_cache["entry_count"] == boundary_count,
                (
                    f"rank {rank}: cold plan entry count "
                    f"{cold_plan_cache['entry_count']} != boundary count "
                    f"{boundary_count}"
                ),
            )
            check(
                hot_plan_cache["entry_count"] == boundary_count,
                (
                    f"rank {rank}: hot plan entry count "
                    f"{hot_plan_cache['entry_count']} != boundary count "
                    f"{boundary_count}"
                ),
            )
            check(
                cold_p2p["transport_plan_misses"] == boundary_count
                and cold_p2p["transport_plan_hits"] == 0,
                (
                    f"rank {rank}: cold run did not record one miss per "
                    "boundary"
                ),
            )
            check(
                cold_p2p["transport_plan_commits"] == 1,
                f"rank {rank}: cold run did not commit exactly one plan",
            )
            check(
                cold_p2p["payload_only_message_count"] == 0,
                f"rank {rank}: cold run unexpectedly used payload-only P2P",
            )
            check(
                hot_p2p["transport_plan_hits"] == boundary_count
                and hot_p2p["transport_plan_misses"] == 0,
                (
                    f"rank {rank}: hot run did not hit the plan once per "
                    "boundary"
                ),
            )
            check(
                hot_p2p["transport_plan_commits"] == 0,
                f"rank {rank}: hot run unexpectedly recommitted a plan",
            )
            expected_payload_only = 2 * boundary_participation.get(rank, 0)
            check(
                hot_p2p["payload_only_message_count"]
                == expected_payload_only,
                (
                    f"rank {rank}: hot run recorded "
                    f"{hot_p2p['payload_only_message_count']} payload-only "
                    f"P2P messages; expected {expected_payload_only} for its "
                    "boundary participation"
                ),
            )
        else:
            check(
                cold_plan_cache["plan_count"] == 0
                and hot_plan_cache["plan_count"] == 0,
                (
                    f"rank {rank}: rebalancing runs must not persist a "
                    "transport plan"
                ),
            )
            for label, p2p in (
                ("cold", cold_p2p),
                ("hot", hot_p2p),
            ):
                if int(p2p["transport_plan_hits"]) > 0:
                    check(
                        int(p2p["transport_plan_rejections"]) >= 1,
                        (
                            f"rank {rank}: {label} rebalancing run used a "
                            "cached transport plan without invalidating it"
                        ),
                    )
            check(
                cold_p2p["payload_only_message_count"] == 0
                and hot_p2p["payload_only_message_count"] == 0,
                (
                    f"rank {rank}: rebalancing runs unexpectedly used "
                    "payload-only P2P"
                ),
            )

    check(gathered is not None, "destination rank did not receive gathered MPS")
    if gathered is None:
        return failures, {"gathered_state_available": False}

    check(
        gathered.n_qubits == spec.n_qubits,
        "gathered MPS has the wrong qubit count",
    )
    check(gathered.bsz == BATCH_SIZE, "gathered MPS has the wrong batch size")
    check(gathered.dtype == DTYPE, "gathered MPS has the wrong dtype")

    with torch.no_grad():
        distributed_state = (
            gathered.to_statevector().detach().to(torch.complex128).reshape(1, -1)
        )
        single_truncation_gradient = (
            "projected_stop_subspace"
            if spec.truncation_gradient_policy == "approximate"
            else "refuse"
        )
        with _pinned_single_reference_environment():
            single_state = run_mps(
                circuit,
                device=device,
                dtype=DTYPE,
                max_bond=spec.max_bond,
                cutoff=spec.cutoff,
                fuse_single_qubit=False,
                truncated_gradient=single_truncation_gradient,
            )
        single_statevector = (
            single_state.to_statevector()
            .detach()
            .to(torch.complex128)
            .reshape(1, -1)
        )
        dense_state = (
            circuit.state().detach().to(torch.complex128).reshape(1, -1)
        )

    distributed_vs_single = float(
        _relative_l2(distributed_state, single_statevector)
    )
    distributed_vs_dense = float(_relative_l2(distributed_state, dense_state))
    single_vs_dense = float(_relative_l2(single_statevector, dense_state))

    check(
        all(
            bool(torch.isfinite(value).all().item())
            for value in (distributed_state, single_statevector, dense_state)
        ),
        "non-finite statevector encountered",
    )
    check(
        distributed_vs_single
        <= TOLERANCES["distributed_vs_single_relative_l2"],
        (
            "distributed vs single relative L2 "
            f"{distributed_vs_single:.3e} exceeds "
            f"{TOLERANCES['distributed_vs_single_relative_l2']:.3e}"
        ),
    )
    if spec.exact:
        check(
            distributed_vs_dense
            <= TOLERANCES["exact_distributed_vs_dense_relative_l2"],
            (
                "distributed vs dense relative L2 "
                f"{distributed_vs_dense:.3e} exceeds "
                f"{TOLERANCES['exact_distributed_vs_dense_relative_l2']:.3e}"
            ),
        )
        check(
            single_vs_dense
            <= TOLERANCES["exact_single_vs_dense_relative_l2"],
            (
                "single vs dense relative L2 "
                f"{single_vs_dense:.3e} exceeds "
                f"{TOLERANCES['exact_single_vs_dense_relative_l2']:.3e}"
            ),
        )

    distributed_dims = tuple(int(value) for value in summary["bond_dimensions"])
    gathered_dims = tuple(int(value) for value in gathered.bond_dims)
    single_dims = tuple(int(value) for value in single_state.bond_dims)
    check(
        distributed_dims == gathered_dims,
        "summary bond dimensions differ from gathered MPS",
    )
    check(
        distributed_dims == single_dims,
        (
            f"distributed bond dimensions {distributed_dims} differ from "
            f"single reference {single_dims}"
        ),
    )

    summary_norms = [float(value) for value in summary["state_norms"]]
    gathered_norm = float(
        gathered.state_norm().detach().to(torch.float64).reshape(-1)[0].cpu()
    )
    single_norm = float(
        single_state.state_norm().detach().to(torch.float64).reshape(-1)[0].cpu()
    )
    dense_norm = float(
        torch.linalg.vector_norm(dense_state).detach().cpu()
    )
    check(len(summary_norms) == BATCH_SIZE, "unexpected canonical norm count")
    if summary_norms:
        check(
            abs(summary_norms[0] - gathered_norm)
            <= TOLERANCES["state_norm_abs"],
            "summary canonical norm differs from gathered MPS norm",
        )
    check(
        abs(gathered_norm - single_norm) <= TOLERANCES["state_norm_abs"],
        "distributed and single-reference state norms differ",
    )
    if spec.exact:
        check(
            abs(gathered_norm - dense_norm) <= TOLERANCES["state_norm_abs"],
            "distributed and dense state norms differ",
        )

    center = int(summary["orthogonality_center"])
    summary_residual = float(summary["mixed_canonical_residual"])
    gathered_residual = float(gathered.mixed_canonical_residual(center=center))
    check(
        center == spec.n_qubits - 1,
        f"canonical center {center} is not the default {spec.n_qubits - 1}",
    )
    check(
        summary_residual <= TOLERANCES["canonical_residual_abs"],
        f"summary canonical residual {summary_residual:.3e} exceeds tolerance",
    )
    check(
        gathered_residual <= TOLERANCES["canonical_residual_abs"],
        f"gathered canonical residual {gathered_residual:.3e} exceeds tolerance",
    )
    check(
        abs(summary_residual - gathered_residual)
        <= TOLERANCES["canonical_residual_abs"],
        "summary and gathered canonical residuals differ",
    )

    distributed_truncation = _truncation_stats(
        list(summary["truncation_records"])
    )
    single_truncation = _single_truncation_stats(single_state)
    check(
        distributed_truncation["finite"],
        "distributed truncation metadata contains non-finite values",
    )
    check(
        single_truncation["finite"],
        "single-reference truncation metadata contains non-finite values",
    )
    check(
        distributed_truncation["positive_count"]
        == single_truncation["positive_count"],
        (
            "positive truncation counts differ: "
            f"distributed={distributed_truncation['positive_count']} "
            f"single={single_truncation['positive_count']}"
        ),
    )
    discarded_delta = abs(
        distributed_truncation["total_discarded_weight"]
        - single_truncation["total_discarded_weight"]
    )
    discarded_scale = max(
        1.0,
        abs(distributed_truncation["total_discarded_weight"]),
        abs(single_truncation["total_discarded_weight"]),
    )
    discarded_limit = max(
        TOLERANCES["discarded_weight_abs"],
        TOLERANCES["discarded_weight_rel"] * discarded_scale,
    )
    check(
        discarded_delta <= discarded_limit,
        (
            f"total discarded weight differs by {discarded_delta:.3e}, "
            f"limit {discarded_limit:.3e}"
        ),
    )
    summary_error_delta = abs(
        distributed_truncation["total_discarded_weight"]
        - float(summary["truncation_error"])
    )
    check(
        summary_error_delta <= TOLERANCES["summary_truncation_abs"],
        "truncation records do not sum to summary truncation_error",
    )
    if spec.exact:
        check(
            distributed_truncation["positive_count"] == 0
            and single_truncation["positive_count"] == 0,
            "exact policy produced positive truncation",
        )
        check(
            distributed_truncation["total_discarded_weight"] == 0.0
            and single_truncation["total_discarded_weight"] == 0.0,
            "exact policy reported non-zero discarded weight",
        )
    if spec.require_positive_truncation:
        check(
            distributed_truncation["positive_count"] > 0,
            "case required truncation but discarded no positive weight",
        )

    if spec.expected_budget_satisfied is None:
        check(
            summary["global_error_budget"] is None,
            "unexpected global error budget in unrestricted case",
        )
        check(
            summary["error_budget_satisfied"] is None,
            "unexpected error-budget decision in unrestricted case",
        )
    else:
        check(
            summary["error_budget_satisfied"]
            is spec.expected_budget_satisfied,
            "error-budget report status mismatch",
        )
    check(
        int(summary["rebalance_count"]) >= 0,
        "negative rebalance count",
    )
    if spec.require_rebalance_migration:
        check(
            int(summary["rebalance_count"]) > 0,
            "case required migration but rebalance_count stayed zero",
        )
        check(
            len(summary["partition_history"]) > 1,
            "case required migration but partition history stayed unchanged",
        )

    comparisons = {
        "distributed_vs_single_relative_l2": distributed_vs_single,
        "distributed_vs_dense_relative_l2": distributed_vs_dense,
        "single_vs_dense_relative_l2": single_vs_dense,
        "distributed_vs_dense_is_gating": spec.exact,
        "distributed_bond_dimensions": list(distributed_dims),
        "gathered_bond_dimensions": list(gathered_dims),
        "single_bond_dimensions": list(single_dims),
        "distributed_state_vector_shape": list(distributed_state.shape),
        "summary_state_norms": summary_norms,
        "gathered_state_norm": gathered_norm,
        "single_state_norm": single_norm,
        "dense_state_norm": dense_norm,
        "canonical_center": center,
        "summary_canonical_residual": summary_residual,
        "gathered_canonical_residual": gathered_residual,
        "distributed_truncation": distributed_truncation,
        "single_truncation": single_truncation,
        "single_reference_execution": {
            "fuse_single_qubit": False,
            "environment": dict(SINGLE_REFERENCE_ENVIRONMENT),
        },
        "truncation_gradient_metadata": summary[
            "truncation_gradient_metadata"
        ],
        "error_budget_satisfied": summary["error_budget_satisfied"],
        "rebalance_check_count": summary_rebalance_checks,
        "rebalance_count": summary["rebalance_count"],
        "rebalance_policy": summary.get("rebalance_policy"),
        "partition_history": summary["partition_history"],
        "forward_transport_plan": {
            "cold_plan_cache_by_rank": [
                result.get("cold_transport_plan_cache")
                for result in rank_results
            ],
            "cold_payload_only_messages_by_rank": [
                int(
                    result.get("cold_mps_p2p_stats", {}).get(
                        "payload_only_message_count", 0
                    )
                )
                for result in rank_results
            ],
            "cold_rebalance_count_by_rank": [
                int(
                    result.get("cold_result_summary", {}).get(
                        "rebalance_count", 0
                    )
                )
                for result in rank_results
            ],
            "cold_rebalance_check_count_by_rank": [
                int(
                    result.get("cold_result_summary", {}).get(
                        "rebalance_check_count", 0
                    )
                )
                for result in rank_results
            ],
            "hot_plan_cache_by_rank": [
                result.get("hot_transport_plan_cache")
                for result in rank_results
            ],
            "hot_payload_only_messages_by_rank": [
                int(
                    result.get("hot_mps_p2p_stats", {}).get(
                        "payload_only_message_count", 0
                    )
                )
                for result in rank_results
            ],
            "hot_rebalance_count_by_rank": [
                int(
                    result.get("hot_result_summary", {}).get(
                        "rebalance_count", 0
                    )
                )
                for result in rank_results
            ],
            "hot_rebalance_check_count_by_rank": [
                int(
                    result.get("hot_result_summary", {}).get(
                        "rebalance_check_count", 0
                    )
                )
                for result in rank_results
            ],
            "hot_transport_plan_hits_by_rank": [
                int(
                    result.get("hot_mps_p2p_stats", {}).get(
                        "transport_plan_hits", 0
                    )
                )
                for result in rank_results
            ],
        },
    }
    return failures, comparisons


def _run_case(
    spec: CaseSpec,
    *,
    device: torch.device,
    rank: int,
    backend: str,
) -> dict[str, Any]:
    circuit = None
    result = None
    local_result: dict[str, Any]
    try:
        circuit = _build_case_circuit(spec, device)
        with torch.no_grad():
            reset_mps_p2p_stats()
            result = execute_torch_distributed_mps_forward(
                circuit,
                device=device,
                dtype=DTYPE,
                max_bond=spec.max_bond,
                cutoff=spec.cutoff,
                rebalance_threshold=spec.rebalance_threshold,
                rebalance_interval=spec.rebalance_interval,
                global_error_budget=spec.global_error_budget,
                error_budget_policy=spec.error_budget_policy,
                truncation_gradient_policy=spec.truncation_gradient_policy,
                compile_site_kernels=spec.compile_site_kernels,
            )
            cold_summary = result.summary()
            cold_p2p = mps_p2p_stats()
            cold_transport_plan_cache = (
                mps_forward_transport_plan_cache_stats(
                    getattr(circuit, "_backend_programs", None)
                )
            )
            if not spec.rejects:
                # The second run must reuse the transport plan committed by
                # the cold run, and its gathered state is the validation target.
                del result
                reset_mps_p2p_stats()
                result = execute_torch_distributed_mps_forward(
                    circuit,
                    device=device,
                    dtype=DTYPE,
                    max_bond=spec.max_bond,
                    cutoff=spec.cutoff,
                    rebalance_threshold=spec.rebalance_threshold,
                    rebalance_interval=spec.rebalance_interval,
                    global_error_budget=spec.global_error_budget,
                    error_budget_policy=spec.error_budget_policy,
                    truncation_gradient_policy=spec.truncation_gradient_policy,
                    compile_site_kernels=spec.compile_site_kernels,
                )
                hot_summary = result.summary()
                hot_p2p = mps_p2p_stats()
                hot_transport_plan_cache = (
                    mps_forward_transport_plan_cache_stats(
                        getattr(circuit, "_backend_programs", None)
                    )
                )
        local_result = {
            "rank": rank,
            "ok": True,
            "result_summary": result.summary(),
            **(
                {}
                if spec.rejects
                else {
                    "cold_result_summary": cold_summary,
                    "hot_result_summary": hot_summary,
                    "cold_mps_p2p_stats": cold_p2p,
                    "hot_mps_p2p_stats": hot_p2p,
                    "cold_transport_plan_cache": cold_transport_plan_cache,
                    "hot_transport_plan_cache": hot_transport_plan_cache,
                }
            ),
            "owned_wires": sorted(result.shard_state.local_tensors),
            "local_dtypes": sorted(
                {
                    str(tensor.dtype)
                    for tensor in result.shard_state.local_tensors.values()
                }
            ),
        }
    except Exception as error:
        local_result = {
            "rank": rank,
            "ok": False,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }

    rank_results = _all_gather_json_object(local_result)
    if spec.rejects:
        failures, comparisons = _validate_reject_case(spec, rank_results)
        return {
            "name": spec.name,
            "parameters": spec.parameters(),
            "expected": {
                "outcome": "error",
                "error_type": spec.expected_error_type,
                "error_substring": spec.expected_error_substring,
            },
            "passed": not failures,
            "failures": failures,
            "comparisons": comparisons,
            "rank_results": rank_results,
        }

    all_ok = all(bool(item["ok"]) for item in rank_results)
    if not all_ok:
        failures = [
            (
                f"rank {item['rank']}: {item.get('error_type')}: "
                f"{item.get('error_message')}"
            )
            for item in rank_results
            if not item["ok"]
        ]
        return {
            "name": spec.name,
            "parameters": spec.parameters(),
            "expected": {"outcome": "success"},
            "passed": False,
            "failures": failures,
            "comparisons": {"execution_complete_on_all_ranks": False},
            "rank_results": rank_results,
        }

    gather_preconditions = [
        {
            "rank": item["rank"],
            "owns_site": bool(item["owned_wires"]),
            "local_dtypes": item["local_dtypes"],
        }
        for item in rank_results
    ]
    gather_preconditions_ok = all(
        item["owns_site"] for item in gather_preconditions
    )
    if gather_preconditions_ok:
        # Every rank enters the validation gather together only after the
        # per-rank status table proves that every shard is non-empty.
        gathered = gather_mps_for_validation(result, destination_rank=0)
    else:
        gathered = None

    if rank == 0:
        try:
            if not gather_preconditions_ok:
                failures = ["at least one rank owns no MPS site"]
                comparisons = {
                    "gather_preconditions": gather_preconditions,
                    "gathered_state_available": False,
                }
            else:
                assert circuit is not None
                failures, comparisons = _validate_success_case(
                    spec,
                    circuit=circuit,
                    gathered=gathered,
                    rank_results=rank_results,
                    expected_backend=backend,
                    device=device,
                )
                comparisons["gather_preconditions"] = gather_preconditions
        except Exception as error:
            failures = [
                f"validation raised {type(error).__name__}: {error}"
            ]
            comparisons = {
                "gather_preconditions": gather_preconditions,
                "gathered_state_available": gathered is not None,
            }
        return {
            "name": spec.name,
            "parameters": spec.parameters(),
            "expected": {
                "outcome": "success",
                "error_budget_satisfied": spec.expected_budget_satisfied,
            },
            "passed": not failures,
            "failures": failures,
            "comparisons": comparisons,
            "rank_results": rank_results,
        }

    # Non-zero ranks do not need the validation detail; rank 0 broadcasts the
    # completion record after its local checks, and the caller synchronizes.
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="nccl")
    parser.add_argument("--expected-world-size", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.expected_world_size not in {2, 4}:
        raise SystemExit("P3 correctness acceptance supports 2 or 4 ranks")
    if args.timeout_seconds <= 0:
        raise SystemExit("timeout must be positive")

    local_rank = int(
        os.environ.get("LOCAL_RANK", str(int(os.environ.get("RANK", "0"))))
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(
        backend=args.backend,
        timeout=timedelta(seconds=args.timeout_seconds),
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    overall_passed = False
    try:
        if world_size != args.expected_world_size:
            raise RuntimeError(
                f"expected {args.expected_world_size} ranks, got {world_size}"
            )

        specs = _build_case_matrix(args.expected_world_size)
        rank_device_records = _all_gather_json_object(
            _device_record(device, rank, local_rank)
        )
        cases: list[dict[str, Any]] = []
        for index, spec in enumerate(specs, start=1):
            if rank == 0:
                print(
                    f"[{index}/{len(specs)}] {spec.name}",
                    flush=True,
                )
            try:
                record = _run_case(
                    spec,
                    device=device,
                    rank=rank,
                    backend=args.backend,
                )
            except BaseException as error:
                record = {
                    "name": spec.name,
                    "parameters": spec.parameters(),
                    "expected": {"outcome": "complete_without_harness_error"},
                    "passed": False,
                    "failures": [
                        f"harness raised {type(error).__name__}: {error}"
                    ],
                    "comparisons": {},
                    "rank_results": [],
                }
            # Keep every rank aligned after each case, including failed cases.
            dist.barrier()
            if rank == 0:
                cases.append(record)
                status = "PASS" if record["passed"] else "FAIL"
                print(f"[{index}/{len(specs)}] {status}", flush=True)

        overall_passed = all(case["passed"] for case in cases)
        if rank == 0:
            failures = [
                {
                    "case": case["name"],
                    "reasons": case["failures"],
                }
                for case in cases
                if not case["passed"]
            ]
            report = {
                "schema": SCHEMA,
                "evidence_class": EVIDENCE_CLASS,
                "non_release_evidence": True,
                "scalability_claim_allowed": False,
                "release_gate_allowed": False,
                "training_claim_allowed": False,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "hostname": platform.node(),
                "platform": {
                    "system": platform.system(),
                    "release": platform.release(),
                    "machine": platform.machine(),
                },
                "runtime": _runtime_versions(),
                "git": _git_metadata(),
                "argv": sys.argv,
                "execution": {
                    "backend": args.backend,
                    "world_size": world_size,
                    "expected_world_size": args.expected_world_size,
                    "dtype": str(DTYPE),
                    "batch_size": BATCH_SIZE,
                    "case_matrix": {
                        "base_qubit_counts": [
                            n_qubits
                            for n_qubits in BASE_CASE_QUBITS
                            if n_qubits >= world_size
                        ],
                        "base_filter_rule": (
                            "include base cases with n_qubits >= world_size; "
                            "custom and fail-closed cases keep their declared sizes"
                        ),
                        "world_size_specific_cases": [
                            "rebalance_migration_n8_exact"
                        ],
                    },
                    "purpose": "pure_forward_distributed_correctness_only",
                    "timing_recorded": False,
                },
                "runtime_environment": {
                    key: os.environ.get(key) for key in ENVIRONMENT_KEYS
                },
                "rank_devices": rank_device_records,
                "source_sha256": _source_hashes(),
                "tolerances": TOLERANCES,
                "total_case_count": len(cases),
                "passed_case_count": sum(case["passed"] for case in cases),
                "passed": overall_passed,
                "failures": failures,
                "cases": cases,
            }
            safe_report = _json_safe(report)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary = args.output.with_name(args.output.name + ".tmp")
            temporary.write_text(
                json.dumps(
                    safe_report,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            temporary.replace(args.output)

        result_box = [overall_passed]
        dist.broadcast_object_list(result_box, src=0)
        overall_passed = bool(result_box[0])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

    if not overall_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
