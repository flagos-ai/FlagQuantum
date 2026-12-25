#!/usr/bin/env python3
"""Compare MPS pure-forward factorization drivers on one CUDA device.

Launch with ``torchrun --standalone --nproc-per-node=1``. Every timed call
executes one complete rank-owned pure-forward pass under ``torch.no_grad()``.
Circuit construction, input transfer, warmup, independent complex128 reference
evolution, validation gathers, statistics, and JSON serialization all happen
outside the timed region.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.mps_cuda_ipc_full_forward import _make_circuit_ir  # noqa: E402
from benchmarks.mps_forward_scaling_core import (  # noqa: E402
    CircuitCase,
    ReferenceState,
    compare_candidate_to_reference,
    compute_reference_state,
    gate_digest,
    gates_for,
    load_manifest,
    manifest_sha256,
    precision_cases,
    primary_case,
    reference_metadata,
)
from flagquantum.runtime.executors.mps.factorization import (  # noqa: E402
    FactorizationWorkspacePolicy,
)
from flagquantum.runtime.executors.mps.forward import (  # noqa: E402
    execute_torch_distributed_mps_forward,
    gather_mps_for_validation,
)
from flagquantum.simulation.mps.factorization import (  # noqa: E402
    mps_gram_eigh_stats,
    mps_svd_fallback_stats,
    reset_mps_gram_eigh_stats,
    reset_mps_svd_fallback_stats,
)

SCHEMA = "flagquantum.mps_forward_factorization_ab.artifact.v1"
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent / "manifests" / "mps_forward_strong_scaling_v1.json"
)
FACTORIZATION_DRIVERS = (
    "gesvd",
    "gesvdj",
    "gesvda",
    "gram_eigh",
    "gram_eigh_fp64",
    "auto",
)
_GRAM_DRIVERS = frozenset({"gram_eigh", "gram_eigh_fp64"})


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _iterations(value: str) -> int:
    parsed = _positive_int(value)
    if parsed < 3:
        raise argparse.ArgumentTypeError("value must be at least 3")
    return parsed


def _nonnegative_int_argument(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--drivers",
        nargs="+",
        choices=FACTORIZATION_DRIVERS,
        default=["gesvd", "gram_eigh", "gram_eigh_fp64", "auto"],
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["primary"],
        help=(
            "'primary', 'all', or one or more precision case names from the "
            "manifest"
        ),
    )
    parser.add_argument("--warmups", type=_nonnegative_int_argument)
    parser.add_argument("--iterations", type=_iterations)
    parser.add_argument("--output", type=Path)
    parsed = parser.parse_args(argv)
    if len(parsed.drivers) != len(set(parsed.drivers)):
        parser.error("--drivers values must be unique")
    return parsed


def _select_cases(
    manifest: dict[str, Any], requested: list[str]
) -> tuple[CircuitCase, ...]:
    primary = primary_case(manifest)
    precision = precision_cases(manifest)
    by_name = {case.name: case for case in precision}
    if len(requested) != len(set(requested)):
        raise ValueError("requested case names must be unique")
    if "all" in requested and len(requested) != 1:
        raise ValueError("'all' must be requested alone")
    if requested == ["all"]:
        return (primary, *precision)
    selected: list[CircuitCase] = []
    for name in requested:
        if name == "primary":
            selected.append(primary)
        elif name in by_name:
            selected.append(by_name[name])
        else:
            raise ValueError(f"unknown manifest case: {name!r}")
    return tuple(selected)


def _counter_delta(
    before: dict[str, int], after: dict[str, int], *, label: str
) -> dict[str, int]:
    if before.keys() != after.keys():
        raise RuntimeError(f"{label} counter keys changed during measurement")
    delta: dict[str, int] = {}
    for key, after_value in after.items():
        difference = int(after_value) - int(before[key])
        if difference < 0:
            raise RuntimeError(f"{label} counter {key!r} moved backwards")
        delta[key] = difference
    return delta


def _source_snapshot() -> dict[str, Any]:
    environment_commit = os.environ.get("FLAGQUANTUM_SOURCE_COMMIT")
    if environment_commit is not None:
        source_commit = environment_commit.strip().lower()
        if len(source_commit) != 40 or any(
            character not in "0123456789abcdef" for character in source_commit
        ):
            raise ValueError(
                "FLAGQUANTUM_SOURCE_COMMIT must be a 40-character SHA"
            )
        dirty_text = os.environ.get(
            "FLAGQUANTUM_SOURCE_TREE_DIRTY",
            "true",
        ).strip().lower()
        if dirty_text in {"0", "false", "no"}:
            source_tree_dirty = False
        elif dirty_text in {"1", "true", "yes"}:
            source_tree_dirty = True
        else:
            raise ValueError(
                "FLAGQUANTUM_SOURCE_TREE_DIRTY must be a boolean value"
            )
        return {
            "source_commit": source_commit,
            "source_tree_dirty": source_tree_dirty,
        }

    def run(*command: str) -> str:
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    try:
        return {
            "source_commit": run("git", "rev-parse", "HEAD"),
            "source_tree_dirty": bool(
                run("git", "status", "--porcelain=v1")
            ),
        }
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {
            "source_commit": None,
            "source_tree_dirty": None,
        }


def _candidate_tensors(result: Any) -> tuple[torch.Tensor, ...]:
    candidate = gather_mps_for_validation(result)
    if candidate is None:
        raise RuntimeError("single-rank forward did not materialize validation MPS")
    tensors: list[torch.Tensor] = []
    for site, tensor in enumerate(candidate.tensors):
        if tensor.ndim != 4 or tuple(tensor.shape[0::2]) != (1, 2):
            raise RuntimeError(
                f"validation MPS site {site} must have shape [1, left, 2, right], "
                f"got {tuple(tensor.shape)}"
            )
        tensors.append(
            tensor.detach().to(device="cpu", dtype=torch.complex64)[0].contiguous()
        )
    return tuple(tensors)


def _accuracy_record(
    *,
    case: CircuitCase,
    reference: ReferenceState | None,
    reference_error: str | None,
    candidate: tuple[torch.Tensor, ...] | None,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    prefix = "large_workload_" if case.role == "primary" else ""
    fidelity_tolerance = float(manifest["tolerances"][f"{prefix}fidelity_error"])
    norm_tolerance = float(manifest["tolerances"][f"{prefix}norm_squared_error"])
    tolerances = {
        "fidelity_error": fidelity_tolerance,
        "norm_squared_relative_error": norm_tolerance,
    }
    if reference_error is not None or reference is None:
        return {
            "passed": False,
            "error": reference_error or "independent reference unavailable",
            "reference": None,
            "comparison": None,
            "tolerances": tolerances,
        }
    if candidate is None:
        return {
            "passed": False,
            "error": "forward result did not produce a candidate MPS",
            "reference": reference_metadata(reference),
            "comparison": None,
            "tolerances": tolerances,
        }
    comparison = compare_candidate_to_reference(
        candidate_tensors=candidate,
        reference=reference,
        fidelity_tolerance=fidelity_tolerance,
        norm_squared_tolerance=norm_tolerance,
    )
    return {
        "passed": bool(comparison["passed"]),
        "error": None,
        "reference": reference_metadata(reference),
        "comparison": comparison,
        "tolerances": tolerances,
        "candidate_max_bond": max(
            max(tensor.shape[0], tensor.shape[2]) for tensor in candidate
        ),
    }


def _run_one_call(
    *,
    ir: Any,
    case: CircuitCase,
    device: torch.device,
    driver: str,
    cutoff: float,
) -> Any:
    with torch.no_grad():
        return execute_torch_distributed_mps_forward(
            ir,
            device=device,
            dtype=torch.complex64,
            max_bond=case.cap,
            cutoff=cutoff,
            rebalance_threshold=float("inf"),
            factorization_workspace_policy=FactorizationWorkspacePolicy(
                svd_driver=driver
            ),
        )


def _measure_case_driver(
    *,
    ir: Any,
    case: CircuitCase,
    reference: ReferenceState | None,
    reference_error: str | None,
    manifest: dict[str, Any],
    device: torch.device,
    driver: str,
    warmups: int,
    iterations: int,
    rank: int,
) -> dict[str, Any]:
    cutoff = float(manifest["cutoff"])
    for warmup in range(warmups):
        result = _run_one_call(
            ir=ir,
            case=case,
            device=device,
            driver=driver,
            cutoff=cutoff,
        )
        del result
        torch.cuda.synchronize(device)
        print(
            f"[rank {rank}] phase=warmup driver={driver} case={case.name} "
            f"step={warmup + 1}/{warmups}",
            flush=True,
        )

    torch.cuda.synchronize(device)
    reset_mps_svd_fallback_stats()
    reset_mps_gram_eigh_stats()
    fallback_before = mps_svd_fallback_stats()
    gram_before = mps_gram_eigh_stats()
    torch.cuda.reset_peak_memory_stats(device)

    host_samples: list[float] = []
    device_samples: list[float] = []
    allocated_samples: list[int] = []
    reserved_samples: list[int] = []
    last_result: Any | None = None
    for iteration in range(iterations):
        if last_result is not None:
            del last_result
            last_result = None
        torch.cuda.synchronize(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        started = time.perf_counter()
        last_result = _run_one_call(
            ir=ir,
            case=case,
            device=device,
            driver=driver,
            cutoff=cutoff,
        )
        end_event.record()
        torch.cuda.synchronize(device)
        host_seconds = time.perf_counter() - started
        device_seconds = float(start_event.elapsed_time(end_event)) / 1000.0
        host_samples.append(float(host_seconds))
        device_samples.append(float(device_seconds))
        allocated_samples.append(int(torch.cuda.memory_allocated(device)))
        reserved_samples.append(int(torch.cuda.memory_reserved(device)))
        print(
            f"[rank {rank}] driver={driver} case={case.name} "
            f"iteration={iteration + 1}/{iterations} "
            f"host={host_seconds:.6f}s device={device_seconds:.6f}s "
            f"allocated={allocated_samples[-1]}B",
            flush=True,
        )
    if last_result is None:
        raise RuntimeError("timing loop completed without a forward result")

    fallback_stats = _counter_delta(
        fallback_before,
        mps_svd_fallback_stats(),
        label="mps_svd_fallback",
    )
    gram_stats = _counter_delta(
        gram_before,
        mps_gram_eigh_stats(),
        label="mps_gram_eigh",
    )
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    summary = last_result.summary()
    truncation_records = summary["truncation_records"]
    driver_counts: dict[str, int] = {}
    qr_count = 0
    for record in truncation_records:
        if record.get("method") == "qr":
            qr_count += 1
            continue
        key = str(record.get("svd_driver", "unspecified"))
        driver_counts[key] = driver_counts.get(key, 0) + 1
    svd_count = sum(driver_counts.values())
    candidate = _candidate_tensors(last_result)
    del last_result
    torch.cuda.synchronize(device)

    return {
        "status": "measured",
        "driver": driver,
        "requested_driver": driver,
        "case": case.name,
        "timing": {
            "warmups": warmups,
            "iterations": iterations,
            "host_samples_seconds": host_samples,
            "device_samples_seconds": device_samples,
            "median_seconds": statistics.median(host_samples),
            "minimum_seconds": min(host_samples),
            "maximum_seconds": max(host_samples),
            "mean_seconds": statistics.fmean(host_samples),
            "coefficient_of_variation": (
                statistics.pstdev(host_samples)
                / statistics.fmean(host_samples)
            ),
            "device_median_seconds": statistics.median(device_samples),
        },
        "memory": {
            "allocated_samples_bytes": allocated_samples,
            "reserved_samples_bytes": reserved_samples,
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
        },
        "factorization": {
            "qr_count_last_call": qr_count,
            "svd_count_last_call": svd_count,
            "actual_svd_driver_counts_last_call": dict(
                sorted(driver_counts.items())
            ),
            "svd_fallback_stats": fallback_stats,
            "gram_eigh_stats": gram_stats,
        },
        "execution": {
            "bond_dimensions": summary["bond_dimensions"],
            "truncation_error": summary["truncation_error"],
            "mixed_canonical_residual": summary["mixed_canonical_residual"],
            "state_norms": summary["state_norms"],
            "instruction_schedule": summary["instruction_schedule"],
        },
        "correctness": _accuracy_record(
            case=case,
            reference=reference,
            reference_error=reference_error,
            candidate=candidate,
            manifest=manifest,
        ),
    }


def _error_record(
    *,
    driver: str,
    case: CircuitCase,
    reference: ReferenceState | None,
    reference_error: str | None,
    manifest: dict[str, Any],
    error: BaseException,
) -> dict[str, Any]:
    return {
        "status": "error",
        "driver": driver,
        "requested_driver": driver,
        "case": case.name,
        "error": f"{type(error).__name__}: {error}",
        "timing": None,
        "memory": None,
        "factorization": None,
        "execution": None,
        "correctness": _accuracy_record(
            case=case,
            reference=reference,
            reference_error=reference_error,
            candidate=None,
            manifest=manifest,
        ),
    }


def _finite_positive(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) and parsed > 0.0 else None


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _relative_performance(
    records: list[dict[str, Any]],
    drivers: list[str],
    cases: list[str],
) -> dict[str, Any]:
    by_key = {
        (record["driver"], record["case"]): record for record in records
    }
    rows: list[dict[str, Any]] = []
    baseline_driver = "gesvd"
    for driver in drivers:
        if driver == baseline_driver:
            continue
        for case_name in cases:
            baseline = by_key.get((baseline_driver, case_name))
            candidate = by_key.get((driver, case_name))
            if (
                baseline is None
                or candidate is None
                or baseline.get("status") != "measured"
                or candidate.get("status") != "measured"
            ):
                continue
            baseline_median = _finite_positive(
                baseline["timing"]["median_seconds"]
            )
            candidate_median = _finite_positive(
                candidate["timing"]["median_seconds"]
            )
            if baseline_median is None or candidate_median is None:
                continue
            rows.append(
                {
                    "driver": driver,
                    "case": case_name,
                    "baseline_driver": baseline_driver,
                    "baseline_median_seconds": baseline_median,
                    "candidate_median_seconds": candidate_median,
                    "median_speedup_over_baseline": (
                        baseline_median / candidate_median
                    ),
                    "case_correctness_passed": bool(
                        candidate["correctness"]["passed"]
                    ),
                }
            )
    primary_speedups: dict[str, list[float]] = {}
    for driver in drivers:
        if driver == baseline_driver:
            continue
        speedups = [
            float(row["median_speedup_over_baseline"])
            for row in rows
            if row["driver"] == driver and row["case_correctness_passed"]
        ]
        if speedups:
            primary_speedups[driver] = speedups
    geomean: dict[str, float] = {}
    for driver, speedups in primary_speedups.items():
        if speedups and all(value > 0.0 for value in speedups):
            geomean[driver] = math.exp(
                statistics.fmean(math.log(value) for value in speedups)
            )
    return {
        "baseline_driver": baseline_driver,
        "rows": rows,
        "correct_cases_geomean_speedup_over_baseline": geomean,
    }


def _build_payload(
    *,
    args: argparse.Namespace,
    manifest_path: Path,
    manifest: dict[str, Any],
    manifest_digest: str,
    selected_cases: tuple[CircuitCase, ...],
    records: list[dict[str, Any]],
    hardware: dict[str, Any],
) -> dict[str, Any]:
    measured = [record for record in records if record["status"] == "measured"]
    passed = [
        record
        for record in measured
        if record["correctness"].get("passed") is True
    ]
    failed_cases = [
        f"{record['driver']}:{record['case']}"
        for record in records
        if record["correctness"].get("passed") is not True
    ]
    case_names = [case.name for case in selected_cases]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA,
        "benchmark": "mps_forward_factorization_ab",
        "artifact_class": "measured_development_run",
        "benchmark_evidence_class": "non_release_factorization_comparison",
        "claim_evidence_type": "accelerator_development_performance",
        "non_release_evidence": True,
        "release_gate_allowed": False,
        "performance_claim_allowed": False,
        "scalability_claim_allowed": False,
        "default_policy_changed": False,
        "distribution_semantics": "single_device_fast_path",
        "world_size": 1,
        "local_world_size": 1,
        "node_count": 1,
        "backend": "nccl",
        "scope": (
            "single-rank pure-forward factorization driver A/B on one CUDA "
            "device; excludes backward and optimizer"
        ),
        "manifest": {
            "path": str(manifest_path),
            "schema_version": manifest["schema_version"],
            "sha256": manifest_digest,
            "dtype": manifest["dtype"],
            "cutoff": manifest["cutoff"],
            "rebalance_threshold": manifest["rebalance_threshold"],
        },
        "protocol": {
            "drivers": list(args.drivers),
            "cases": case_names,
            "warmups": int(args.warmups),
            "iterations": int(args.iterations),
            "statistic": "median",
            "order": "sequential",
            "timed_call": (
                "one complete pure-forward call under torch.no_grad, including "
                "synchronous return; excludes setup, warmup, reference, "
                "validation gather, statistics, and serialization"
            ),
            "environment": {
                "FQ_MPS_BALANCED_SVD": os.environ.get("FQ_MPS_BALANCED_SVD"),
                "FQ_MPS_FIXED_RANK_QR": os.environ.get("FQ_MPS_FIXED_RANK_QR"),
            },
        },
        "hardware": hardware,
        "summary": {
            "record_count": len(records),
            "measured_count": len(measured),
            "error_count": len(records) - len(measured),
            "correctness_passed_count": len(passed),
            "correctness_failed_cases": failed_cases,
            "correctness_all_passed": len(passed) == len(records),
            "relative_performance": _relative_performance(
                records,
                list(args.drivers),
                case_names,
            ),
        },
        "records": records,
        "validation_blockers": [],
        **_source_snapshot(),
    }
    payload["validation_blockers"] = list(
        validate_payload(
            payload,
            manifest,
            drivers=list(args.drivers),
            case_names=case_names,
            iterations=int(args.iterations),
        )
    )
    return payload


def validate_payload(
    payload: dict[str, Any],
    manifest: dict[str, Any],
    *,
    drivers: list[str],
    case_names: list[str],
    iterations: int,
) -> tuple[str, ...]:
    blockers: list[str] = []

    def add(blocker: str) -> None:
        if blocker not in blockers:
            blockers.append(blocker)

    if not isinstance(payload, dict):
        return ("invalid_payload_root",)
    if payload.get("schema_version") != SCHEMA:
        add("invalid_schema")
    if payload.get("benchmark") != "mps_forward_factorization_ab":
        add("invalid_benchmark")
    if payload.get("artifact_class") != "measured_development_run":
        add("invalid_artifact_class")
    for field in (
        "release_gate_allowed",
        "performance_claim_allowed",
        "scalability_claim_allowed",
        "default_policy_changed",
    ):
        if payload.get(field) is not False:
            add(f"{field}_must_be_false")
    if payload.get("non_release_evidence") is not True:
        add("artifact_must_be_marked_non_release")
    if payload.get("distribution_semantics") != "single_device_fast_path":
        add("invalid_distribution_semantics")
    if payload.get("world_size") != 1 or payload.get("local_world_size") != 1:
        add("runner_requires_exactly_one_rank")
    manifest_payload = payload.get("manifest")
    if not isinstance(manifest_payload, dict):
        add("missing_manifest_binding")
    else:
        expected = {
            "schema_version": manifest["schema_version"],
            "sha256": manifest_sha256(manifest),
            "dtype": manifest["dtype"],
            "cutoff": manifest["cutoff"],
            "rebalance_threshold": manifest["rebalance_threshold"],
        }
        for key, value in expected.items():
            if manifest_payload.get(key) != value:
                add(f"manifest_{key}_mismatch")
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        add("missing_protocol")
    else:
        if protocol.get("drivers") != drivers:
            add("protocol_drivers_mismatch")
        if protocol.get("cases") != case_names:
            add("protocol_cases_mismatch")
        if protocol.get("iterations") != iterations:
            add("protocol_iterations_mismatch")
        if protocol.get("statistic") != "median":
            add("protocol_statistic_mismatch")
    records = payload.get("records")
    expected_keys = [
        (driver, case_name) for driver in drivers for case_name in case_names
    ]
    actual_keys: list[tuple[str, str]] = []
    if not isinstance(records, list):
        add("incomplete_driver_case_matrix")
        records = []
    elif len(records) != len(expected_keys):
        add("incomplete_driver_case_matrix")
    measured_count = 0
    passed_count = 0
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            add("invalid_record_type")
            continue
        driver = str(record.get("requested_driver"))
        case_name = str(record.get("case"))
        actual_keys.append((driver, case_name))
        if record.get("driver") != record.get("requested_driver"):
            add("record_driver_disagreement")
        status = record.get("status")
        if status == "error":
            if record.get("timing") is not None:
                add("error_record_contains_timing")
            if record.get("correctness", {}).get("passed") is not False:
                add("error_record_not_marked_failed")
            continue
        if status != "measured":
            add("invalid_record_status")
            continue
        measured_count += 1
        timing = record.get("timing")
        if not isinstance(timing, dict):
            add("missing_timing")
            continue
        host_samples = timing.get("host_samples_seconds")
        device_samples = timing.get("device_samples_seconds")
        if (
            not isinstance(host_samples, list)
            or len(host_samples) != iterations
            or any(_finite_positive(value) is None for value in host_samples)
        ):
            add("invalid_host_timing_samples")
            continue
        if (
            not isinstance(device_samples, list)
            or len(device_samples) != iterations
            or any(_finite_positive(value) is None for value in device_samples)
        ):
            add("invalid_device_timing_samples")
        normalized_host = [float(value) for value in host_samples]
        comparisons = {
            "median_seconds": statistics.median(normalized_host),
            "minimum_seconds": min(normalized_host),
            "maximum_seconds": max(normalized_host),
            "mean_seconds": statistics.fmean(normalized_host),
        }
        for field, expected in comparisons.items():
            actual = _finite_positive(timing.get(field))
            if actual is None or not math.isclose(
                actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-15
            ):
                add(f"invalid_{field}")
        memory = record.get("memory")
        if not isinstance(memory, dict):
            add("missing_memory")
        else:
            allocated = memory.get("allocated_samples_bytes")
            reserved = memory.get("reserved_samples_bytes")
            peak_allocated = _nonnegative_int(memory.get("peak_allocated_bytes"))
            peak_reserved = _nonnegative_int(memory.get("peak_reserved_bytes"))
            if (
                not isinstance(allocated, list)
                or len(allocated) != iterations
                or any(_nonnegative_int(value) is None for value in allocated)
            ):
                add("invalid_allocated_memory_samples")
            if (
                not isinstance(reserved, list)
                or len(reserved) != iterations
                or any(_nonnegative_int(value) is None for value in reserved)
            ):
                add("invalid_reserved_memory_samples")
            if peak_allocated is None or peak_reserved is None:
                add("invalid_peak_memory")
            elif peak_reserved < peak_allocated:
                add("peak_reserved_below_peak_allocated")
            elif (
                isinstance(allocated, list)
                and allocated
                and peak_allocated < max(allocated)
            ):
                add("peak_allocated_below_samples")
        factorization = record.get("factorization")
        if not isinstance(factorization, dict):
            add("missing_factorization_diagnostics")
            continue
        fallback = factorization.get("svd_fallback_stats")
        gram = factorization.get("gram_eigh_stats")
        if not isinstance(fallback, dict) or any(
            _nonnegative_int(value) is None for value in fallback.values()
        ):
            add("invalid_svd_fallback_stats")
        if not isinstance(gram, dict) or any(
            _nonnegative_int(value) is None for value in gram.values()
        ):
            add("invalid_gram_eigh_stats")
        else:
            svd_count = _nonnegative_int(
                factorization.get("svd_count_last_call")
            )
            if svd_count is None:
                add("invalid_svd_count")
            elif driver in _GRAM_DRIVERS and svd_count > 0:
                if int(gram.get("selected", 0)) == 0:
                    add("gram_driver_selected_zero_with_svd_work")
                if int(gram.get("ineligible_requests", 0)) > 0:
                    add("gram_requests_were_ineligible")
                if int(gram.get("fallbacks", 0)) > 0:
                    add("gram_eigh_fallbacks_observed")
                if int(gram.get("nonfinite_outputs", 0)) > 0:
                    add("gram_eigh_nonfinite_outputs_observed")
        correctness = record.get("correctness")
        if not isinstance(correctness, dict):
            add("missing_correctness")
            continue
        if correctness.get("passed") is True:
            passed_count += 1
            reference = correctness.get("reference")
            if (
                not isinstance(reference, dict)
                or reference.get("independent") is not True
            ):
                add("missing_independent_reference")
    if actual_keys != expected_keys:
        add("driver_case_matrix_order_or_coverage_mismatch")
    if passed_count != measured_count:
        add("correctness_failed")
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        add("missing_summary")
    else:
        if summary.get("record_count") != len(expected_keys):
            add("summary_record_count_mismatch")
        if summary.get("measured_count") != measured_count:
            add("summary_measured_count_mismatch")
        if summary.get("correctness_passed_count") != passed_count:
            add("summary_passed_count_mismatch")
        expected_all = passed_count == len(expected_keys) and len(expected_keys) > 0
        if summary.get("correctness_all_passed") is not expected_all:
            add("summary_correctness_inconsistent")
    return tuple(blockers)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run(args: argparse.Namespace) -> int:
    if len(args.drivers) != len(set(args.drivers)):
        raise ValueError("requested drivers must be unique")
    manifest_path = Path(args.manifest)
    manifest, manifest_digest = load_manifest(manifest_path)
    selected_cases = _select_cases(manifest, list(args.cases))
    warmups = (
        int(manifest["timing"]["warmup"])
        if args.warmups is None
        else int(args.warmups)
    )
    iterations = (
        int(manifest["timing"]["iterations"])
        if args.iterations is None
        else int(args.iterations)
    )
    args.warmups = warmups
    args.iterations = iterations
    cutoff = float(manifest["cutoff"])

    gates_by_case = {case.name: gates_for(case) for case in selected_cases}
    gate_counts = {
        case.name: len(gates_by_case[case.name]) for case in selected_cases
    }
    gate_digests = {
        case.name: gate_digest(gates_by_case[case.name]) for case in selected_cases
    }
    references: dict[str, ReferenceState | None] = {}
    reference_errors: dict[str, str | None] = {}
    for case in selected_cases:
        print(f"[reference] phase=compute case={case.name}", flush=True)
        try:
            references[case.name] = compute_reference_state(
                case,
                gates_by_case[case.name],
                cutoff=cutoff,
            )
            reference_errors[case.name] = None
        except Exception as error:
            references[case.name] = None
            reference_errors[case.name] = f"{type(error).__name__}: {error}"

    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError(
                "launch with torchrun --standalone --nproc-per-node=1"
            )
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=600.0),
        )
    if dist.get_world_size() != 1:
        raise RuntimeError("factorization A/B runner requires world_size=1")
    rank = dist.get_rank()
    if rank != 0:
        raise RuntimeError("factorization A/B runner requires rank 0")
    if not torch.cuda.is_available():
        raise RuntimeError("factorization A/B runner requires CUDA")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} GPUs"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    properties = torch.cuda.get_device_properties(device)
    irs = {
        case.name: _make_circuit_ir(
            case,
            gates_by_case[case.name],
            device,
        )
        for case in selected_cases
    }

    records: list[dict[str, Any]] = []
    for driver in args.drivers:
        for case in selected_cases:
            print(
                f"[rank 0] phase=measure driver={driver} case={case.name}",
                flush=True,
            )
            try:
                record = _measure_case_driver(
                    ir=irs[case.name],
                    case=case,
                    reference=references[case.name],
                    reference_error=reference_errors[case.name],
                    manifest=manifest,
                    device=device,
                    driver=driver,
                    warmups=warmups,
                    iterations=iterations,
                    rank=rank,
                )
            except Exception as error:
                record = _error_record(
                    driver=driver,
                    case=case,
                    reference=references[case.name],
                    reference_error=reference_errors[case.name],
                    manifest=manifest,
                    error=error,
                )
            record["gate_count"] = gate_counts[case.name]
            record["gate_digest_sha256"] = gate_digests[case.name]
            records.append(record)
            correctness = record["correctness"]
            timing = record.get("timing")
            median_text = (
                "unavailable"
                if timing is None
                else f"{timing['median_seconds']:.6f}s"
            )
            print(
                f"[rank 0] result driver={driver} case={case.name} "
                f"status={record['status']} "
                f"median={median_text} "
                f"correctness={correctness.get('passed')}",
                flush=True,
            )

    hardware = {
        "device_name": str(properties.name),
        "device_capability": f"{properties.major}.{properties.minor}",
        "device_total_memory_bytes": int(properties.total_memory),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    payload = _build_payload(
        args=args,
        manifest_path=manifest_path,
        manifest=manifest,
        manifest_digest=manifest_digest,
        selected_cases=selected_cases,
        records=records,
        hardware=hardware,
    )
    if args.output is None:
        print(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
            flush=True,
        )
    else:
        _atomic_write_json(args.output, payload)
        print(f"wrote {args.output}", flush=True)
    blockers = payload["validation_blockers"]
    print(
        f"[summary] drivers={len(args.drivers)} cases={len(selected_cases)} "
        f"correctness={payload['summary']['correctness_all_passed']} "
        f"validation_blockers={len(blockers)}",
        flush=True,
    )
    for blocker in blockers:
        print(f"[blocker] {blocker}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if not blockers else 2


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
