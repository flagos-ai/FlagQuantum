#!/usr/bin/env python3
"""Benchmark and profile distributed MPS pure-forward execution on 2 or 4 ranks.

The timed boundary covers rank-local initialization, all gate applications,
rebalance collectives and migrations, canonicalization, metadata all-gathers,
and a final CUDA synchronize. Validation gathers are not executed here; they
belong to ``mps_forward_distributed_correctness.py`` and are kept outside the
timing boundary.

The benchmark records the current eager rank-local executor baseline, runs a
``rebalance_threshold`` A/B on selected shapes, measures a pinned single-rank
reference on rank 0, and collects a separate ``torch.profiler`` pass for host
launch, synchronization, and P2P diagnostics.

All output is local non-release diagnostic evidence. It does not establish
distributed scalability, training performance, or release-gate acceptance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = Path(__file__).resolve().parent
for entry in (ROOT, BENCHMARK_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from benchmarks.mps_forward_cuquantum import (  # noqa: E402
    SHAPE_MATRIX,
    GateSpec,
    _build_gate_specs,
    _build_symbolic_circuit,
)
from benchmarks.mps_forward_distributed_correctness import (  # noqa: E402
    _all_gather_json_object,
    _device_record,
    _git_metadata,
    _json_safe,
    _runtime_versions,
    _sha256,
)
from benchmarks.mps_forward_profile import (  # noqa: E402
    _GpuMonitor,
    _counter_delta,
    _host_snapshot,
    _profiler_payload,
    _relative_range,
    _summary,
)
from flagquantum.runtime.executors.mps.forward import (  # noqa: E402
    execute_torch_distributed_mps_forward,
)
from flagquantum.runtime.executors.mps.transport import (  # noqa: E402
    mps_forward_transport_plan_cache_stats,
    mps_p2p_stats,
    mps_static_descriptor_cache_entries,
    reset_mps_p2p_stats,
    warmup_mps_neighbor_communicators,
)
from flagquantum.simulation.mps.entrypoints import run_mps  # noqa: E402


SCHEMA = "flagquantum.benchmark.mps_forward_distributed_profile.v1"
EVIDENCE_CLASS = "local_non_release"
DTYPE = torch.complex64
BATCH_SIZE = 1
DEFAULT_BASELINE_THRESHOLD = 1.5
DEFAULT_REBALANCE_INTERVAL = 1
REBALANCE_INTERVAL_AB_CANDIDATES = (1, 16)
CRITICAL_SHAPES = (
    (8, 32, 16),
    (12, 32, 64),
    (16, 32, 128),
)
SMOKE_CASES = (
    ("mixed", (8, 8, 16)),
    ("mixed", (12, 32, 64)),
)

DISTRIBUTED_ENVIRONMENT = {
    "FQ_MPS_SPATIAL_BUCKET": "0",
    "FQ_MPS_ONE_SITE_ABSORB": "0",
    "FQ_TRITON_MPS_TWO_SITE": "0",
    "FQ_TRITON_MPS_ONE_SITE": "0",
}
SINGLE_REFERENCE_ENVIRONMENT = {
    "FQ_MPS_SPATIAL_BUCKET": "0",
    "FQ_MPS_ONE_SITE_ABSORB": "0",
    "FQ_TRITON_MPS_TWO_SITE": "0",
    "FQ_TRITON_MPS_ONE_SITE": "0",
}
ENVIRONMENT_KEYS = (
    "FQ_MPS_SPATIAL_BUCKET",
    "FQ_MPS_ONE_SITE_ABSORB",
    "FQ_MPS_FIXED_RANK_QR",
    "FQ_TRITON_MPS_TWO_SITE",
    "FQ_TRITON_MPS_ONE_SITE",
)
NCCL_ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "NCCL_ALGO",
    "NCCL_PROTO",
    "NCCL_NVLS_ENABLE",
    "NCCL_IB_DISABLE",
    "NCCL_DEBUG",
    "TORCH_NCCL_USE_COMM_NONBLOCKING",
)
SOURCE_FILES = (
    "benchmarks/mps_forward_distributed_profile.py",
    "benchmarks/mps_forward_distributed_correctness.py",
    "benchmarks/mps_forward_cuquantum.py",
    "benchmarks/mps_forward_profile.py",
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


@dataclass(frozen=True)
class BenchmarkCase:
    family: str
    n_qubits: int
    depth: int
    max_bond: int

    @property
    def shape_id(self) -> str:
        return f"{self.n_qubits}q_d{self.depth}_b{self.max_bond}"

    @property
    def name(self) -> str:
        return f"{self.family}_{self.shape_id}"

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n_qubits, self.depth, self.max_bond)


def _parse_threshold(value: str) -> float:
    text = str(value).strip().lower()
    if text in {"inf", "infinity", "+inf"}:
        return float("inf")
    value_float = float(text)
    if not math.isfinite(value_float) or value_float <= 1.0:
        raise argparse.ArgumentTypeError(
            "rebalance threshold must be finite and greater than 1, or 'inf'"
        )
    return value_float


def _threshold_label(value: float) -> str:
    if math.isinf(value):
        return "inf"
    return f"{value:g}".replace(".", "p")


def _threshold_json(value: float) -> float | str:
    if math.isinf(value):
        return "inf"
    return float(value)


def _parse_positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "rebalance interval must be a positive integer"
        ) from error
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "rebalance interval must be a positive integer"
        )
    return parsed


def _static_matrix_cache_stats(circuit: Any) -> dict[str, int]:
    stats = {
        "entries": 0,
        "evictions": 0,
        "hits": 0,
        "misses": 0,
        "size_bytes": 0,
    }
    program_cache = getattr(circuit, "_backend_programs", None)
    if not isinstance(program_cache, dict):
        return stats
    for key, cache in program_cache.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or key[0] != "mps_static_matrices"
            or not isinstance(key[1], tuple)
            or not key[1]
            or key[1][0] != "distributed_forward"
        ):
            continue
        for name, attribute in (
            ("evictions", "evictions"),
            ("hits", "hits"),
            ("misses", "misses"),
            ("size_bytes", "size_bytes"),
        ):
            stats[name] += int(getattr(cache, attribute, 0))
        entries = getattr(cache, "_entries", None)
        if entries is not None:
            stats["entries"] += len(entries)
    return stats


def _case_matrix() -> tuple[BenchmarkCase, ...]:
    return tuple(
        BenchmarkCase(
            family=family,
            n_qubits=n_qubits,
            depth=depth,
            max_bond=max_bond,
        )
        for family in ("mixed", "tfim")
        for n_qubits, depth, max_bond in SHAPE_MATRIX
    )


def _select_cases(args: argparse.Namespace) -> tuple[BenchmarkCase, ...]:
    if args.mode == "smoke":
        cases = tuple(
            BenchmarkCase(
                family=family,
                n_qubits=n_qubits,
                depth=depth,
                max_bond=max_bond,
            )
            for family, (n_qubits, depth, max_bond) in SMOKE_CASES
        )
    else:
        cases = _case_matrix()
    if args.family != "all":
        cases = tuple(case for case in cases if case.family == args.family)
    if args.case:
        selectors = set(args.case)
        cases = tuple(
            case
            for case in cases
            if case.name in selectors
            or case.shape_id in selectors
            or f"{case.n_qubits}x{case.depth}x{case.max_bond}"
            in selectors
        )
    if not cases:
        raise SystemExit("case selection matched no benchmark cases")
    return cases


@contextmanager
def _pinned_environment(values: dict[str, str]) -> Iterator[None]:
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, old_value in previous.items():
            if old_value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old_value


def _source_hashes() -> dict[str, str]:
    return {
        relative: _sha256(ROOT / relative)
        for relative in SOURCE_FILES
    }


def _runtime_environment_snapshot() -> dict[str, str | None]:
    values = {
        name: os.environ.get(name)
        for name in ENVIRONMENT_KEYS + NCCL_ENVIRONMENT_KEYS
    }
    values["LOCAL_RANK"] = os.environ.get("LOCAL_RANK")
    values["RANK"] = os.environ.get("RANK")
    values["WORLD_SIZE"] = os.environ.get("WORLD_SIZE")
    return values


def _build_case_inputs(
    case: BenchmarkCase, device: torch.device
) -> tuple[tuple[GateSpec, ...], Any]:
    gates = tuple(
        _build_gate_specs(
            case.n_qubits,
            case.depth,
            family=case.family,
        )
    )
    circuit = _build_symbolic_circuit(
        case.n_qubits,
        gates,
        device=device,
    )
    return gates, circuit


def _result_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    canonical_messages = tuple(
        int(value)
        for value in summary["canonicalization_messages_by_rank"]
    )
    canonical_bytes = tuple(
        int(value) for value in summary["canonicalization_bytes_by_rank"]
    )
    return {
        "backend": summary["backend"],
        "bond_dimensions": [
            int(value) for value in summary["bond_dimensions"]
        ],
        "boundary_bytes": int(summary["boundary_bytes"]),
        "boundary_gate_count": int(summary["boundary_gate_count"]),
        "boundary_messages": int(summary["boundary_messages"]),
        "canonicalization_bytes_by_rank": list(canonical_bytes),
        "canonicalization_messages_by_rank": list(canonical_messages),
        "communication_bytes": int(summary["communication_bytes"]),
        "communication_messages": int(summary["communication_messages"]),
        "distribution_semantics": summary["distribution_semantics"],
        "executor": summary["executor"],
        "full_mps_reconstruction_count": int(
            summary["full_mps_reconstruction_count"]
        ),
        "full_state_materialization": bool(
            summary["full_state_materialization"]
        ),
        "local_gate_count": int(summary["local_gate_count"]),
        "mixed_canonical_residual": float(
            summary["mixed_canonical_residual"]
        ),
        "orthogonality_center": int(summary["orthogonality_center"]),
        "rank_tensor_bytes": [
            int(value) for value in summary["local_tensor_bytes_by_rank"]
        ],
        "rebalance_bytes": int(summary["rebalance_bytes"]),
        "rebalance_check_count": int(
            summary.get("rebalance_check_count", 0)
        ),
        "rebalance_count": int(summary["rebalance_count"]),
        "rebalance_events": list(summary.get("rebalance_events", ())),
        "rebalance_messages": int(summary["rebalance_messages"]),
        "rebalance_policy": summary.get("rebalance_policy"),
        "state_norms": [
            float(value) for value in summary["state_norms"]
        ],
        "truncation_error": float(summary["truncation_error"]),
        "truncation_record_count": len(summary["truncation_records"]),
        "truncation_semantics": summary["truncation_semantics"],
    }


def _single_state_metrics(state: Any) -> dict[str, Any]:
    return {
        "bond_dims": [int(value) for value in state.bond_dims],
        "max_bond": int(state.max_bond),
        "parameter_count": int(state.parameter_count),
        "truncation_error_count": len(state.truncation_errors),
    }


def _allocator_snapshot(device_index: int) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device_index)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device_index)),
    }


def _memory_measurements(
    device_index: int,
    *,
    allocated_before: int,
    reserved_before: int,
) -> dict[str, int]:
    peak_allocated = int(torch.cuda.max_memory_allocated(device_index))
    peak_reserved = int(torch.cuda.max_memory_reserved(device_index))
    return {
        "allocated_before_bytes": int(allocated_before),
        "allocated_after_bytes": int(torch.cuda.memory_allocated(device_index)),
        "peak_allocated_bytes": peak_allocated,
        "peak_allocated_delta_bytes": max(0, peak_allocated - allocated_before),
        "peak_reserved_bytes": peak_reserved,
        "peak_reserved_delta_bytes": max(0, peak_reserved - reserved_before),
        "reserved_before_bytes": int(reserved_before),
        "reserved_after_bytes": int(torch.cuda.memory_reserved(device_index)),
    }


def _warmup_distributed(
    circuit: Any,
    *,
    case: BenchmarkCase,
    threshold: float,
    rebalance_interval: int,
    device: torch.device,
    warmup: int,
) -> None:
    for _ in range(warmup):
        dist.barrier()
        with torch.no_grad():
            result = execute_torch_distributed_mps_forward(
                circuit,
                device=device,
                dtype=DTYPE,
                max_bond=case.max_bond,
                cutoff=0.0,
                rebalance_threshold=threshold,
                rebalance_interval=rebalance_interval,
            )
        torch.cuda.synchronize(device)
        del result
    dist.barrier()


def _measure_distributed_sample(
    circuit: Any,
    *,
    case: BenchmarkCase,
    threshold: float,
    rebalance_interval: int,
    rank: int,
    device: torch.device,
    device_index: int,
    repeat: int,
    gpu_monitor: _GpuMonitor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dist.barrier()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device_index)
    allocator_before = _allocator_snapshot(device_index)
    reset_mps_p2p_stats()

    started = time.perf_counter()
    cpu_started = time.process_time()
    with torch.no_grad():
        result = execute_torch_distributed_mps_forward(
            circuit,
            device=device,
            dtype=DTYPE,
            max_bond=case.max_bond,
            cutoff=0.0,
            rebalance_threshold=threshold,
            rebalance_interval=rebalance_interval,
        )
    torch.cuda.synchronize(device)
    finished = time.perf_counter()
    cpu_seconds = time.process_time() - cpu_started

    wall_seconds = finished - started
    memory = _memory_measurements(
        device_index,
        allocated_before=allocator_before["allocated_bytes"],
        reserved_before=allocator_before["reserved_bytes"],
    )
    p2p = mps_p2p_stats()
    transport_plan_cache = mps_forward_transport_plan_cache_stats(
        getattr(circuit, "_backend_programs", None)
    )
    descriptor_cache_entries = int(mps_static_descriptor_cache_entries())
    static_matrix_cache = _static_matrix_cache_stats(circuit)
    summary = result.summary()
    metrics = _result_metrics(summary)
    del result

    host_wait_seconds = float(p2p.get("host_wait_seconds", 0.0))
    sample = {
        "descriptor_cache_entries": descriptor_cache_entries,
        "gpu": gpu_monitor.interval_summary(started, finished),
        "memory": memory,
        "mps_p2p_stats": p2p,
        "payload_only_message_count": int(
            p2p.get("payload_only_message_count", 0)
        ),
        "p2p_host_wait_fraction": (
            host_wait_seconds / wall_seconds
            if wall_seconds > 0.0
            else None
        ),
        "process_cpu_seconds": cpu_seconds,
        "rank": int(rank),
        "repeat": int(repeat),
        "result_metrics": metrics,
        "seconds": wall_seconds,
        "static_matrix_cache": static_matrix_cache,
        "transport_plan_cache": transport_plan_cache,
        "transport_plan_commits": int(
            p2p.get("transport_plan_commits", 0)
        ),
        "transport_plan_hits": int(p2p.get("transport_plan_hits", 0)),
        "transport_plan_misses": int(p2p.get("transport_plan_misses", 0)),
        "transport_plan_rejections": int(
            p2p.get("transport_plan_rejections", 0)
        ),
    }
    return sample, summary


def _measure_distributed_configuration(
    circuit: Any,
    *,
    case: BenchmarkCase,
    threshold: float,
    rebalance_interval: int,
    rank: int,
    device: torch.device,
    device_index: int,
    warmup: int,
    repeats: int,
    gpu_monitor: _GpuMonitor,
) -> dict[str, Any]:
    _warmup_distributed(
        circuit,
        case=case,
        threshold=threshold,
        rebalance_interval=rebalance_interval,
        device=device,
        warmup=warmup,
    )
    local_samples: list[dict[str, Any]] = []
    representative_summary: dict[str, Any] | None = None
    for repeat in range(repeats):
        sample, summary = _measure_distributed_sample(
            circuit,
            case=case,
            threshold=threshold,
            rebalance_interval=rebalance_interval,
            rank=rank,
            device=device,
            device_index=device_index,
            repeat=repeat,
            gpu_monitor=gpu_monitor,
        )
        local_samples.append(sample)
        representative_summary = summary

    local_payload = {
        "rank": int(rank),
        "samples": local_samples,
        "representative_result_summary": representative_summary,
    }
    rank_payloads = _all_gather_json_object(local_payload)
    ordered_payloads = sorted(
        rank_payloads, key=lambda item: int(item["rank"])
    )
    if any(len(item["samples"]) != repeats for item in ordered_payloads):
        raise RuntimeError("rank sample count mismatch after all-gather")

    aggregate_samples: list[dict[str, Any]] = []
    wall_times: list[float] = []
    imbalance_fractions: list[float] = []
    for repeat in range(repeats):
        samples = [
            payload["samples"][repeat] for payload in ordered_payloads
        ]
        rank_walls = [float(sample["seconds"]) for sample in samples]
        max_wall = max(rank_walls)
        min_wall = min(rank_walls)
        slow_index = max(range(len(rank_walls)), key=rank_walls.__getitem__)
        imbalance = (
            (max_wall - min_wall) / max_wall
            if max_wall > 0.0
            else 0.0
        )
        wall_times.append(max_wall)
        imbalance_fractions.append(imbalance)
        aggregate_samples.append(
            {
                "communication_bytes_by_rank": [
                    int(sample["result_metrics"]["communication_bytes"])
                    for sample in samples
                ],
                "communication_messages_by_rank": [
                    int(sample["result_metrics"]["communication_messages"])
                    for sample in samples
                ],
                "descriptor_cache_entries_by_rank": [
                    int(sample["descriptor_cache_entries"])
                    for sample in samples
                ],
                "payload_only_message_count_by_rank": [
                    int(sample["payload_only_message_count"])
                    for sample in samples
                ],
                "p2p_host_wait_fraction_by_rank": [
                    sample["p2p_host_wait_fraction"] for sample in samples
                ],
                "p2p_host_wait_seconds_by_rank": [
                    float(sample["mps_p2p_stats"]["host_wait_seconds"])
                    for sample in samples
                ],
                "peak_allocated_bytes_by_rank": [
                    int(sample["memory"]["peak_allocated_bytes"])
                    for sample in samples
                ],
                "peak_reserved_bytes_by_rank": [
                    int(sample["memory"]["peak_reserved_bytes"])
                    for sample in samples
                ],
                "rank_wall_imbalance_fraction": imbalance,
                "rank_wall_seconds": rank_walls,
                "repeat": repeat,
                "slow_rank": int(samples[slow_index]["rank"]),
                "rebalance_check_count_by_rank": [
                    int(
                        sample["result_metrics"]["rebalance_check_count"]
                    )
                    for sample in samples
                ],
                "rebalance_count_by_rank": [
                    int(sample["result_metrics"]["rebalance_count"])
                    for sample in samples
                ],
                "transport_plan_cache_entry_count_by_rank": [
                    int(sample["transport_plan_cache"]["entry_count"])
                    for sample in samples
                ],
                "transport_plan_cache_plan_count_by_rank": [
                    int(sample["transport_plan_cache"]["plan_count"])
                    for sample in samples
                ],
                "transport_plan_commits_by_rank": [
                    int(sample["transport_plan_commits"])
                    for sample in samples
                ],
                "transport_plan_hits_by_rank": [
                    int(sample["transport_plan_hits"])
                    for sample in samples
                ],
                "transport_plan_misses_by_rank": [
                    int(sample["transport_plan_misses"])
                    for sample in samples
                ],
                "transport_plan_rejections_by_rank": [
                    int(sample["transport_plan_rejections"])
                    for sample in samples
                ],
                "wall_seconds": max_wall,
            }
        )

    rank_results: list[dict[str, Any]] = []
    for payload in ordered_payloads:
        samples = payload["samples"]
        walls = [float(sample["seconds"]) for sample in samples]
        cpu_times = [
            float(sample["process_cpu_seconds"]) for sample in samples
        ]
        host_waits = [
            float(sample["mps_p2p_stats"]["host_wait_seconds"])
            for sample in samples
        ]
        host_wait_fractions = [
            sample["p2p_host_wait_fraction"] for sample in samples
        ]
        peak_allocated = [
            int(sample["memory"]["peak_allocated_bytes"])
            for sample in samples
        ]
        peak_reserved = [
            int(sample["memory"]["peak_reserved_bytes"])
            for sample in samples
        ]
        matrix_cache_hits = [
            int(sample["static_matrix_cache"]["hits"])
            for sample in samples
        ]
        matrix_cache_misses = [
            int(sample["static_matrix_cache"]["misses"])
            for sample in samples
        ]
        transport_plan_plan_counts = [
            int(sample["transport_plan_cache"]["plan_count"])
            for sample in samples
        ]
        transport_plan_entry_counts = [
            int(sample["transport_plan_cache"]["entry_count"])
            for sample in samples
        ]
        transport_plan_commits = [
            int(sample["transport_plan_commits"]) for sample in samples
        ]
        transport_plan_hits = [
            int(sample["transport_plan_hits"]) for sample in samples
        ]
        transport_plan_misses = [
            int(sample["transport_plan_misses"]) for sample in samples
        ]
        transport_plan_rejections = [
            int(sample["transport_plan_rejections"]) for sample in samples
        ]
        rebalance_checks = [
            int(sample["result_metrics"]["rebalance_check_count"])
            for sample in samples
        ]
        rebalances = [
            int(sample["result_metrics"]["rebalance_count"])
            for sample in samples
        ]
        payload_only_message_counts = [
            int(sample["payload_only_message_count"]) for sample in samples
        ]
        rank_results.append(
            {
                "descriptor_cache_entries": [
                    int(sample["descriptor_cache_entries"])
                    for sample in samples
                ],
                "max_peak_allocated_bytes": max(peak_allocated),
                "max_peak_reserved_bytes": max(peak_reserved),
                "p2p_host_wait_fraction": _summary(host_wait_fractions),
                "p2p_host_wait_seconds": _summary(host_waits),
                "payload_only_message_count": _summary(
                    payload_only_message_counts
                ),
                "process_cpu_seconds": _summary(cpu_times),
                "rank": int(payload["rank"]),
                "rebalance_check_count": _summary(rebalance_checks),
                "rebalance_count": _summary(rebalances),
                "representative_result_summary": payload[
                    "representative_result_summary"
                ],
                "samples": samples,
                "static_matrix_cache_hits": _summary(matrix_cache_hits),
                "static_matrix_cache_misses": _summary(matrix_cache_misses),
                "transport_plan_cache_entry_count": _summary(
                    transport_plan_entry_counts
                ),
                "transport_plan_cache_plan_count": _summary(
                    transport_plan_plan_counts
                ),
                "transport_plan_commits": _summary(transport_plan_commits),
                "transport_plan_hits": _summary(transport_plan_hits),
                "transport_plan_misses": _summary(transport_plan_misses),
                "transport_plan_rejections": _summary(
                    transport_plan_rejections
                ),
                "wall_seconds": _summary(walls),
            }
        )

    return {
        "configuration": {
            "cutoff": 0.0,
            "dtype": "complex64",
            "rebalance_interval": int(rebalance_interval),
            "rebalance_threshold": _threshold_json(threshold),
            "repeats": int(repeats),
            "warmup": int(warmup),
        },
        "cross_rank": {
            "rank_wall_imbalance_fraction": _summary(
                imbalance_fractions
            ),
            "samples": aggregate_samples,
            "slow_rank_counts": dict(
                sorted(
                    Counter(
                        str(sample["slow_rank"])
                        for sample in aggregate_samples
                    ).items()
                )
            ),
            "wall_seconds": _summary(wall_times),
        },
        "rank_results": rank_results,
        "rebalance_interval_label": f"interval-{int(rebalance_interval)}",
        "threshold_label": _threshold_label(threshold),
        "timing": _summary(wall_times),
    }


def _measure_single_reference(
    circuit: Any,
    *,
    case: BenchmarkCase,
    device: torch.device,
    device_index: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    with _pinned_environment(SINGLE_REFERENCE_ENVIRONMENT):
        for _ in range(warmup):
            with torch.no_grad():
                state = run_mps(
                    circuit,
                    device=device,
                    dtype=DTYPE,
                    max_bond=case.max_bond,
                    cutoff=0.0,
                    fuse_single_qubit=False,
                )
            torch.cuda.synchronize(device)
            del state

        samples: list[dict[str, Any]] = []
        representative_state: dict[str, Any] | None = None
        for repeat in range(repeats):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device_index)
            allocator_before = _allocator_snapshot(device_index)
            started = time.perf_counter()
            cpu_started = time.process_time()
            with torch.no_grad():
                state = run_mps(
                    circuit,
                    device=device,
                    dtype=DTYPE,
                    max_bond=case.max_bond,
                    cutoff=0.0,
                    fuse_single_qubit=False,
                )
            torch.cuda.synchronize(device)
            finished = time.perf_counter()
            cpu_seconds = time.process_time() - cpu_started
            wall_seconds = finished - started
            memory = _memory_measurements(
                device_index,
                allocated_before=allocator_before["allocated_bytes"],
                reserved_before=allocator_before["reserved_bytes"],
            )
            representative_state = _single_state_metrics(state)
            del state
            samples.append(
                {
                    "memory": memory,
                    "process_cpu_seconds": cpu_seconds,
                    "repeat": int(repeat),
                    "seconds": wall_seconds,
                    "state": representative_state,
                }
            )

    wall_times = [float(sample["seconds"]) for sample in samples]
    return {
        "environment": {
            **SINGLE_REFERENCE_ENVIRONMENT,
            "fuse_single_qubit": False,
            "invocation": "rank_0_only",
        },
        "max_peak_allocated_bytes": max(
            int(sample["memory"]["peak_allocated_bytes"])
            for sample in samples
        ),
        "max_peak_reserved_bytes": max(
            int(sample["memory"]["peak_reserved_bytes"])
            for sample in samples
        ),
        "repeats": int(repeats),
        "representative_state": representative_state,
        "samples": samples,
        "timing": _summary(wall_times),
        "warmup": int(warmup),
    }


def _run_single_reference_stage(
    circuit: Any,
    *,
    case: BenchmarkCase,
    rank: int,
    device: torch.device,
    device_index: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any] | None:
    dist.barrier()
    record: dict[str, Any] | None = None
    if rank == 0:
        record = _measure_single_reference(
            circuit,
            case=case,
            device=device,
            device_index=device_index,
            warmup=warmup,
            repeats=repeats,
        )
    dist.barrier()
    return record


def _profile_distributed_once(
    circuit: Any,
    *,
    case: BenchmarkCase,
    threshold: float,
    rebalance_interval: int,
    rank: int,
    device: torch.device,
    device_index: int,
    top: int,
) -> dict[str, Any]:
    # The profiled pass must measure the trained transport-plan path when the
    # configuration admits a stable plan. A finite threshold that rebalances on
    # every run remains on the cold path, and the metadata records that.
    _warmup_distributed(
        circuit,
        case=case,
        threshold=threshold,
        rebalance_interval=rebalance_interval,
        device=device,
        warmup=1,
    )
    dist.barrier()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device_index)
    reset_mps_p2p_stats()

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    ) as profiler:
        profiler_started = time.perf_counter()
        with torch.no_grad():
            with torch.profiler.record_function(
                "flagquantum::distributed_forward"
            ):
                result = execute_torch_distributed_mps_forward(
                    circuit,
                    device=device,
                    dtype=DTYPE,
                    max_bond=case.max_bond,
                    cutoff=0.0,
                    rebalance_threshold=threshold,
                    rebalance_interval=rebalance_interval,
                )
            torch.cuda.synchronize(device)
        profiler_elapsed = time.perf_counter() - profiler_started

    summary = result.summary()
    metrics = _result_metrics(summary)
    p2p = mps_p2p_stats()
    transport_plan_cache = mps_forward_transport_plan_cache_stats(
        getattr(circuit, "_backend_programs", None)
    )
    static_matrix_cache = _static_matrix_cache_stats(circuit)
    transport_plan_hits = int(p2p.get("transport_plan_hits", 0))
    transport_plan_misses = int(p2p.get("transport_plan_misses", 0))
    profile_execution_path = (
        "hot"
        if int(transport_plan_cache["plan_count"]) > 0
        and transport_plan_hits > 0
        and transport_plan_misses == 0
        and int(summary["rebalance_count"]) == 0
        else "cold"
    )
    metadata = {
        "case": case.name,
        "descriptor_cache_entries": int(
            mps_static_descriptor_cache_entries()
        ),
        "mps_p2p_stats": p2p,
        "payload_only_message_count": int(
            p2p.get("payload_only_message_count", 0)
        ),
        "profile_execution_path": profile_execution_path,
        "rank": int(rank),
        "rebalance_check_count": int(
            summary.get("rebalance_check_count", 0)
        ),
        "rebalance_count": int(summary["rebalance_count"]),
        "rebalance_interval": int(rebalance_interval),
        "rebalance_policy": summary.get("rebalance_policy"),
        "result_metrics": metrics,
        "static_matrix_cache": static_matrix_cache,
        "threshold": _threshold_json(threshold),
        "transport_plan_cache": transport_plan_cache,
        "transport_plan_commits": int(
            p2p.get("transport_plan_commits", 0)
        ),
        "transport_plan_hits": transport_plan_hits,
        "transport_plan_misses": transport_plan_misses,
        "transport_plan_rejections": int(
            p2p.get("transport_plan_rejections", 0)
        ),
    }
    del result
    payload = _profiler_payload(
        profiler,
        elapsed_seconds=profiler_elapsed,
        metadata=metadata,
        top=top,
    )
    payload["rank"] = int(rank)
    return payload


def _attach_comparisons(
    case_record: dict[str, Any],
    *,
    single_reference: dict[str, Any] | None,
) -> None:
    if single_reference is not None:
        single_median = float(single_reference["timing"]["median"])
        for run in case_record["runs"]:
            distributed_median = float(run["timing"]["median"])
            ratio = (
                distributed_median / single_median
                if single_median > 0.0
                else None
            )
            run["comparison_to_single"] = {
                "difference_seconds": (
                    distributed_median - single_median
                ),
                "distributed_median_seconds": distributed_median,
                "distributed_to_single_median_ratio": ratio,
                "single_median_seconds": single_median,
            }

    runs = case_record["runs"]
    infinite_run = next(
        (
            run
            for run in runs
            if math.isinf(float(run["configuration"]["rebalance_threshold"]))
            if isinstance(
                run["configuration"]["rebalance_threshold"], float
            )
        ),
        None,
    )
    if infinite_run is None:
        infinite_run = next(
            (
                run
                for run in runs
                if run["configuration"]["rebalance_threshold"] == "inf"
            ),
            None,
        )
    finite_run = next(
        (
            run
            for run in runs
            if isinstance(
                run["configuration"]["rebalance_threshold"], float
            )
            and math.isfinite(
                float(run["configuration"]["rebalance_threshold"])
            )
        ),
        None,
    )
    if infinite_run is None or finite_run is None:
        case_record["rebalance_ab"] = None
        return

    finite_median = float(finite_run["timing"]["median"])
    infinite_median = float(infinite_run["timing"]["median"])
    delta = infinite_median - finite_median
    case_record["rebalance_ab"] = {
        "finite_run_label": finite_run["threshold_label"],
        "finite_threshold": finite_run["configuration"][
            "rebalance_threshold"
        ],
        "infinite_minus_finite_median_seconds": delta,
        "infinite_minus_finite_percent_of_finite_median": (
            100.0 * delta / finite_median
            if finite_median > 0.0
            else None
        ),
        "infinite_run_label": infinite_run["threshold_label"],
        "infinite_threshold": "inf",
        "infinite_to_finite_median_ratio": (
            infinite_median / finite_median
            if finite_median > 0.0
            else None
        ),
        "infinite_threshold_median_seconds": infinite_median,
        "finite_threshold_median_seconds": finite_median,
    }


def _attach_rebalance_interval_ab(
    case_record: dict[str, Any],
    *,
    baseline_threshold: float,
    baseline_interval: int,
) -> None:
    finite_runs = [
        run
        for run in case_record["runs"]
        if isinstance(
            run["configuration"]["rebalance_threshold"], (int, float)
        )
        and math.isfinite(
            float(run["configuration"]["rebalance_threshold"])
        )
    ]
    intervals = {
        int(run["configuration"]["rebalance_interval"])
        for run in finite_runs
    }
    if len(intervals) < 2:
        case_record["rebalance_interval_ab"] = None
        return

    baseline_run = next(
        (
            run
            for run in finite_runs
            if float(run["configuration"]["rebalance_threshold"])
            == float(baseline_threshold)
            and int(run["configuration"]["rebalance_interval"])
            == int(baseline_interval)
        ),
        finite_runs[0],
    )
    baseline_median = float(baseline_run["timing"]["median"])
    comparisons: list[dict[str, Any]] = []
    for run in finite_runs:
        median = float(run["timing"]["median"])
        delta = median - baseline_median
        comparisons.append(
            {
                "delta_seconds": delta,
                "interval": int(
                    run["configuration"]["rebalance_interval"]
                ),
                "median_seconds": median,
                "ratio_to_baseline_interval": (
                    median / baseline_median
                    if baseline_median > 0.0
                    else None
                ),
                "relative_change_percent": (
                    100.0 * delta / baseline_median
                    if baseline_median > 0.0
                    else None
                ),
                "threshold": run["configuration"][
                    "rebalance_threshold"
                ],
            }
        )
    case_record["rebalance_interval_ab"] = {
        "baseline_interval": int(baseline_interval),
        "baseline_median_seconds": baseline_median,
        "baseline_threshold": _threshold_json(baseline_threshold),
        "comparisons": comparisons,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="nccl")
    parser.add_argument("--expected-world-size", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="smoke",
    )
    parser.add_argument(
        "--family",
        choices=("all", "mixed", "tfim"),
        default="all",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help=(
            "restrict to a case name, shape id, or nxd xb notation; "
            "may be repeated"
        ),
    )
    parser.add_argument(
        "--rebalance-threshold",
        type=_parse_threshold,
        default=DEFAULT_BASELINE_THRESHOLD,
        help="baseline threshold; use 'inf' to disable rebalance",
    )
    parser.add_argument(
        "--rebalance-ab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="A/B selected critical shapes between baseline and inf",
    )
    parser.add_argument(
        "--rebalance-interval",
        type=_parse_positive_int,
        default=DEFAULT_REBALANCE_INTERVAL,
        help="check rebalance every N adjacent two-site gates",
    )
    parser.add_argument(
        "--rebalance-interval-ab",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "A/B selected critical shapes across rebalance intervals "
            f"{REBALANCE_INTERVAL_AB_CANDIDATES}"
        ),
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--profile-case",
        default="mixed_16q_d32_b64",
    )
    parser.add_argument(
        "--profile-rebalance-threshold",
        type=_parse_threshold,
        default=None,
        help=(
            "rebalance threshold for the torch.profiler pass; "
            "omit to inherit the baseline threshold"
        ),
    )
    parser.add_argument(
        "--profile-rebalance-interval",
        type=_parse_positive_int,
        default=None,
        help=(
            "rebalance interval for the torch.profiler pass; "
            "omit to inherit the baseline interval"
        ),
    )
    parser.add_argument(
        "--no-profiler",
        action="store_true",
        dest="skip_profiler",
    )
    parser.add_argument(
        "--no-single-reference",
        action="store_true",
        dest="skip_single_reference",
    )
    parser.add_argument("--profile-top", type=int, default=30)
    parser.add_argument("--session-label", default="")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if args.expected_world_size not in {2, 4}:
        raise SystemExit("P3 distributed profiling supports 2 or 4 ranks")
    if args.timeout_seconds <= 0:
        raise SystemExit("timeout must be positive")
    if args.warmup < 0:
        raise SystemExit("warmup must be non-negative")
    if args.repeats <= 0:
        raise SystemExit("repeats must be positive")
    if args.profile_top <= 0:
        raise SystemExit("profile-top must be positive")


def _choose_profile_case(
    cases: Sequence[BenchmarkCase], requested: str
) -> BenchmarkCase:
    for case in cases:
        if requested in {case.name, case.shape_id}:
            return case
    return cases[-1]


def main() -> None:
    args = _parse_args()
    _validate_args(args)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for distributed MPS profiling")

    local_rank = int(
        os.environ.get(
            "LOCAL_RANK",
            str(int(os.environ.get("RANK", "0"))),
        )
    )
    torch.cuda.set_device(local_rank)
    device_index = int(torch.cuda.current_device())
    device = torch.device("cuda", device_index)

    dist.init_process_group(
        backend=args.backend,
        timeout=timedelta(seconds=args.timeout_seconds),
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    gpu_monitor: _GpuMonitor | None = None
    succeeded = False
    try:
        if world_size != args.expected_world_size:
            raise RuntimeError(
                f"expected {args.expected_world_size} ranks, got {world_size}"
            )

        environment_before = _runtime_environment_snapshot()
        cases = _select_cases(args)
        profile_case = _choose_profile_case(cases, args.profile_case)
        baseline_threshold = float(args.rebalance_threshold)
        baseline_interval = int(args.rebalance_interval)
        profile_threshold = (
            baseline_threshold
            if args.profile_rebalance_threshold is None
            else float(args.profile_rebalance_threshold)
        )
        profile_interval = (
            baseline_interval
            if args.profile_rebalance_interval is None
            else int(args.profile_rebalance_interval)
        )
        profile_threshold_explicit = (
            args.profile_rebalance_threshold is not None
        )
        profile_interval_explicit = (
            args.profile_rebalance_interval is not None
        )
        alternative_threshold = (
            float("inf")
            if math.isfinite(baseline_threshold)
            else DEFAULT_BASELINE_THRESHOLD
        )

        rank_devices = _all_gather_json_object(
            _device_record(device, rank, local_rank)
        )
        dist.barrier()
        route_warmup_started = time.perf_counter()
        route_warmup_seconds = warmup_mps_neighbor_communicators(device)
        torch.cuda.synchronize(device)
        dist.barrier()
        route_warmup_records = _all_gather_json_object(
            {
                "rank": int(rank),
                "seconds": float(route_warmup_seconds),
            }
        )

        host_before = _host_snapshot()
        gpu_monitor = _GpuMonitor(device_index)
        gpu_monitor.start()
        case_records: list[dict[str, Any]] = []

        with _pinned_environment(DISTRIBUTED_ENVIRONMENT):
            for case_index, case in enumerate(cases, start=1):
                if rank == 0:
                    print(
                        f"[{case_index}/{len(cases)}] {case.name}",
                        flush=True,
                    )
                gates, circuit = _build_case_inputs(case, device)
                configurations = [
                    (baseline_threshold, baseline_interval)
                ]
                if (
                    args.rebalance_ab
                    and case.shape in CRITICAL_SHAPES
                    and alternative_threshold != baseline_threshold
                ):
                    configurations.append(
                        (alternative_threshold, baseline_interval)
                    )
                if (
                    args.rebalance_interval_ab
                    and case.shape in CRITICAL_SHAPES
                ):
                    finite_threshold = (
                        baseline_threshold
                        if math.isfinite(baseline_threshold)
                        else alternative_threshold
                    )
                    for interval in REBALANCE_INTERVAL_AB_CANDIDATES:
                        candidate = (finite_threshold, int(interval))
                        if candidate not in configurations:
                            configurations.append(candidate)

                runs: list[dict[str, Any]] = []
                for threshold, rebalance_interval in configurations:
                    run_record = _measure_distributed_configuration(
                        circuit,
                        case=case,
                        threshold=threshold,
                        rebalance_interval=rebalance_interval,
                        rank=rank,
                        device=device,
                        device_index=device_index,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        gpu_monitor=gpu_monitor,
                    )
                    runs.append(run_record)
                    if rank == 0:
                        print(
                            "  "
                            f"threshold={run_record['threshold_label']} "
                            f"interval={rebalance_interval} "
                            f"wall_median_ms="
                            f"{1000.0 * run_record['timing']['median']:.3f}",
                            flush=True,
                        )

                single_reference = None
                if not args.skip_single_reference:
                    single_reference = _run_single_reference_stage(
                        circuit,
                        case=case,
                        rank=rank,
                        device=device,
                        device_index=device_index,
                        warmup=args.warmup,
                        repeats=args.repeats,
                    )
                dist.barrier()
                if rank == 0:
                    case_record = {
                        "family": case.family,
                        "gate_count": len(gates),
                        "max_bond": case.max_bond,
                        "name": case.name,
                        "n_qubits": case.n_qubits,
                        "parameters": {
                            "batch_size": BATCH_SIZE,
                            "cutoff": 0.0,
                            "depth": case.depth,
                            "dtype": "complex64",
                            "family": case.family,
                            "max_bond": case.max_bond,
                            "n_qubits": case.n_qubits,
                        },
                        "rebalance_ab": None,
                        "rebalance_interval_ab": None,
                        "runs": runs,
                        "single_reference": single_reference,
                    }
                    _attach_comparisons(
                        case_record,
                        single_reference=single_reference,
                    )
                    _attach_rebalance_interval_ab(
                        case_record,
                        baseline_threshold=baseline_threshold,
                        baseline_interval=baseline_interval,
                    )
                    case_records.append(case_record)
                del circuit

            profiler_payloads: list[dict[str, Any]] | None = None
            if not args.skip_profiler:
                profile_case_record = next(
                    case for case in cases if case.name == profile_case.name
                )
                _, profile_circuit = _build_case_inputs(
                    profile_case_record, device
                )
                local_profile = _profile_distributed_once(
                    profile_circuit,
                    case=profile_case_record,
                    threshold=profile_threshold,
                    rebalance_interval=profile_interval,
                    rank=rank,
                    device=device,
                    device_index=device_index,
                    top=args.profile_top,
                )
                gathered_profiles = _all_gather_json_object(local_profile)
                profiler_payloads = sorted(
                    gathered_profiles,
                    key=lambda item: int(item["rank"]),
                )
                execution_paths = {
                    str(payload["metadata"]["profile_execution_path"])
                    for payload in profiler_payloads
                }
                profile_thresholds = {
                    payload["metadata"]["threshold"]
                    for payload in profiler_payloads
                }
                profile_intervals = {
                    int(payload["metadata"]["rebalance_interval"])
                    for payload in profiler_payloads
                }
                if execution_paths != {"hot"} and execution_paths != {"cold"}:
                    raise RuntimeError(
                        "profiler execution path disagrees across ranks: "
                        f"{sorted(execution_paths)}"
                    )
                if profile_thresholds != {
                    _threshold_json(profile_threshold)
                }:
                    raise RuntimeError(
                        "profiler rebalance threshold disagrees across ranks: "
                        f"{profile_thresholds}"
                    )
                if profile_intervals != {profile_interval}:
                    raise RuntimeError(
                        "profiler rebalance interval disagrees across ranks: "
                        f"{profile_intervals}"
                    )
                del profile_circuit

        host_after = _host_snapshot()
        gpu_monitor.stop()
        gpu_telemetry = _all_gather_json_object(
            {"rank": int(rank), **gpu_monitor.overall_summary()}
        )
        host_telemetry = _all_gather_json_object(
            {
                "after": host_after,
                "before": host_before,
                "cgroup_cpu_delta": _counter_delta(
                    host_before["cgroup_cpu_stat"],
                    host_after["cgroup_cpu_stat"],
                ),
                "rank": int(rank),
            }
        )
        environment_after = _runtime_environment_snapshot()

        if rank == 0:
            profiler_section = None
            profile_execution_path = None
            if profiler_payloads is not None:
                profile_execution_path = str(
                    profiler_payloads[0]["metadata"][
                        "profile_execution_path"
                    ]
                )
                profiler_section = {
                    "case": profile_case.name,
                    "profile_execution_path": profile_execution_path,
                    "rank_payloads": profiler_payloads,
                    "rebalance_threshold": _threshold_json(
                        profile_threshold
                    ),
                    "rebalance_interval": profile_interval,
                }
            report = {
                "argv": sys.argv,
                "benchmark": "mps_forward_distributed_profile",
                "cases": case_records,
                "command": sys.argv,
                "configuration": {
                    "baseline_rebalance_threshold": _threshold_json(
                        baseline_threshold
                    ),
                    "baseline_rebalance_interval": baseline_interval,
                    "batch_size": BATCH_SIZE,
                    "cutoff": 0.0,
                    "dtype": "complex64",
                    "expected_world_size": args.expected_world_size,
                    "family": args.family,
                    "mode": args.mode,
                    "profile_case": (
                        None
                        if args.skip_profiler
                        else profile_case.name
                    ),
                    "profile_execution_path": profile_execution_path,
                    "profile_rebalance_interval": profile_interval,
                    "profile_rebalance_interval_explicit": (
                        profile_interval_explicit
                    ),
                    "profile_rebalance_threshold": _threshold_json(
                        profile_threshold
                    ),
                    "profile_rebalance_threshold_explicit": (
                        profile_threshold_explicit
                    ),
                    "rebalance_ab": bool(args.rebalance_ab),
                    "rebalance_interval_ab": bool(
                        args.rebalance_interval_ab
                    ),
                    "repeats": args.repeats,
                    "selected_cases": [case.name for case in cases],
                    "single_reference_enabled": (
                        not args.skip_single_reference
                    ),
                    "warmup": args.warmup,
                },
                "distributed_environment_policy": (
                    dict(DISTRIBUTED_ENVIRONMENT)
                ),
                "environment_after": environment_after,
                "environment_before": environment_before,
                "evidence_class": EVIDENCE_CLASS,
                "execution": {
                    "backend": args.backend,
                    "purpose": (
                        "distributed_pure_forward_timing_and_profile"
                    ),
                    "rank_local_executor": (
                        "eager_rank_local_mps_forward_v1"
                    ),
                    "timing_recorded": True,
                    "validation_gather_in_timing": False,
                    "world_size": world_size,
                },
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "git": _git_metadata(),
                "gpu_telemetry": gpu_telemetry,
                "host_telemetry": host_telemetry,
                "hostname": platform.node(),
                "neighbor_communicator_warmup": sorted(
                    route_warmup_records,
                    key=lambda item: int(item["rank"]),
                ),
                "non_release_evidence": True,
                "notes": {
                    "output_materialization": (
                        "The timed executor returns rank-owned MPS state; "
                        "no full MPS reconstruction or dense materialization "
                        "occurs inside the timed boundary."
                    ),
                    "profiler": (
                        "torch.profiler diagnostics are a separate pass and "
                        "their elapsed time is not used in timing statistics."
                    ),
                    "single_reference": (
                        "Only rank 0 executes the pinned single-rank reference "
                        "while non-zero ranks wait at an outer barrier."
                    ),
                    "timing": (
                        "Each sample is bounded by per-rank barrier and CUDA "
                        "synchronize. Cross-rank wall time is the maximum "
                        "per-rank elapsed time for the same sample index."
                    ),
                },
                "platform": {
                    "machine": platform.machine(),
                    "release": platform.release(),
                    "system": platform.system(),
                },
                "profile_execution_path": profile_execution_path,
                "rank_devices": rank_devices,
                "release_gate_allowed": False,
                "runtime": _runtime_versions(),
                "scalability_claim_allowed": False,
                "schema": SCHEMA,
                "session_label": args.session_label or None,
                "single_reference_environment_policy": {
                    **SINGLE_REFERENCE_ENVIRONMENT,
                    "fuse_single_qubit": False,
                },
                "source_sha256": _source_hashes(),
                "torch_profiler": profiler_section,
                "training_claim_allowed": False,
            }
            safe_report = _json_safe(report)
            for case_record in safe_report["cases"]:
                _attach_json_consistency_checks(case_record)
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
            succeeded = True

        success_box = [succeeded]
        dist.broadcast_object_list(success_box, src=0)
        succeeded = bool(success_box[0])
    finally:
        if gpu_monitor is not None:
            try:
                gpu_monitor.stop()
            except Exception:
                pass
        if dist.is_initialized():
            dist.destroy_process_group()

    if not succeeded:
        raise SystemExit(1)


def _attach_json_consistency_checks(case_record: dict[str, Any]) -> None:
    """Add non-gating host-side diagnostics after JSON normalization."""

    for run in case_record["runs"]:
        rank_results = run["rank_results"]
        if not rank_results:
            continue
        representative_checks = []
        for rank_result in rank_results:
            summary = rank_result["representative_result_summary"]
            representative_checks.append(
                {
                    "full_mps_reconstruction_count": int(
                        summary["full_mps_reconstruction_count"]
                    ),
                    "full_state_materialization": bool(
                        summary["full_state_materialization"]
                    ),
                    "rank": int(summary["rank"]),
                    "scalability_claim_allowed": bool(
                        summary["scalability_claim_allowed"]
                    ),
                }
            )
        run["representative_consistency_checks"] = (
            representative_checks
        )
        sample_walls = [
            float(sample["wall_seconds"])
            for sample in run["cross_rank"]["samples"]
        ]
        run["cross_rank"]["wall_seconds"]["relative_range"] = (
            _relative_range(sample_walls)
        )
        for rank_result in rank_results:
            rank_walls = [
                float(sample["seconds"])
                for sample in rank_result["samples"]
            ]
            rank_result["wall_seconds"]["relative_range"] = (
                _relative_range(rank_walls)
            )


if __name__ == "__main__":
    main()
