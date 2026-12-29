#!/usr/bin/env python3
"""Measure one world size of the fixed-workload MPS pure-forward suite.

Launch one invocation per world size with ``torchrun``. Each artifact contains
rank-level measurements for the primary fixed circuit, independent complex128
accuracy checks for every manifest case, memory and ownership evidence, and a
partitioned account of boundary, rebalance, canonicalization, and CUDA IPC or
NCCL point-to-point traffic.

Pass ``--mps-switches clean`` to both the runner and report builder to measure
dispatch without MPS environment overrides. This keeps the frozen workload,
including disabled rebalancing. It does not measure all executor defaults.

Only one complete forward call, including automatic transport drain and CUDA
synchronization, is timed. Reference evolution, validation gathers, statistics,
and JSON serialization happen outside the timed region.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import platform
import socket
import statistics
import sys
import time
import traceback
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.mps_cuda_ipc_full_forward import (  # noqa: E402
    _assert_transport_accounting,
    _exchange_stats,
    _exchange_stats_difference,
    _expected_transport_accounting,
    _link_stats,
    _link_stats_difference,
    _make_circuit_ir,
    _result_accounting,
    _run_forward,
    _transport_stats,
    _transport_stats_difference,
)
from benchmarks.mps_forward_scaling_core import (  # noqa: E402
    CircuitCase,
    compare_candidate_to_reference,
    compute_reference_state,
    gate_digest,
    gates_for,
    load_manifest,
    manifest_sha256,
    precision_cases,
    precision_cases_for_world,
    primary_case,
    reference_metadata,
)
from flagquantum.runtime.executors.mps.cuda_ipc_bootstrap import (  # noqa: E402
    CudaIpcSession,
    CudaIpcTransportConfig,
    bootstrap_cuda_ipc_local_exchange,
    discover_local_cuda_devices,
)
from flagquantum.runtime.executors.mps.cuda_ipc_p2p import (  # noqa: E402
    CUDA_IPC_TENSOR_PRIMITIVE,
)
from flagquantum.runtime.executors.mps.deferred_nccl_p2p import (  # noqa: E402
    DEFERRED_NCCL_TENSOR_PRIMITIVE,
    DeferredNcclMPSTensorTransport,
)
from flagquantum.runtime.executors.mps.forward import (  # noqa: E402
    gather_mps_for_validation,
)
from flagquantum.runtime.executors.mps.p2p_transport import (  # noqa: E402
    TORCH_DISTRIBUTED_P2P,
    TORCH_DISTRIBUTED_P2P_PRIMITIVE,
    MPSTensorTransport,
)
from flagquantum.runtime.executors.mps.transport import (  # noqa: E402
    warmup_mps_neighbor_communicators,
)
from flagquantum.simulation.mps.factorization import (  # noqa: E402
    mps_gram_eigh_stats,
    mps_svd_fallback_stats,
    reset_mps_gram_eigh_stats,
    reset_mps_svd_fallback_stats,
)
from flagquantum.simulation.mps.models import (  # noqa: E402
    MPS_SVD_DRIVERS,
)

SCHEMA = "flagquantum.mps_forward_strong_scaling.artifact.v1"
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parent / "manifests" / "mps_forward_strong_scaling_v1.json"
)
TRANSPORT_MODES = ("nccl", "cuda-ipc", "cuda-ipc-deferred-nccl")
TRANSPORT_COMMUNICATION_SCOPES = {
    "nccl": "torch_distributed_nccl_point_to_point",
    "cuda-ipc": ("same_host_cuda_ipc_with_cross_host_torch_distributed_nccl_fallback"),
    "cuda-ipc-deferred-nccl": (
        "same_host_cuda_ipc_with_cross_host_deferred_nccl_fallback"
    ),
}
MEASURED_MPS_ENVIRONMENT = {
    "FQ_MPS_AUTO": "1",
    "FQ_TRITON_MPS_QR_RECOVERY": "1",
}
MPS_ENVIRONMENT_PREFIXES = ("FQ_MPS_", "FQ_TRITON_MPS_")
FACTORIZATION_STATS_SCOPE = "primary_warmup_and_measured_iterations"
# Reported by ``CudaIpcMPSTensorTransport`` when its routes carried no
# point-to-point tensor traffic during the measured forward call.
_NO_POINT_TO_POINT_TRANSFER_PRIMITIVE = "no_point_to_point_transfer"

_EXECUTION_SUMMARY_FIELDS = (
    "executor",
    "state_mode",
    "distribution_semantics",
    "backend",
    "world_size",
    "local_world_size",
    "node_count",
    "rank",
    "rank_placement",
    "rank_ownership",
    "local_gate_count",
    "boundary_gate_count",
    "boundary_messages",
    "boundary_bytes",
    "rebalance_messages",
    "rebalance_bytes",
    "rebalance_count",
    "partition_history",
    "bond_dimensions",
    "orthogonality_center",
    "mixed_canonical_residual",
    "state_norms",
    "communication_messages",
    "communication_bytes",
    "communication_primitive",
    "collective_communication_backend",
    "instruction_schedule",
    "local_tensor_bytes_by_rank",
    "canonicalization_messages_by_rank",
    "canonicalization_bytes_by_rank",
    "canonicalization_temporary_bytes_by_rank",
    "truncation_error",
    "truncation_semantics",
    "full_mps_reconstruction_count",
    "full_state_materialization",
    "scalability_claim_allowed",
    "blockers",
)


def _mps_environment_snapshot() -> dict[str, str]:
    return {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith(MPS_ENVIRONMENT_PREFIXES)
    }


def _valid_switches(value: Any, *, clean: bool) -> bool:
    if not isinstance(value, dict):
        return False
    if clean:
        return not value
    return bool(value) and all(
        isinstance(key, str)
        and key.startswith(MPS_ENVIRONMENT_PREFIXES)
        and isinstance(item, str)
        for key, item in value.items()
    )


def add_switch_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mps-switches",
        choices=("pinned", "clean"),
        default="pinned",
        help="Use the historical pinned switches or clear all MPS overrides.",
    )


def configure_measured_environment(profile: str = "pinned") -> dict[str, str]:
    """Pin the measured MPS switches instead of inheriting shell state."""
    if profile not in ("pinned", "clean"):
        raise ValueError("unknown MPS switch profile")
    for key in list(os.environ):
        if key.startswith(MPS_ENVIRONMENT_PREFIXES):
            del os.environ[key]
    if profile == "pinned":
        os.environ.update(MEASURED_MPS_ENVIRONMENT)
    return _mps_environment_snapshot()


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


@functools.lru_cache(maxsize=64)
def _expected_gate_summary(case: CircuitCase) -> tuple[int, str]:
    gates = gates_for(case)
    return len(gates), gate_digest(gates)


def _nonnegative_int_sequence(
    value: Any,
    *,
    length: int,
    label: str,
) -> list[int]:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must contain {length} entries")
    result: list[int] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{label}[{index}] must be a non-negative integer")
        result.append(item)
    return result


def _nonnegative_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _positive_int_value(value: Any, *, label: str) -> int:
    parsed = _nonnegative_int(value, label=label)
    if parsed == 0:
        raise ValueError(f"{label} must be positive")
    return parsed


def _finite_nonnegative_number(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_switch_argument(parser)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--transport", choices=TRANSPORT_MODES, default="nccl")
    parser.add_argument("--slot-count", type=_positive_int, default=2)
    parser.add_argument("--slot-bytes", type=_positive_int, default=1024 * 1024)
    parser.add_argument(
        "--max-tensor-bytes",
        type=_positive_int,
        default=64 * 1024 * 1024,
    )
    parser.add_argument("--timeout-seconds", type=_positive_float, default=120.0)
    parser.add_argument(
        "--setup-timeout-seconds",
        type=_positive_float,
        default=120.0,
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def _finite_positive_samples(samples: Any, *, expected: int, label: str) -> list[float]:
    if not isinstance(samples, list) or len(samples) != expected:
        raise ValueError(f"{label} must have {expected} samples")
    normalized: list[float] = []
    for index, value in enumerate(samples):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label}[{index}] must be a number")
        parsed = float(value)
        if not math.isfinite(parsed) or parsed <= 0.0:
            raise ValueError(f"{label}[{index}] must be finite and positive")
        normalized.append(parsed)
    return normalized


def _execution_summary(summary: dict[str, Any]) -> dict[str, Any]:
    selected = {field: summary[field] for field in _EXECUTION_SUMMARY_FIELDS}
    selected["layer_drain_count"] = int(
        summary["forward_tensor_lifetime"]["layer_drain_count"]
    )
    selected["gate_matrix_materialization"] = str(
        summary["forward_tensor_lifetime"]["gate_matrix_materialization"]
    )
    selected["layer_cache_empty_at_return"] = bool(
        summary["forward_tensor_lifetime"]["layer_cache_empty_at_return"]
    )
    return selected


def _session_links(session: CudaIpcSession | None) -> dict[int, dict[str, int]]:
    return {} if session is None else _link_stats(session)


def _session_exchanges(
    session: CudaIpcSession | None,
) -> dict[int, dict[str, float | int]]:
    return {} if session is None else _exchange_stats(session)


def _timed_forward_once(
    ir: Any,
    *,
    transport_mode: str,
    case: CircuitCase,
    rank: int,
    device: torch.device,
    session: CudaIpcSession | None,
    selected_transport: MPSTensorTransport,
    single_host: bool,
    expected_ipc_peers: tuple[int, ...],
    cross_host_neighbors: tuple[int, ...],
) -> tuple[dict[str, Any], Any]:
    dist.barrier()
    torch.cuda.synchronize(device)
    links_before = _session_links(session)
    exchanges_before = _session_exchanges(session)
    transport_before = _transport_stats(selected_transport)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    started = time.perf_counter()
    result = _run_forward(
        ir,
        case=case,
        device=device,
        transport=selected_transport,
    )
    end_event.record()
    torch.cuda.synchronize(device)
    rank_seconds = time.perf_counter() - started
    device_seconds = float(start_event.elapsed_time(end_event)) / 1000.0
    links_after = _session_links(session)
    exchanges_after = _session_exchanges(session)
    transport_after = _transport_stats(selected_transport)
    links_during = _link_stats_difference(links_before, links_after)
    exchanges_during = _exchange_stats_difference(exchanges_before, exchanges_after)
    if transport_before is None or transport_after is None:
        transport_during = None
    else:
        transport_during = _transport_stats_difference(
            transport_before,
            transport_after,
        )
    result_accounting = _result_accounting(result)
    selected_ipc_peers = (
        selected_transport.ipc_peer_ranks
        if hasattr(selected_transport, "ipc_peer_ranks")
        else ()
    )
    _assert_transport_accounting(
        mode="default" if transport_mode == "nccl" else "cuda_ipc",
        rank=rank,
        result_accounting=result_accounting,
        transport_peer_ranks=selected_ipc_peers,
        transport_stats=transport_during,
        transport_cumulative=transport_after,
        link_stats=links_during,
        single_host=single_host,
        expected_ipc_peers=expected_ipc_peers,
        cross_host_neighbors=cross_host_neighbors,
        fallback_primitive=(
            DEFERRED_NCCL_TENSOR_PRIMITIVE
            if transport_mode == "cuda-ipc-deferred-nccl"
            else TORCH_DISTRIBUTED_P2P_PRIMITIVE
        ),
    )
    record = {
        "rank_seconds": float(rank_seconds),
        "device_seconds": float(device_seconds),
        "result_accounting": result_accounting,
        "transport_stats": transport_during,
        "transport_cumulative": transport_after,
        "link_stats": links_during,
        "exchange_stats": exchanges_during,
    }
    return record, result


def _measure_primary(
    *,
    ir: Any,
    case: CircuitCase,
    manifest: dict[str, Any],
    transport_mode: str,
    rank: int,
    device: torch.device,
    session: CudaIpcSession | None,
    selected_transport: MPSTensorTransport,
    single_host: bool,
    expected_ipc_peers: tuple[int, ...],
    cross_host_neighbors: tuple[int, ...],
) -> tuple[Any, dict[str, Any]]:
    warmup_count = int(manifest["timing"]["warmup"])
    iteration_count = int(manifest["timing"]["iterations"])
    for warmup in range(warmup_count):
        result = _run_forward(
            ir,
            case=case,
            device=device,
            transport=selected_transport,
        )
        del result
        torch.cuda.synchronize(device)
        dist.barrier()
        print(
            f"[rank {rank}] phase=warmup case={case.name} "
            f"step={warmup + 1}/{warmup_count}",
            flush=True,
        )

    torch.cuda.reset_peak_memory_stats(device)
    host_samples: list[float] = []
    device_samples: list[float] = []
    allocated_samples: list[int] = []
    reserved_samples: list[int] = []
    iteration_accounting: list[dict[str, Any]] = []
    last_result: Any | None = None
    last_links: dict[int, dict[str, int]] = {}
    last_exchanges: dict[int, dict[str, float | int]] = {}
    for iteration in range(iteration_count):
        if last_result is not None:
            del last_result
            last_result = None
        record, last_result = _timed_forward_once(
            ir,
            transport_mode=transport_mode,
            case=case,
            rank=rank,
            device=device,
            session=session,
            selected_transport=selected_transport,
            single_host=single_host,
            expected_ipc_peers=expected_ipc_peers,
            cross_host_neighbors=cross_host_neighbors,
        )
        host_samples.append(float(record["rank_seconds"]))
        device_samples.append(float(record["device_seconds"]))
        allocated_samples.append(int(torch.cuda.memory_allocated(device)))
        reserved_samples.append(int(torch.cuda.memory_reserved(device)))
        iteration_accounting.append(
            {
                "rank_seconds": record["rank_seconds"],
                "device_seconds": record["device_seconds"],
                "result_accounting": record["result_accounting"],
                "transport_stats": record["transport_stats"],
            }
        )
        last_links = record["link_stats"]
        last_exchanges = record["exchange_stats"]
        print(
            f"[rank {rank}] case={case.name} "
            f"iteration={iteration + 1}/{iteration_count} "
            f"host={record['rank_seconds']:.6f}s "
            f"device={record['device_seconds']:.6f}s "
            f"allocated={allocated_samples[-1]}B",
            flush=True,
        )
    if last_result is None:
        raise RuntimeError("primary timing loop completed without a forward result")
    return last_result, {
        "host_samples_seconds": host_samples,
        "device_samples_seconds": device_samples,
        "memory_allocated_samples_bytes": allocated_samples,
        "memory_reserved_samples_bytes": reserved_samples,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        "iteration_accounting": iteration_accounting,
        "last_link_stats": last_links,
        "last_exchange_stats": last_exchanges,
    }


def _cpu_candidate(
    result: Any,
    *,
    rank: int,
) -> tuple[tuple[torch.Tensor, ...] | None, dict[str, Any]]:
    summary = _execution_summary(result.summary())
    candidate = gather_mps_for_validation(result)
    if rank != 0:
        if candidate is not None:
            raise RuntimeError("a non-destination rank materialized validation MPS")
        return None, summary
    if candidate is None:
        raise RuntimeError("rank 0 did not materialize the validation MPS")
    tensors = []
    for site, tensor in enumerate(candidate.tensors):
        if tensor.ndim != 4 or tuple(tensor.shape[0::2]) != (1, 2):
            raise RuntimeError(
                f"validation MPS site {site} must have shape [1, left, 2, right], "
                f"got {tuple(tensor.shape)}"
            )
        tensors.append(
            tensor.detach().to(device="cpu", dtype=torch.complex64)[0].contiguous()
        )
    return tuple(tensors), summary


def _correctness_case(
    *,
    case: CircuitCase,
    gates: Any,
    candidate: tuple[torch.Tensor, ...],
    manifest: dict[str, Any],
    cutoff: float,
) -> dict[str, Any]:
    prefix = "large_workload_" if case.role == "primary" else ""
    fidelity_tolerance = float(manifest["tolerances"][f"{prefix}fidelity_error"])
    norm_tolerance = float(manifest["tolerances"][f"{prefix}norm_squared_error"])
    try:
        reference = compute_reference_state(case, gates, cutoff=cutoff)
        comparison = compare_candidate_to_reference(
            candidate_tensors=candidate,
            reference=reference,
            fidelity_tolerance=fidelity_tolerance,
            norm_squared_tolerance=norm_tolerance,
        )
        return {
            "name": case.name,
            "role": case.role,
            "passed": bool(comparison["passed"]),
            "error": None,
            "reference": reference_metadata(reference),
            "comparison": comparison,
            "tolerances": {
                "fidelity_error": fidelity_tolerance,
                "norm_squared_relative_error": norm_tolerance,
            },
            "gate_count": len(gates),
            "gate_digest_sha256": gate_digest(gates),
            "candidate_max_bond": max(
                max(tensor.shape[0], tensor.shape[2]) for tensor in candidate
            ),
        }
    except Exception as error:
        return {
            "name": case.name,
            "role": case.role,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
            "reference": None,
            "comparison": None,
            "tolerances": {
                "fidelity_error": fidelity_tolerance,
                "norm_squared_relative_error": norm_tolerance,
            },
            "gate_count": len(gates),
            "gate_digest_sha256": gate_digest(gates),
            "candidate_max_bond": max(
                (max(tensor.shape[0], tensor.shape[2]) for tensor in candidate),
                default=0,
            ),
        }


def _communication_partition(
    rank_records: list[dict[str, Any]],
    *,
    transport_mode: str,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rank_records:
        rank = int(row["rank"])
        accounting = row["last_result_accounting"]
        messages_by_rank = tuple(
            int(value) for value in accounting["canonicalization_messages_by_rank"]
        )
        bytes_by_rank = tuple(
            int(value) for value in accounting["canonicalization_bytes_by_rank"]
        )
        expected_messages, expected_bytes = _expected_transport_accounting(
            accounting,
            rank,
        )
        stats = row["last_iteration_transport_stats"]
        if stats is None:
            ipc_messages = ipc_bytes = 0
            fallback_messages = fallback_bytes = 0
            drain_count = 0
        else:
            ipc_messages = int(stats["cuda_ipc_messages_sent"]) + int(
                stats["cuda_ipc_messages_received"]
            )
            ipc_bytes = int(stats["cuda_ipc_bytes_sent"]) + int(
                stats["cuda_ipc_bytes_received"]
            )
            fallback_messages = int(stats["fallback_messages_sent"]) + int(
                stats["fallback_messages_received"]
            )
            fallback_bytes = int(stats["fallback_bytes_sent"]) + int(
                stats["fallback_bytes_received"]
            )
            drain_count = int(stats["drain_count"])
        result.append(
            {
                "rank": rank,
                "transport_mode": transport_mode,
                "boundary_messages": int(accounting["boundary_messages"]),
                "boundary_bytes": int(accounting["boundary_bytes"]),
                "rebalance_messages": int(accounting["rebalance_messages"]),
                "rebalance_bytes": int(accounting["rebalance_bytes"]),
                "canonicalization_messages": int(messages_by_rank[rank]),
                "canonicalization_bytes": int(bytes_by_rank[rank]),
                "communication_messages": int(accounting["communication_messages"]),
                "communication_bytes": int(accounting["communication_bytes"]),
                "transport_p2p_messages": expected_messages,
                "transport_p2p_bytes": expected_bytes,
                "cuda_ipc_messages": ipc_messages,
                "cuda_ipc_bytes": ipc_bytes,
                "fallback_messages": fallback_messages,
                "fallback_bytes": fallback_bytes,
                "transport_drain_count": drain_count,
                "communication_primitive": str(accounting["communication_primitive"]),
            }
        )
    return result


def _correctness_summary(cases: list[dict[str, Any]]) -> dict[str, Any]:
    passed_cases = [case["name"] for case in cases if case["passed"]]
    failed_cases = [case["name"] for case in cases if not case["passed"]]
    return {
        "passed": not failed_cases and len(cases) > 0,
        "case_count": len(cases),
        "passed_case_count": len(passed_cases),
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "cases": cases,
    }


def _scalability_blockers(
    *,
    manifest: dict[str, Any],
    world_size: int,
    node_count: int,
    transport_mode: str,
) -> list[str]:
    blockers = [
        "unsigned_development_run_not_release_evidence",
        "single_artifact_does_not_certify_cross_world_strong_scaling",
        "single_card_cuquantum_comparison_not_performed_by_runner",
        "weak_scaling_world_64_not_measured_by_runner",
    ]
    if world_size < max(int(value) for value in manifest["world_sizes"]):
        blockers.append("remaining_manifest_world_sizes_not_measured_by_this_artifact")
    for target in sorted(
        int(value) for value in manifest["targets"]["strong_scaling_efficiency"]
    ):
        if world_size != target:
            blockers.append(f"strong_scaling_target_world_{target}_not_measured")
    if world_size > 1 and transport_mode == "nccl":
        blockers.append("same_host_cuda_ipc_transport_not_enabled")
    if transport_mode == "cuda-ipc-deferred-nccl":
        blockers.append("deferred_nccl_transport_is_experimental_opt_in")
    if node_count > 1:
        blockers.append("multi_node_hardware_and_transport_certification_pending")
    return blockers


def _build_payload(
    *,
    args: argparse.Namespace,
    manifest_path: Path,
    manifest: dict[str, Any],
    manifest_digest: str,
    primary: CircuitCase,
    precision: tuple[CircuitCase, ...],
    gate_counts: dict[str, int],
    gate_digests: dict[str, str],
    rank_records: list[dict[str, Any]],
    correctness: dict[str, Any],
) -> dict[str, Any]:
    ordered = sorted(rank_records, key=lambda row: int(row["rank"]))
    world_size = len(ordered)
    all_precision = precision_cases(manifest)
    expected_precision = precision_cases_for_world(manifest, world_size)
    if precision != expected_precision:
        raise ValueError(
            "precision cases must contain exactly the manifest cases eligible "
            f"for world_size={world_size}"
        )
    skipped_precision = tuple(case for case in all_precision if case not in precision)
    hostnames = sorted({str(row["hostname"]) for row in ordered})
    node_count = len(hostnames)
    local_world_sizes = {int(row["local_world_size"]) for row in ordered}
    if len(local_world_sizes) != 1:
        raise ValueError(
            "strong-scaling artifacts require one uniform local world size"
        )
    local_world_size = next(iter(local_world_sizes))
    iteration_count = int(manifest["timing"]["iterations"])
    slow_rank_samples = [
        max(float(row["host_samples_seconds"][index]) for row in ordered)
        for index in range(iteration_count)
    ]
    slow_device_samples = [
        max(float(row["device_samples_seconds"][index]) for row in ordered)
        for index in range(iteration_count)
    ]
    rank_host_medians = [
        statistics.median(float(value) for value in row["host_samples_seconds"])
        for row in ordered
    ]
    rank_device_medians = [
        statistics.median(float(value) for value in row["device_samples_seconds"])
        for row in ordered
    ]
    communication = _communication_partition(
        ordered,
        transport_mode=args.transport,
    )
    total_state_bytes = sum(
        int(value) for value in ordered[0]["execution"]["local_tensor_bytes_by_rank"]
    )
    max_communication_bytes = max(
        (row["communication_bytes"] for row in communication),
        default=0,
    )
    communication_fraction = max_communication_bytes / max(
        1,
        max_communication_bytes + total_state_bytes,
    )
    if not rank_host_medians or min(rank_host_medians) <= 0.0:
        raise ValueError("rank host medians must be finite and positive")
    worst_rank_imbalance = max(rank_host_medians) / min(rank_host_medians)
    if not math.isfinite(worst_rank_imbalance):
        raise ValueError("rank imbalance must be finite")
    profile = getattr(args, "mps_switches", "pinned")
    mps_environments = [
        row.get("runtime", {}).get("mps_environment") for row in ordered
    ]
    uniform_mps_environment = (
        bool(mps_environments)
        and isinstance(mps_environments[0], dict)
        and all(
            isinstance(item, dict) and item == mps_environments[0]
            for item in mps_environments
        )
    )
    svd_drivers = sorted(
        {str(row.get("runtime", {}).get("svd_driver")) for row in ordered}
    )
    payload: dict[str, Any] = {
        "schema_version": SCHEMA,
        "benchmark": "mps_forward_strong_scaling",
        "artifact_class": "measured_development_run",
        "benchmark_evidence_class": "non_release_smoke",
        "claim_evidence_type": "accelerator_development_performance",
        "non_release_evidence": True,
        "scalability_claim_allowed": False,
        "release_gate_allowed": False,
        "distribution_semantics": "sharded_across_ranks",
        "world_size": world_size,
        "local_world_size": local_world_size,
        "node_count": node_count,
        "backend": "nccl",
        "transport_mode": args.transport,
        "communication_scope": TRANSPORT_COMMUNICATION_SCOPES[args.transport],
        "automatic_transport_drain": True,
        "manifest": {
            "path": str(manifest_path),
            "schema_version": manifest["schema_version"],
            "sha256": manifest_digest,
            "dtype": manifest["dtype"],
            "cutoff": manifest["cutoff"],
            "rebalance_threshold": manifest["rebalance_threshold"],
            "world_sizes": list(manifest["world_sizes"]),
            "targets": manifest["targets"],
        },
        "workload": {
            "name": primary.name,
            "role": primary.role,
            "family": primary.family,
            "wires": primary.wires,
            "depth": primary.depth,
            "cap": primary.cap,
            "seed": primary.seed,
            "gate_count": gate_counts[primary.name],
            "gate_digest_sha256": gate_digests[primary.name],
            "dtype": manifest["dtype"],
            "cutoff": manifest["cutoff"],
            "rebalance_threshold": manifest["rebalance_threshold"],
        },
        "precision_cases": [
            {
                "name": case.name,
                "family": case.family,
                "wires": case.wires,
                "depth": case.depth,
                "cap": case.cap,
                "seed": case.seed,
                "gate_count": gate_counts[case.name],
                "gate_digest_sha256": gate_digests[case.name],
            }
            for case in precision
        ],
        "skipped_precision_cases": [
            {
                "name": case.name,
                "family": case.family,
                "wires": case.wires,
                "depth": case.depth,
                "cap": case.cap,
                "seed": case.seed,
                "reason": "world_size_exceeds_rank_owned_sites",
            }
            for case in skipped_precision
        ],
        "gate_digests_sha256": gate_digests,
        "timing": {
            "scope": (
                "one complete pure-forward call including automatic transport "
                "drain and CUDA synchronization; slowest rank per sequential "
                "iteration; excludes barrier, reference evolution, validation "
                "gather, statistics, and output"
            ),
            "statistic": "median",
            "order": "sequential",
            "warmup": int(manifest["timing"]["warmup"]),
            "iterations": iteration_count,
            "sample_count": len(slow_rank_samples),
            "samples_seconds": slow_rank_samples,
            "median_seconds": statistics.median(slow_rank_samples),
            "mean_seconds": statistics.fmean(slow_rank_samples),
            "minimum_seconds": min(slow_rank_samples),
            "maximum_seconds": max(slow_rank_samples),
            "coefficient_of_variation": (
                statistics.pstdev(slow_rank_samples)
                / statistics.fmean(slow_rank_samples)
                if len(slow_rank_samples) > 1
                else 0.0
            ),
            "device_samples_seconds": slow_device_samples,
            "device_median_seconds": statistics.median(slow_device_samples),
            "rank_host_median_seconds": rank_host_medians,
            "rank_device_median_seconds": rank_device_medians,
        },
        "rank_imbalance": {
            "metric": "max_rank_host_median_over_min_rank_host_median",
            "ratio": worst_rank_imbalance,
            "rank_host_median_seconds": rank_host_medians,
            "rank_device_median_seconds": rank_device_medians,
        },
        "rank_records": ordered,
        "rank_placement": [
            {
                "rank": int(row["rank"]),
                "local_rank": int(row["local_rank"]),
                "node_rank": int(row["node_rank"]),
                "hostname": str(row["hostname"]),
                "device": str(row["device"]),
                "device_name": str(row["device_name"]),
            }
            for row in ordered
        ],
        "ownership_by_rank": ordered[0]["execution"]["partition_history"][0],
        "rank_peak_memory_bytes": [int(row["peak_allocated_bytes"]) for row in ordered],
        "rank_peak_reserved_bytes": [
            int(row["peak_reserved_bytes"]) for row in ordered
        ],
        "memory": {
            "rank_peak_allocated_bytes": [
                int(row["peak_allocated_bytes"]) for row in ordered
            ],
            "rank_peak_reserved_bytes": [
                int(row["peak_reserved_bytes"]) for row in ordered
            ],
            "maximum_peak_allocated_bytes": max(
                int(row["peak_allocated_bytes"]) for row in ordered
            ),
            "maximum_peak_reserved_bytes": max(
                int(row["peak_reserved_bytes"]) for row in ordered
            ),
        },
        "communication": {
            "transport_mode": args.transport,
            "partitioned_by_rank": communication,
            "rank_communication_bytes": [
                row["communication_bytes"] for row in communication
            ],
            "maximum_rank_communication_bytes": max_communication_bytes,
            "total_tensor_bytes": total_state_bytes,
            "communication_fraction": communication_fraction,
        },
        "environment": {
            "switch_profile": profile,
            "mps_switches": (
                dict(mps_environments[0]) if uniform_mps_environment else {}
            ),
            "svd_drivers": svd_drivers,
            "factorization_stats_scope": FACTORIZATION_STATS_SCOPE,
        },
        "correctness": correctness,
        "hardware_inventory": {
            "torch_version": str(torch.__version__),
            "torch_cuda_version": str(torch.version.cuda),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_versions": sorted(
                {str(row["runtime"]["torch_version"]) for row in ordered}
            ),
            "torch_cuda_versions": sorted(
                {str(row["runtime"]["torch_cuda_version"]) for row in ordered}
            ),
            "python_versions": sorted(
                {str(row["runtime"]["python_version"]) for row in ordered}
            ),
            "platforms": sorted({str(row["runtime"]["platform"]) for row in ordered}),
            "device_names": sorted({str(row["device_name"]) for row in ordered}),
            "device_capabilities": sorted(
                {str(row["device_capability"]) for row in ordered}
            ),
            "device_total_memory_bytes": sorted(
                {int(row["device_total_memory_bytes"]) for row in ordered}
            ),
            "hostnames": hostnames,
            "rank_gpu_counts": {
                hostname: sum(1 for row in ordered if row["hostname"] == hostname)
                for hostname in hostnames
            },
        },
        "scalability_blockers": _scalability_blockers(
            manifest=manifest,
            world_size=world_size,
            node_count=node_count,
            transport_mode=args.transport,
        ),
        "validation_blockers": [],
    }
    canonical = json.loads(json.dumps(payload, allow_nan=False))
    canonical["validation_blockers"] = list(
        validate_payload(canonical, manifest, switch_profile=profile)
    )
    return canonical


def validate_payload(
    payload: dict[str, Any],
    manifest: dict[str, Any],
    *,
    switch_profile: str = "pinned",
) -> tuple[str, ...]:
    """Return fail-closed structural and evidence blockers for one artifact."""

    blockers: list[str] = []

    def add(blocker: str) -> None:
        if blocker not in blockers:
            blockers.append(blocker)

    if not isinstance(payload, dict):
        return ("invalid_payload_root",)
    if payload.get("schema_version") != SCHEMA:
        add("invalid_schema")
    if payload.get("benchmark") != "mps_forward_strong_scaling":
        add("invalid_benchmark")
    if payload.get("artifact_class") != "measured_development_run":
        add("invalid_artifact_class")
    if payload.get("benchmark_evidence_class") != "non_release_smoke":
        add("invalid_evidence_class")
    if payload.get("non_release_evidence") is not True:
        add("artifact_must_be_marked_non_release")
    if payload.get("scalability_claim_allowed") is not False:
        add("development_artifact_must_reject_scalability_claim")
    if payload.get("release_gate_allowed") is not False:
        add("development_artifact_must_reject_release")
    if payload.get("backend") != "nccl":
        add("invalid_collective_backend")
    transport_mode = payload.get("transport_mode")
    if transport_mode not in TRANSPORT_MODES:
        add("invalid_transport_mode")
    expected_scope = TRANSPORT_COMMUNICATION_SCOPES.get(str(transport_mode))
    if payload.get("communication_scope") != expected_scope:
        add("invalid_communication_scope")
    if payload.get("automatic_transport_drain") is not True:
        add("automatic_transport_drain_not_enabled")
    if payload.get("distribution_semantics") != "sharded_across_ranks":
        add("artifact_not_sharded_across_ranks")
    clean = switch_profile == "clean"
    if switch_profile not in ("pinned", "clean"):
        add("invalid_switch_profile")
    environment = payload.get("environment")
    if not isinstance(environment, dict):
        add("missing_environment_record")
    else:
        if environment.get("switch_profile", "pinned") != switch_profile:
            add("switch_profile_mismatch")
        mps_switches = environment.get("mps_switches")
        if not _valid_switches(mps_switches, clean=clean):
            add("invalid_mps_environment_switches")
        elif not clean and mps_switches.get("FQ_MPS_AUTO") != "1":
            add("mps_auto_route_not_pinned")
        svd_drivers = environment.get("svd_drivers")
        if (
            not isinstance(svd_drivers, list)
            or not svd_drivers
            or any(
                not isinstance(driver, str) or driver not in MPS_SVD_DRIVERS
                for driver in svd_drivers
            )
        ):
            add("invalid_environment_svd_drivers")
        if environment.get("factorization_stats_scope") != FACTORIZATION_STATS_SCOPE:
            add("invalid_factorization_stats_scope")

    manifest_payload = payload.get("manifest")
    if not isinstance(manifest_payload, dict):
        add("missing_manifest_binding")
    else:
        expected_manifest = {
            "schema_version": manifest["schema_version"],
            "sha256": manifest_sha256(manifest),
            "dtype": manifest["dtype"],
            "cutoff": manifest["cutoff"],
            "rebalance_threshold": manifest["rebalance_threshold"],
            "world_sizes": list(manifest["world_sizes"]),
            "targets": manifest["targets"],
        }
        for field, expected in expected_manifest.items():
            if manifest_payload.get(field) != expected:
                add(f"manifest_{field}_mismatch")

    scalability_blockers = payload.get("scalability_blockers")
    if not isinstance(scalability_blockers, list) or not scalability_blockers:
        add("missing_scalability_blockers")

    try:
        world_size = _positive_int_value(
            payload.get("world_size"),
            label="world_size",
        )
    except ValueError:
        add("invalid_world_size")
        return tuple(blockers)
    if world_size not in set(int(value) for value in manifest["world_sizes"]):
        add("world_size_not_in_manifest")

    rows = payload.get("rank_records")
    if not isinstance(rows, list) or len(rows) != world_size:
        add("incomplete_rank_records")
        return tuple(blockers)
    if any(not isinstance(row, dict) for row in rows):
        add("invalid_rank_record_type")
        return tuple(blockers)
    try:
        ranks = [
            _nonnegative_int(row.get("rank"), label=f"rank_records[{index}].rank")
            for index, row in enumerate(rows)
        ]
    except ValueError:
        add("invalid_rank_coverage")
        return tuple(blockers)
    if ranks != list(range(world_size)):
        add("invalid_rank_order")

    hostnames = [row.get("hostname") for row in rows]
    if any(not isinstance(host, str) or not host for host in hostnames):
        add("missing_rank_hostname")
        return tuple(blockers)
    normalized_hosts = [str(host) for host in hostnames]
    host_counts = {
        host: normalized_hosts.count(host) for host in sorted(set(normalized_hosts))
    }
    node_count_payload = payload.get("node_count")
    if (
        isinstance(node_count_payload, bool)
        or not isinstance(node_count_payload, int)
        or node_count_payload != len(host_counts)
    ):
        add("node_count_does_not_match_placement")
        node_count = len(host_counts)
    else:
        node_count = node_count_payload
    try:
        local_world_size = _positive_int_value(
            payload.get("local_world_size"),
            label="local_world_size",
        )
    except ValueError:
        add("invalid_local_world_size")
        local_world_size = -1
    if local_world_size > 0 and any(
        count != local_world_size for count in host_counts.values()
    ):
        add("local_world_size_does_not_match_host_placement")

    node_order: list[str] = []
    local_seen: dict[str, int] = {}
    for row in rows:
        host = str(row["hostname"])
        if host not in node_order:
            node_order.append(host)
        expected_node_rank = node_order.index(host)
        expected_local_rank = local_seen.get(host, 0)
        local_seen[host] = expected_local_rank + 1
        if row.get("local_world_size") != local_world_size:
            add("inconsistent_local_world_size")
        if row.get("node_rank") != expected_node_rank:
            add("invalid_node_rank")
        if row.get("local_rank") != expected_local_rank:
            add("invalid_rank_local_index")
        if row.get("world_size") != world_size:
            add("rank_record_world_size_mismatch")

    expected_placement = (
        [
            {
                "rank": index,
                "local_rank": index % local_world_size,
                "node_rank": index // local_world_size,
                "hostname": str(rows[index]["hostname"]),
                "device": str(rows[index].get("device", "")),
                "device_name": str(rows[index].get("device_name", "")),
            }
            for index in range(world_size)
        ]
        if local_world_size > 0
        else []
    )
    if payload.get("rank_placement") != expected_placement:
        add("rank_placement_mismatch")

    primary = primary_case(manifest)
    all_precision = precision_cases(manifest)
    precision = precision_cases_for_world(manifest, world_size)
    expected_cases = (primary, *precision)
    expected_gate_counts: dict[str, int] = {}
    expected_gate_digests: dict[str, str] = {}
    for case in (primary, *all_precision):
        count, digest = _expected_gate_summary(case)
        expected_gate_counts[case.name] = count
        expected_gate_digests[case.name] = digest
    if payload.get("gate_digests_sha256") != expected_gate_digests:
        add("gate_digest_mismatch")

    workload = payload.get("workload")
    if not isinstance(workload, dict):
        add("missing_workload")
    else:
        for field, expected in (
            ("name", primary.name),
            ("role", primary.role),
            ("family", primary.family),
            ("wires", primary.wires),
            ("depth", primary.depth),
            ("cap", primary.cap),
            ("seed", primary.seed),
            ("gate_count", expected_gate_counts[primary.name]),
            ("gate_digest_sha256", expected_gate_digests[primary.name]),
            ("dtype", manifest["dtype"]),
            ("cutoff", manifest["cutoff"]),
            ("rebalance_threshold", manifest["rebalance_threshold"]),
        ):
            if workload.get(field) != expected:
                add(f"workload_{field}_mismatch")

    precision_payload = payload.get("precision_cases")
    expected_precision_entries = [
        {
            "name": case.name,
            "family": case.family,
            "wires": case.wires,
            "depth": case.depth,
            "cap": case.cap,
            "seed": case.seed,
            "gate_count": expected_gate_counts[case.name],
            "gate_digest_sha256": expected_gate_digests[case.name],
        }
        for case in precision
    ]
    if precision_payload != expected_precision_entries:
        add("precision_case_contract_mismatch")

    skipped_precision = tuple(case for case in all_precision if case.wires < world_size)
    expected_skipped_entries = [
        {
            "name": case.name,
            "family": case.family,
            "wires": case.wires,
            "depth": case.depth,
            "cap": case.cap,
            "seed": case.seed,
            "reason": "world_size_exceeds_rank_owned_sites",
        }
        for case in skipped_precision
    ]
    if payload.get("skipped_precision_cases") != expected_skipped_entries:
        add("skipped_precision_case_contract_mismatch")

    expected_ownership = [
        list(
            range(
                rank * primary.wires // world_size,
                (rank + 1) * primary.wires // world_size,
            )
        )
        for rank in range(world_size)
    ]
    if payload.get("ownership_by_rank") != expected_ownership:
        add("invalid_rank_ownership")

    iteration_count = int(manifest["timing"]["iterations"])
    rank_host_samples: list[list[float]] = []
    rank_device_samples: list[list[float]] = []
    local_bytes_by_rank_lists: list[list[int]] = []
    canonical_messages_lists: list[list[int]] = []
    canonical_bytes_lists: list[list[int]] = []
    bond_dimension_lists: list[list[int]] = []
    boundary_gate_counts: list[int] = []
    all_row_timing_valid = True
    all_row_transport_valid = True

    expected_executor_distribution = (
        "single_device_fast_path" if world_size == 1 else "sharded_across_ranks"
    )

    def validate_accounting(value: Any, expected_rank: int) -> bool:
        if not isinstance(value, dict):
            return False
        try:
            reported_rank = _nonnegative_int(value.get("rank"), label="accounting.rank")
            if reported_rank != expected_rank:
                return False
            boundary_messages = _nonnegative_int(
                value.get("boundary_messages"), label="accounting.boundary_messages"
            )
            boundary_bytes = _nonnegative_int(
                value.get("boundary_bytes"), label="accounting.boundary_bytes"
            )
            rebalance_messages = _nonnegative_int(
                value.get("rebalance_messages"),
                label="accounting.rebalance_messages",
            )
            rebalance_bytes = _nonnegative_int(
                value.get("rebalance_bytes"), label="accounting.rebalance_bytes"
            )
            canonical_messages = _nonnegative_int_sequence(
                value.get("canonicalization_messages_by_rank"),
                length=world_size,
                label="accounting.canonicalization_messages_by_rank",
            )
            canonical_bytes = _nonnegative_int_sequence(
                value.get("canonicalization_bytes_by_rank"),
                length=world_size,
                label="accounting.canonicalization_bytes_by_rank",
            )
            communication_messages = _nonnegative_int(
                value.get("communication_messages"),
                label="accounting.communication_messages",
            )
            communication_bytes = _nonnegative_int(
                value.get("communication_bytes"),
                label="accounting.communication_bytes",
            )
        except ValueError:
            return False
        if communication_messages != (
            boundary_messages + rebalance_messages + canonical_messages[expected_rank]
        ):
            return False
        if communication_bytes != (
            boundary_bytes + rebalance_bytes + canonical_bytes[expected_rank]
        ):
            return False
        primitive = value.get("communication_primitive")
        if not isinstance(primitive, str) or not primitive:
            return False
        return True

    transport_fields = (
        "cuda_ipc_messages_sent",
        "cuda_ipc_messages_received",
        "cuda_ipc_bytes_sent",
        "cuda_ipc_bytes_received",
        "fallback_messages_sent",
        "fallback_messages_received",
        "fallback_bytes_sent",
        "fallback_bytes_received",
        "drain_count",
    )

    for row_index, row in enumerate(rows):
        rank = row_index
        try:
            host_samples = _finite_positive_samples(
                row.get("host_samples_seconds"),
                expected=iteration_count,
                label=f"rank {rank} host_samples_seconds",
            )
            device_samples = _finite_positive_samples(
                row.get("device_samples_seconds"),
                expected=iteration_count,
                label=f"rank {rank} device_samples_seconds",
            )
        except ValueError:
            add("invalid_rank_timing_samples")
            all_row_timing_valid = False
        else:
            rank_host_samples.append(host_samples)
            rank_device_samples.append(device_samples)

        try:
            allocated_samples = _nonnegative_int_sequence(
                row.get("memory_allocated_samples_bytes"),
                length=iteration_count,
                label=f"rank {rank} allocated samples",
            )
            reserved_samples = _nonnegative_int_sequence(
                row.get("memory_reserved_samples_bytes"),
                length=iteration_count,
                label=f"rank {rank} reserved samples",
            )
            peak_allocated = _nonnegative_int(
                row.get("peak_allocated_bytes"),
                label=f"rank {rank} peak_allocated_bytes",
            )
            peak_reserved = _nonnegative_int(
                row.get("peak_reserved_bytes"),
                label=f"rank {rank} peak_reserved_bytes",
            )
            if peak_allocated < max(allocated_samples, default=0):
                add("rank_peak_allocated_below_samples")
            if peak_reserved < max(reserved_samples, default=0):
                add("rank_peak_reserved_below_samples")
            if peak_reserved < peak_allocated:
                add("rank_peak_reserved_below_allocated")
        except ValueError:
            add("invalid_rank_memory_samples")

        if not row.get("device") or not row.get("device_name"):
            add("incomplete_rank_device_placement")
        try:
            _positive_int_value(
                row.get("device_total_memory_bytes"),
                label=f"rank {rank} device_total_memory_bytes",
            )
        except ValueError:
            add("invalid_rank_device_memory")
        capability = row.get("device_capability")
        if (
            not isinstance(capability, str)
            or not capability
            or not all(part.isdigit() for part in capability.split("."))
        ):
            add("invalid_rank_device_capability")

        runtime = row.get("runtime")
        if not isinstance(runtime, dict):
            add("missing_rank_runtime_inventory")
        else:
            for key in (
                "torch_version",
                "torch_cuda_version",
                "python_version",
                "platform",
            ):
                if not isinstance(runtime.get(key), str) or not runtime[key]:
                    add("invalid_rank_runtime_inventory")
            if runtime.get("switch_profile", "pinned") != switch_profile:
                add("rank_switch_profile_mismatch")
            rank_mps_environment = runtime.get("mps_environment")
            if not _valid_switches(rank_mps_environment, clean=clean):
                add("invalid_rank_mps_environment")
            rank_svd_driver = runtime.get("svd_driver")
            if (
                not isinstance(rank_svd_driver, str)
                or rank_svd_driver not in MPS_SVD_DRIVERS
            ):
                add("invalid_rank_svd_driver")

        factorization_stats = row.get("factorization_stats")
        if not isinstance(factorization_stats, dict):
            add("missing_rank_factorization_stats")
        else:
            if factorization_stats.get("scope") != FACTORIZATION_STATS_SCOPE:
                add("invalid_factorization_stats_scope")
            for backend_key in ("gram_eigh", "svd_fallback"):
                counters = factorization_stats.get(backend_key)
                if (
                    not isinstance(counters, dict)
                    or not counters
                    or any(
                        not isinstance(name, str)
                        or isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                        for name, value in counters.items()
                    )
                ):
                    add("invalid_rank_factorization_stats")

        iteration_accounting = row.get("iteration_accounting")
        if (
            not isinstance(iteration_accounting, list)
            or len(iteration_accounting) != iteration_count
        ):
            add("invalid_iteration_accounting")
            all_row_transport_valid = False
        else:
            for iteration, entry in enumerate(iteration_accounting):
                if not isinstance(entry, dict):
                    add("invalid_iteration_accounting")
                    all_row_transport_valid = False
                    break
                try:
                    rank_seconds = _finite_nonnegative_number(
                        entry.get("rank_seconds"),
                        label="iteration_accounting.rank_seconds",
                    )
                    device_seconds = _finite_nonnegative_number(
                        entry.get("device_seconds"),
                        label="iteration_accounting.device_seconds",
                    )
                except ValueError:
                    add("invalid_iteration_accounting")
                    all_row_transport_valid = False
                    break
                if all_row_timing_valid:
                    if not math.isclose(
                        rank_seconds,
                        rank_host_samples[rank][iteration],
                        rel_tol=1.0e-12,
                        abs_tol=1.0e-15,
                    ):
                        add("iteration_accounting_host_time_mismatch")
                    if not math.isclose(
                        device_seconds,
                        rank_device_samples[rank][iteration],
                        rel_tol=1.0e-12,
                        abs_tol=1.0e-15,
                    ):
                        add("iteration_accounting_device_time_mismatch")
                accounting = entry.get("result_accounting")
                if not validate_accounting(accounting, rank):
                    add("invalid_iteration_result_accounting")
                    all_row_transport_valid = False
                    break
                stats = entry.get("transport_stats")
                if transport_mode == "nccl" and stats is not None:
                    add("nccl_run_reported_cuda_ipc_transport_stats")
                    all_row_transport_valid = False
                    break
                if stats is not None:
                    if not isinstance(stats, dict) or set(stats) != set(
                        transport_fields
                    ):
                        add("invalid_iteration_transport_stats")
                        all_row_transport_valid = False
                        break
                    try:
                        values = {
                            field: _nonnegative_int(
                                stats.get(field),
                                label=f"transport_stats.{field}",
                            )
                            for field in transport_fields
                        }
                    except ValueError:
                        add("invalid_iteration_transport_stats")
                        all_row_transport_valid = False
                        break
                    if values["drain_count"] != 1:
                        add("iteration_transport_drain_count_mismatch")
                        all_row_transport_valid = False
                        break

        last_result_accounting = row.get("last_result_accounting")
        if not validate_accounting(last_result_accounting, rank):
            add("invalid_last_result_accounting")
            all_row_transport_valid = False
        elif isinstance(iteration_accounting, list) and iteration_accounting:
            last_entry = iteration_accounting[-1]
            if (
                isinstance(last_entry, dict)
                and last_entry.get("result_accounting") != last_result_accounting
            ):
                add("last_result_accounting_mismatch")
                all_row_transport_valid = False
            if isinstance(last_entry, dict) and last_entry.get(
                "transport_stats"
            ) != row.get("last_iteration_transport_stats"):
                add("last_transport_stats_mismatch")
                all_row_transport_valid = False
        if not isinstance(row.get("last_iteration_link_stats"), dict):
            add("invalid_last_link_stats")
        if not isinstance(row.get("last_iteration_exchange_stats"), dict):
            add("invalid_last_exchange_stats")

        execution = row.get("execution")
        if not isinstance(execution, dict):
            add("missing_rank_execution_summary")
            continue
        missing_fields = [
            field for field in _EXECUTION_SUMMARY_FIELDS if field not in execution
        ]
        if missing_fields:
            add("incomplete_rank_execution_summary")
            continue
        if execution.get("executor") != "pytorch_native_rank_owned_mps_forward_v1":
            add("unexpected_executor")
        if execution.get("state_mode") != "distributed_mps":
            add("unexpected_execution_state_mode")
        if execution.get("backend") != "nccl":
            add("rank_execution_backend_mismatch")
        if execution.get("world_size") != world_size:
            add("rank_execution_world_size_mismatch")
        if execution.get("local_world_size") != local_world_size:
            add("rank_execution_local_world_size_mismatch")
        if execution.get("node_count") != node_count:
            add("rank_execution_node_count_mismatch")
        if execution.get("rank") != rank:
            add("rank_execution_rank_mismatch")
        if execution.get("distribution_semantics") != expected_executor_distribution:
            add("rank_execution_distribution_mismatch")
        if execution.get("full_mps_reconstruction_count") != 0:
            add("production_executor_materialized_full_mps")
        if execution.get("full_state_materialization") is not False:
            add("production_executor_materialized_full_state")
        if execution.get("layer_cache_empty_at_return") is not True:
            add("layer_cache_not_empty_at_return")
        schedule = execution.get("instruction_schedule")
        if not isinstance(schedule, dict):
            add("invalid_instruction_schedule")
        else:
            if not isinstance(schedule.get("policy"), str) or not schedule["policy"]:
                add("invalid_instruction_schedule_policy")
            try:
                wave_count = _nonnegative_int(
                    schedule.get("wave_count"),
                    label="execution.instruction_schedule.wave_count",
                )
                reordered_count = _nonnegative_int(
                    schedule.get("reordered_instruction_count"),
                    label=(
                        "execution.instruction_schedule.reordered_instruction_count"
                    ),
                )
            except ValueError:
                add("invalid_instruction_schedule_counts")
            else:
                order = schedule.get("execution_order")
                expected_gate_total = expected_gate_counts[primary.name]
                valid_order = (
                    isinstance(order, list)
                    and len(order) == expected_gate_total
                    and all(
                        not isinstance(item, bool)
                        and isinstance(item, int)
                        and 0 <= item < expected_gate_total
                        for item in order
                    )
                    and sorted(order) == list(range(expected_gate_total))
                )
                if not valid_order:
                    add("invalid_instruction_execution_order")
                else:
                    observed_reordered = sum(
                        position != instruction
                        for position, instruction in enumerate(order)
                    )
                    if reordered_count != observed_reordered:
                        add("instruction_schedule_reorder_mismatch")
                    if wave_count > expected_gate_total:
                        add("invalid_instruction_schedule_wave_count")
        try:
            # The fixed suite drives arbitrary prebuilt matrices, so the
            # compiled site-kernel layer path is not entered and this counter
            # is zero. The drain invariant is still enforced by
            # ``layer_cache_empty_at_return`` below.
            _nonnegative_int(
                execution.get("layer_drain_count"),
                label="execution.layer_drain_count",
            )
        except ValueError:
            add("invalid_layer_drain_count")
        if not isinstance(execution.get("gate_matrix_materialization"), str):
            add("invalid_gate_materialization_record")
        if execution.get("scalability_claim_allowed") is not False:
            add("executor_allows_scalability_claim")
        if not isinstance(execution.get("blockers"), list) or not execution["blockers"]:
            add("executor_missing_blockers")

        expected_execution_placement = {
            "rank": rank,
            "local_rank": rank % local_world_size if local_world_size > 0 else -1,
            "node_rank": rank // local_world_size if local_world_size > 0 else -1,
        }
        if execution.get("rank_placement") != expected_execution_placement:
            add("rank_execution_placement_mismatch")

        rank_ownership = execution.get("rank_ownership")
        expected_local_wires = expected_ownership[rank]
        if (
            not isinstance(rank_ownership, dict)
            or rank_ownership.get("rank") != rank
            or rank_ownership.get("world_size") != world_size
            or rank_ownership.get("ownership") != expected_ownership
            or rank_ownership.get("local_tensor_wires") != expected_local_wires
            or rank_ownership.get("local_tensor_count") != len(expected_local_wires)
        ):
            add("rank_execution_ownership_mismatch")

        try:
            local_bytes = _nonnegative_int_sequence(
                execution.get("local_tensor_bytes_by_rank"),
                length=world_size,
                label="execution.local_tensor_bytes_by_rank",
            )
            if sum(local_bytes) <= 0:
                add("empty_rank_tensor_footprint")
            local_bytes_by_rank_lists.append(local_bytes)
            canonical_messages = _nonnegative_int_sequence(
                execution.get("canonicalization_messages_by_rank"),
                length=world_size,
                label="execution.canonicalization_messages_by_rank",
            )
            canonical_bytes = _nonnegative_int_sequence(
                execution.get("canonicalization_bytes_by_rank"),
                length=world_size,
                label="execution.canonicalization_bytes_by_rank",
            )
            _nonnegative_int_sequence(
                execution.get("canonicalization_temporary_bytes_by_rank"),
                length=world_size,
                label="execution.canonicalization_temporary_bytes_by_rank",
            )
            canonical_messages_lists.append(canonical_messages)
            canonical_bytes_lists.append(canonical_bytes)
        except ValueError:
            add("invalid_rank_tensor_or_canonicalization_accounting")

        try:
            boundary_messages = _nonnegative_int(
                execution.get("boundary_messages"),
                label="execution.boundary_messages",
            )
            boundary_bytes = _nonnegative_int(
                execution.get("boundary_bytes"),
                label="execution.boundary_bytes",
            )
            rebalance_messages = _nonnegative_int(
                execution.get("rebalance_messages"),
                label="execution.rebalance_messages",
            )
            rebalance_bytes = _nonnegative_int(
                execution.get("rebalance_bytes"),
                label="execution.rebalance_bytes",
            )
            rebalance_count = _nonnegative_int(
                execution.get("rebalance_count"),
                label="execution.rebalance_count",
            )
            communication_messages = _nonnegative_int(
                execution.get("communication_messages"),
                label="execution.communication_messages",
            )
            communication_bytes = _nonnegative_int(
                execution.get("communication_bytes"),
                label="execution.communication_bytes",
            )
            if rebalance_messages != 0 or rebalance_bytes != 0 or rebalance_count != 0:
                add("rebalancing_enabled_in_fixed_scaling_run")
            if isinstance(execution.get("canonicalization_messages_by_rank"), list):
                if communication_messages != (
                    boundary_messages
                    + rebalance_messages
                    + execution["canonicalization_messages_by_rank"][rank]
                ):
                    add("rank_execution_message_partition_mismatch")
            if isinstance(execution.get("canonicalization_bytes_by_rank"), list):
                if communication_bytes != (
                    boundary_bytes
                    + rebalance_bytes
                    + execution["canonicalization_bytes_by_rank"][rank]
                ):
                    add("rank_execution_byte_partition_mismatch")
        except ValueError:
            add("invalid_rank_execution_communication_accounting")

        partition_history = execution.get("partition_history")
        if partition_history != [expected_ownership]:
            add("unexpected_partition_history")
        try:
            _nonnegative_int(
                execution.get("local_gate_count"),
                label="execution.local_gate_count",
            )
            boundary_gate_count = _nonnegative_int(
                execution.get("boundary_gate_count"),
                label="execution.boundary_gate_count",
            )
            boundary_gate_counts.append(boundary_gate_count)
        except ValueError:
            add("invalid_rank_gate_counts")

        bond_dimensions = execution.get("bond_dimensions")
        if (
            not isinstance(bond_dimensions, list)
            or len(bond_dimensions) != primary.wires - 1
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
                or value > primary.cap
                for value in bond_dimensions
            )
        ):
            add("invalid_bond_dimensions")
        else:
            bond_dimension_lists.append(bond_dimensions)
        try:
            _finite_nonnegative_number(
                execution.get("mixed_canonical_residual"),
                label="execution.mixed_canonical_residual",
            )
        except ValueError:
            add("invalid_mixed_canonical_residual")

    if len(rank_host_samples) == world_size and all_row_timing_valid:
        slow_host = [
            max(samples[index] for samples in rank_host_samples)
            for index in range(iteration_count)
        ]
        slow_device = [
            max(samples[index] for samples in rank_device_samples)
            for index in range(iteration_count)
        ]
        rank_host_medians = [
            statistics.median(samples) for samples in rank_host_samples
        ]
        rank_device_medians = [
            statistics.median(samples) for samples in rank_device_samples
        ]
        timing = payload.get("timing")
        if not isinstance(timing, dict):
            add("missing_timing_section")
        else:
            if (
                timing.get("statistic") != "median"
                or timing.get("order") != "sequential"
            ):
                add("timing_protocol_mismatch")
            if timing.get("warmup") != int(manifest["timing"]["warmup"]):
                add("timing_warmup_mismatch")
            if timing.get("iterations") != iteration_count:
                add("timing_iterations_mismatch")
            if timing.get("sample_count") != iteration_count:
                add("timing_sample_count_mismatch")
            try:
                reported = _finite_positive_samples(
                    timing.get("samples_seconds"),
                    expected=iteration_count,
                    label="timing.samples_seconds",
                )
                reported_device = _finite_positive_samples(
                    timing.get("device_samples_seconds"),
                    expected=iteration_count,
                    label="timing.device_samples_seconds",
                )
                if reported != slow_host:
                    add("reported_timing_diverges_from_rank_samples")
                if reported_device != slow_device:
                    add("reported_device_timing_diverges_from_rank_samples")
                mean = statistics.fmean(slow_host)
                pstdev = statistics.pstdev(slow_host) if len(slow_host) > 1 else 0.0
                for field, expected in (
                    ("median_seconds", statistics.median(slow_host)),
                    ("mean_seconds", mean),
                    ("minimum_seconds", min(slow_host)),
                    ("maximum_seconds", max(slow_host)),
                    ("coefficient_of_variation", pstdev / mean if mean > 0 else 0.0),
                    ("device_median_seconds", statistics.median(slow_device)),
                ):
                    try:
                        actual = float(timing.get(field, math.nan))
                    except (TypeError, ValueError):
                        add("invalid_reported_timing")
                        continue
                    if not math.isfinite(actual) or not math.isclose(
                        actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-15
                    ):
                        add("invalid_reported_timing")
                if timing.get("rank_host_median_seconds") != rank_host_medians:
                    add("invalid_rank_host_medians")
                if timing.get("rank_device_median_seconds") != rank_device_medians:
                    add("invalid_rank_device_medians")
            except ValueError:
                add("invalid_reported_timing")

        imbalance = payload.get("rank_imbalance")
        expected_ratio = max(rank_host_medians) / min(rank_host_medians)
        if not isinstance(imbalance, dict):
            add("missing_rank_imbalance")
        else:
            try:
                actual_ratio = float(imbalance.get("ratio", math.nan))
            except (TypeError, ValueError):
                actual_ratio = math.nan
            if not math.isfinite(actual_ratio) or not math.isclose(
                actual_ratio, expected_ratio, rel_tol=1.0e-12, abs_tol=1.0e-15
            ):
                add("invalid_rank_imbalance")
            if (
                imbalance.get("metric")
                != "max_rank_host_median_over_min_rank_host_median"
            ):
                add("invalid_rank_imbalance_metric")
            if imbalance.get("rank_host_median_seconds") != rank_host_medians:
                add("invalid_imbalance_host_medians")
            if imbalance.get("rank_device_median_seconds") != rank_device_medians:
                add("invalid_imbalance_device_medians")
    else:
        add("incomplete_rank_timing_evidence")

    if local_bytes_by_rank_lists:
        if any(
            item != local_bytes_by_rank_lists[0]
            for item in local_bytes_by_rank_lists[1:]
        ):
            add("rank_tensor_footprint_disagreement")
        total_state_bytes = sum(local_bytes_by_rank_lists[0])
    else:
        total_state_bytes = 0
    if canonical_messages_lists and any(
        item != canonical_messages_lists[0] for item in canonical_messages_lists[1:]
    ):
        add("rank_canonicalization_message_disagreement")
    if canonical_bytes_lists and any(
        item != canonical_bytes_lists[0] for item in canonical_bytes_lists[1:]
    ):
        add("rank_canonicalization_byte_disagreement")
    if bond_dimension_lists and any(
        item != bond_dimension_lists[0] for item in bond_dimension_lists[1:]
    ):
        add("rank_bond_dimension_disagreement")

    if boundary_gate_counts and len(boundary_gate_counts) == world_size:
        if len(set(boundary_gate_counts)) != 1:
            add("boundary_gate_count_disagreement")
        local_gate_counts = [
            int(row["execution"].get("local_gate_count", -1))
            for row in rows
            if isinstance(row.get("execution"), dict)
        ]
        if len(local_gate_counts) == world_size and all(
            count >= 0 for count in local_gate_counts
        ):
            if (
                sum(local_gate_counts) + boundary_gate_counts[0]
                != expected_gate_counts[primary.name]
            ):
                add("rank_gate_counts_do_not_cover_circuit")

    memory = payload.get("memory")
    try:
        peak_allocated_values = _nonnegative_int_sequence(
            payload.get("rank_peak_memory_bytes"),
            length=world_size,
            label="rank_peak_memory_bytes",
        )
        peak_reserved_values = _nonnegative_int_sequence(
            payload.get("rank_peak_reserved_bytes"),
            length=world_size,
            label="rank_peak_reserved_bytes",
        )
        row_peak_allocated = [
            _nonnegative_int(
                row.get("peak_allocated_bytes"),
                label=f"rank {index} peak_allocated_bytes",
            )
            for index, row in enumerate(rows)
        ]
        row_peak_reserved = [
            _nonnegative_int(
                row.get("peak_reserved_bytes"),
                label=f"rank {index} peak_reserved_bytes",
            )
            for index, row in enumerate(rows)
        ]
        if peak_allocated_values != row_peak_allocated:
            add("rank_peak_memory_disagreement")
        if peak_reserved_values != row_peak_reserved:
            add("rank_peak_reserved_memory_disagreement")
        if not isinstance(memory, dict):
            add("missing_memory_section")
        else:
            if memory.get("rank_peak_allocated_bytes") != row_peak_allocated:
                add("memory_allocated_array_mismatch")
            if memory.get("rank_peak_reserved_bytes") != row_peak_reserved:
                add("memory_reserved_array_mismatch")
            if memory.get("maximum_peak_allocated_bytes") != max(row_peak_allocated):
                add("maximum_peak_allocated_mismatch")
            if memory.get("maximum_peak_reserved_bytes") != max(row_peak_reserved):
                add("maximum_peak_reserved_mismatch")
    except ValueError:
        add("invalid_memory_section")

    communication = payload.get("communication")
    if not isinstance(communication, dict):
        add("missing_communication_section")
    else:
        if communication.get("transport_mode") != transport_mode:
            add("communication_transport_mode_mismatch")
        expected_partition: list[dict[str, Any]] | None = None
        if all_row_transport_valid:
            try:
                expected_partition = _communication_partition(
                    rows,
                    transport_mode=str(transport_mode),
                )
            except (KeyError, TypeError, ValueError, RuntimeError):
                add("invalid_communication_accounting")
        if expected_partition is not None:
            if communication.get("partitioned_by_rank") != expected_partition:
                add("communication_partition_mismatch")
            expected_rank_bytes = [
                int(item["communication_bytes"]) for item in expected_partition
            ]
            if communication.get("rank_communication_bytes") != expected_rank_bytes:
                add("rank_communication_bytes_mismatch")
            max_communication_bytes = max(expected_rank_bytes, default=0)
            if (
                communication.get("maximum_rank_communication_bytes")
                != max_communication_bytes
            ):
                add("maximum_communication_bytes_mismatch")
            if communication.get("total_tensor_bytes") != total_state_bytes:
                add("total_tensor_bytes_mismatch")
            expected_fraction = max_communication_bytes / max(
                1, max_communication_bytes + total_state_bytes
            )
            try:
                actual_fraction = float(
                    communication.get("communication_fraction", math.nan)
                )
            except (TypeError, ValueError):
                actual_fraction = math.nan
            if not math.isfinite(actual_fraction) or not math.isclose(
                actual_fraction,
                expected_fraction,
                rel_tol=1.0e-12,
                abs_tol=1.0e-15,
            ):
                add("communication_fraction_mismatch")

            for index, (rows_by_rank, row) in enumerate(
                zip(rows, expected_partition, strict=True)
            ):
                stats = rows_by_rank.get("last_iteration_transport_stats")
                if transport_mode in ("cuda-ipc", "cuda-ipc-deferred-nccl"):
                    fallback_primitive = (
                        DEFERRED_NCCL_TENSOR_PRIMITIVE
                        if transport_mode == "cuda-ipc-deferred-nccl"
                        else TORCH_DISTRIBUTED_P2P_PRIMITIVE
                    )
                    local_host = str(rows[index]["hostname"])
                    has_same_host_peer = any(
                        other_index != index
                        and str(rows[other_index]["hostname"]) == local_host
                        for other_index in range(world_size)
                    )
                    cross_host_neighbors = [
                        other
                        for other in (index - 1, index + 1)
                        if 0 <= other < world_size
                        and str(rows[other]["hostname"]) != local_host
                    ]
                    if stats is not None:
                        if int(row["cuda_ipc_messages"]) + int(
                            row["fallback_messages"]
                        ) != int(row["transport_p2p_messages"]):
                            add("transport_message_partition_mismatch")
                        if int(row["cuda_ipc_bytes"]) + int(
                            row["fallback_bytes"]
                        ) != int(row["transport_p2p_bytes"]):
                            add("transport_byte_partition_mismatch")
                        link_stats = rows_by_rank.get("last_iteration_link_stats")
                        if not isinstance(link_stats, dict):
                            add("invalid_cuda_ipc_link_stats")
                        else:
                            try:
                                link_messages = sum(
                                    _nonnegative_int(
                                        values.get("logical_messages_sent"),
                                        label="link.logical_messages_sent",
                                    )
                                    + _nonnegative_int(
                                        values.get("logical_messages_received"),
                                        label="link.logical_messages_received",
                                    )
                                    for values in link_stats.values()
                                )
                                link_bytes = sum(
                                    _nonnegative_int(
                                        values.get("payload_bytes_sent"),
                                        label="link.payload_bytes_sent",
                                    )
                                    + _nonnegative_int(
                                        values.get("payload_bytes_received"),
                                        label="link.payload_bytes_received",
                                    )
                                    for values in link_stats.values()
                                )
                            except (AttributeError, TypeError, ValueError):
                                add("invalid_cuda_ipc_link_stats")
                            else:
                                if link_messages != int(row["cuda_ipc_messages"]):
                                    add("cuda_ipc_link_message_mismatch")
                                if link_bytes != int(row["cuda_ipc_bytes"]):
                                    add("cuda_ipc_link_byte_mismatch")
                    else:
                        if has_same_host_peer:
                            add("transport_stats_missing_for_reported_route")
                        if (
                            int(row["cuda_ipc_messages"]) != 0
                            or int(row["fallback_messages"]) != 0
                            or int(row["cuda_ipc_bytes"]) != 0
                            or int(row["fallback_bytes"]) != 0
                        ):
                            add("transport_stats_missing_for_reported_route")
                    if node_count == 1 and int(row["fallback_messages"]) != 0:
                        add("single_host_run_used_cross_host_fallback")
                    if (
                        node_count > 1
                        and not cross_host_neighbors
                        and int(row["fallback_messages"]) != 0
                    ):
                        add("interior_rank_used_cross_host_fallback")
                    if (
                        stats is not None
                        and node_count > 1
                        and cross_host_neighbors
                        and int(row["fallback_messages"]) <= 0
                    ):
                        add("cross_host_boundary_missing_fallback")
                    primitive = str(row["communication_primitive"])
                    components = set(primitive.split("+"))
                    if int(row["cuda_ipc_messages"]) + int(row["cuda_ipc_bytes"]) > 0:
                        if CUDA_IPC_TENSOR_PRIMITIVE not in components:
                            add("cuda_ipc_primitive_missing")
                    if int(row["fallback_messages"]) + int(row["fallback_bytes"]) > 0:
                        if fallback_primitive not in components:
                            add("fallback_primitive_missing")
                    if (
                        row["cuda_ipc_messages"] == 0
                        and row["cuda_ipc_bytes"] == 0
                        and row["fallback_messages"] == 0
                        and row["fallback_bytes"] == 0
                        and primitive
                        not in (
                            fallback_primitive,
                            _NO_POINT_TO_POINT_TRANSFER_PRIMITIVE,
                        )
                    ):
                        add("unexpected_zero_transfer_primitive")
                elif row["communication_primitive"] != TORCH_DISTRIBUTED_P2P_PRIMITIVE:
                    add("nccl_communication_primitive_mismatch")

    correctness = payload.get("correctness")
    expected_case_names = [case.name for case in expected_cases]
    if not isinstance(correctness, dict):
        add("missing_correctness_section")
    else:
        cases = correctness.get("cases")
        if (
            not isinstance(cases, list)
            or [case.get("name") if isinstance(case, dict) else None for case in cases]
            != expected_case_names
        ):
            add("incomplete_correctness_cases")
        else:
            passed_names: list[str] = []
            failed_names: list[str] = []
            for case_result, case_definition in zip(cases, expected_cases, strict=True):
                name = case_definition.name
                if case_result.get("passed") is True:
                    passed_names.append(name)
                else:
                    failed_names.append(name)
                    add(f"correctness_failed_{name}")
                    continue
                if case_result.get("role") != case_definition.role:
                    add(f"correctness_role_mismatch_{name}")
                if case_result.get("error") is not None:
                    add(f"correctness_error_present_{name}")
                if (
                    case_result.get("gate_count") != expected_gate_counts[name]
                    or case_result.get("gate_digest_sha256")
                    != expected_gate_digests[name]
                ):
                    add(f"correctness_gate_binding_mismatch_{name}")
                max_bond = case_result.get("candidate_max_bond")
                if (
                    isinstance(max_bond, bool)
                    or not isinstance(max_bond, int)
                    or max_bond < 1
                    or max_bond > case_definition.cap
                ):
                    add(f"invalid_candidate_bond_{name}")
                prefix = "large_workload_" if case_definition.role == "primary" else ""
                fidelity_limit = float(
                    manifest["tolerances"][f"{prefix}fidelity_error"]
                )
                norm_limit = float(
                    manifest["tolerances"][f"{prefix}norm_squared_error"]
                )
                if case_result.get("tolerances") != {
                    "fidelity_error": fidelity_limit,
                    "norm_squared_relative_error": norm_limit,
                }:
                    add(f"correctness_tolerance_mismatch_{name}")
                reference = case_result.get("reference")
                comparison = case_result.get("comparison")
                if not isinstance(reference, dict) or not isinstance(comparison, dict):
                    add(f"missing_correctness_detail_{name}")
                    continue
                expected_dense = case_definition.wires <= 16
                if reference.get("independent") is not True:
                    add(f"reference_not_independent_{name}")
                if expected_dense:
                    if (
                        reference.get("method")
                        != "independent_dense_statevector_complex128"
                        or reference.get("exact_circuit") is not True
                        or reference.get("cap_applied") is not False
                        or reference.get("max_bond_reached") is not None
                    ):
                        add(f"dense_reference_contract_mismatch_{name}")
                else:
                    if (
                        reference.get("method") != "independent_cpu_mps_complex128"
                        or reference.get("exact_circuit") is not False
                        or reference.get("cap_applied") is not True
                        or isinstance(reference.get("max_bond_reached"), bool)
                        or not isinstance(reference.get("max_bond_reached"), int)
                        or not 1 <= reference["max_bond_reached"] <= case_definition.cap
                    ):
                        add(f"mps_reference_contract_mismatch_{name}")
                try:
                    discarded_weight = _finite_nonnegative_number(
                        reference.get("discarded_weight"),
                        label="reference.discarded_weight",
                    )
                    reference_norm = _finite_nonnegative_number(
                        reference.get("norm_squared"),
                        label="reference.norm_squared",
                    )
                    candidate_norm = _finite_nonnegative_number(
                        comparison.get("candidate_norm_squared"),
                        label="comparison.candidate_norm_squared",
                    )
                    reported_reference_norm = _finite_nonnegative_number(
                        comparison.get("reference_norm_squared"),
                        label="comparison.reference_norm_squared",
                    )
                    overlap_squared = _finite_nonnegative_number(
                        comparison.get("overlap_absolute_squared"),
                        label="comparison.overlap_absolute_squared",
                    )
                    fidelity = _finite_nonnegative_number(
                        comparison.get("state_fidelity"),
                        label="comparison.state_fidelity",
                    )
                    fidelity_error = _finite_nonnegative_number(
                        comparison.get("fidelity_error"),
                        label="comparison.fidelity_error",
                    )
                    norm_absolute_error = _finite_nonnegative_number(
                        comparison.get("norm_squared_absolute_error"),
                        label="comparison.norm_squared_absolute_error",
                    )
                    norm_relative_error = _finite_nonnegative_number(
                        comparison.get("norm_squared_relative_error"),
                        label="comparison.norm_squared_relative_error",
                    )
                except ValueError:
                    add(f"nonfinite_correctness_comparison_{name}")
                    continue
                if reference_norm <= 0.0 or candidate_norm <= 0.0:
                    add(f"zero_norm_correctness_state_{name}")
                    continue
                if not math.isclose(
                    discarded_weight,
                    float(reference.get("discarded_weight", math.nan)),
                    rel_tol=0.0,
                    abs_tol=0.0,
                ):
                    add(f"invalid_reference_discarded_weight_{name}")
                if not math.isclose(
                    reference_norm,
                    reported_reference_norm,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                ):
                    add(f"reference_norm_mismatch_{name}")
                expected_fidelity = overlap_squared / (reference_norm * candidate_norm)
                if not math.isclose(
                    fidelity, expected_fidelity, rel_tol=1.0e-12, abs_tol=1.0e-15
                ):
                    add(f"fidelity_inconsistent_{name}")
                if not math.isclose(
                    fidelity_error,
                    abs(1.0 - fidelity),
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                ):
                    add(f"fidelity_error_inconsistent_{name}")
                if not math.isclose(
                    norm_absolute_error,
                    abs(candidate_norm - reference_norm),
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                ):
                    add(f"norm_error_inconsistent_{name}")
                expected_relative = abs(candidate_norm - reference_norm) / max(
                    abs(reference_norm), 1.0e-30
                )
                if not math.isclose(
                    norm_relative_error,
                    expected_relative,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                ):
                    add(f"norm_relative_error_inconsistent_{name}")
                if fidelity_error > fidelity_limit:
                    add(f"fidelity_gate_violation_{name}")
                if norm_relative_error > norm_limit:
                    add(f"norm_gate_violation_{name}")
                if comparison.get("passed") is not True:
                    add(f"comparison_marked_failed_{name}")
                if comparison.get("tolerances") != {
                    "fidelity_error": fidelity_limit,
                    "norm_squared_relative_error": norm_limit,
                }:
                    add(f"comparison_tolerance_mismatch_{name}")
            if correctness.get("case_count") != len(expected_cases):
                add("correctness_case_count_mismatch")
            if correctness.get("passed_case_count") != len(passed_names):
                add("correctness_passed_count_mismatch")
            if correctness.get("passed_cases") != passed_names:
                add("correctness_passed_case_list_mismatch")
            if correctness.get("failed_cases") != failed_names:
                add("correctness_failed_case_list_mismatch")
            if correctness.get("passed") is not (
                len(failed_names) == 0 and len(passed_names) == len(expected_cases)
            ):
                add("correctness_summary_inconsistent")
            if failed_names or correctness.get("passed") is not True:
                add("correctness_failed")

    hardware = payload.get("hardware_inventory")
    if not isinstance(hardware, dict):
        add("missing_hardware_inventory")
    else:
        device_names = sorted({str(row.get("device_name", "")) for row in rows})
        capabilities = sorted({str(row.get("device_capability", "")) for row in rows})
        try:
            total_memories = sorted(
                {
                    _positive_int_value(
                        row.get("device_total_memory_bytes"),
                        label="device_total_memory_bytes",
                    )
                    for row in rows
                }
            )
        except ValueError:
            total_memories = []
            add("invalid_rank_device_memory")
        runtimes = [row.get("runtime") for row in rows]
        if all(isinstance(item, dict) for item in runtimes):
            runtime_summary = {
                "torch_versions": sorted(
                    {str(item.get("torch_version")) for item in runtimes}
                ),
                "torch_cuda_versions": sorted(
                    {str(item.get("torch_cuda_version")) for item in runtimes}
                ),
                "python_versions": sorted(
                    {str(item.get("python_version")) for item in runtimes}
                ),
                "platforms": sorted({str(item.get("platform")) for item in runtimes}),
            }
        else:
            runtime_summary = {}
            add("missing_rank_runtime_inventory")
        expected_inventory = {
            "device_names": device_names,
            "device_capabilities": capabilities,
            "device_total_memory_bytes": total_memories,
            "hostnames": sorted(host_counts),
            "rank_gpu_counts": host_counts,
            **runtime_summary,
        }
        for field, expected in expected_inventory.items():
            if hardware.get(field) != expected:
                add(f"hardware_inventory_{field}_mismatch")
        if len(device_names) != 1 or len(capabilities) != 1 or len(total_memories) != 1:
            add("heterogeneous_rank_gpu_hardware")
        if len(runtime_summary.get("torch_versions", [])) != 1:
            add("heterogeneous_torch_versions")
        if len(runtime_summary.get("torch_cuda_versions", [])) != 1:
            add("heterogeneous_torch_cuda_versions")
        if len(runtime_summary.get("python_versions", [])) != 1:
            add("heterogeneous_python_versions")

    runtime_rows = [
        row.get("runtime") for row in rows if isinstance(row.get("runtime"), dict)
    ]
    if len(runtime_rows) == len(rows) and isinstance(environment, dict):
        first_switches = runtime_rows[0].get("mps_environment")
        if not all(
            isinstance(item.get("mps_environment"), dict)
            and item.get("mps_environment") == first_switches
            for item in runtime_rows
        ):
            add("heterogeneous_mps_environment")
        expected_switches = (
            dict(first_switches) if isinstance(first_switches, dict) else {}
        )
        if environment.get("mps_switches") != expected_switches:
            add("environment_mps_switches_mismatch")
        expected_drivers = sorted(
            {
                str(item.get("svd_driver"))
                for item in runtime_rows
                if isinstance(item.get("svd_driver"), str)
            }
        )
        if environment.get("svd_drivers") != expected_drivers:
            add("environment_svd_drivers_mismatch")

    if payload.get("validation_blockers") not in (None, []):
        add("artifact_previously_failed_validation")

    return tuple(blockers)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


@contextlib.contextmanager
def _transport_session(
    args: argparse.Namespace,
    *,
    device: torch.device,
    host: str,
    rank: int,
    expected_ipc_peers: tuple[int, ...],
) -> Iterator[CudaIpcSession | None]:
    if args.transport not in ("cuda-ipc", "cuda-ipc-deferred-nccl"):
        yield None
        return
    visible_devices = discover_local_cuda_devices()
    config = CudaIpcTransportConfig(
        slot_count=args.slot_count,
        slot_bytes=args.slot_bytes,
        max_tensor_bytes=args.max_tensor_bytes,
        exchange_timeout_seconds=args.timeout_seconds,
        setup_timeout_seconds=args.setup_timeout_seconds,
        poll_interval_seconds=0.0002,
    )
    print(
        f"[rank {rank}] phase=bootstrap_cuda_ipc expected_peers={expected_ipc_peers}",
        flush=True,
    )
    session = bootstrap_cuda_ipc_local_exchange(
        device=device,
        visible_devices=visible_devices,
        host_id=host,
        config=config,
    )
    with session:
        if session.ipc_peer_ranks != expected_ipc_peers:
            raise RuntimeError(
                "CUDA IPC peer routing mismatch: "
                f"rank={rank} expected={expected_ipc_peers} "
                f"actual={session.ipc_peer_ranks}"
            )
        yield session


def run(args: argparse.Namespace) -> int:
    mps_environment = configure_measured_environment(args.mps_switches)
    manifest_path = Path(args.manifest)
    manifest, manifest_digest = load_manifest(manifest_path)
    primary = primary_case(manifest)
    all_precision = precision_cases(manifest)
    all_cases = (*all_precision, primary)
    gates_by_case = {case.name: gates_for(case) for case in all_cases}
    gate_counts = {case.name: len(gates_by_case[case.name]) for case in all_cases}
    gate_digests = {
        case.name: gate_digest(gates_by_case[case.name]) for case in all_cases
    }

    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable")
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError("launch this benchmark with torchrun")
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=max(600.0, args.timeout_seconds * 5.0)),
        )
    if not torch.cuda.is_available():
        raise RuntimeError("strong-scaling evidence requires CUDA")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size not in set(int(value) for value in manifest["world_sizes"]):
        raise RuntimeError(
            f"torchrun world size {world_size} is not declared by the manifest"
        )
    precision = precision_cases_for_world(manifest, world_size)
    unsupported_precision = tuple(
        case for case in all_precision if case.wires < world_size
    )
    if rank == 0 and unsupported_precision:
        print(
            "[rank 0] precision cases unsupported at "
            f"world_size={world_size}: "
            + ", ".join(case.name for case in unsupported_precision),
            flush=True,
        )
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} GPUs"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    host = socket.gethostname()
    if rank == 0:
        print(
            "[rank 0] phase=measured_environment "
            f"mps_switches={mps_environment} "
            f"switch_profile={args.mps_switches}",
            flush=True,
        )

    host_table: list[str | None] = [None] * world_size
    dist.all_gather_object(host_table, host)
    hosts = [str(value) for value in host_table]
    expected_ipc_peers = tuple(
        peer
        for peer, peer_host in enumerate(hosts)
        if peer != rank and peer_host == host
    )
    cross_host_neighbors = tuple(
        peer
        for peer in (rank - 1, rank + 1)
        if 0 <= peer < world_size and hosts[peer] != host
    )
    single_host = len(set(hosts)) == 1
    local_world_size = max(1, sum(1 for peer_host in hosts if peer_host == host))
    declared_local_world_size = os.environ.get("LOCAL_WORLD_SIZE")
    if declared_local_world_size is not None:
        try:
            declared_local_world_size = int(declared_local_world_size)
        except ValueError as error:
            raise RuntimeError("LOCAL_WORLD_SIZE must be an integer") from error
        if declared_local_world_size != local_world_size:
            raise RuntimeError(
                "LOCAL_WORLD_SIZE disagrees with observed rank host placement: "
                f"declared={declared_local_world_size} observed={local_world_size}"
            )
    if local_rank != rank % local_world_size:
        raise RuntimeError(
            "LOCAL_RANK disagrees with the observed contiguous rank placement: "
            f"rank={rank} local_rank={local_rank} "
            f"local_world_size={local_world_size}"
        )
    node_names = list(dict.fromkeys(hosts))
    node_rank = node_names.index(host)

    print(
        f"[rank {rank}/{world_size}] phase=warmup_nccl_p2p "
        f"host={host} device={torch.cuda.get_device_name(device)}",
        flush=True,
    )
    warmup_mps_neighbor_communicators(device)

    properties = torch.cuda.get_device_properties(device)
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P
    session: CudaIpcSession | None = None
    exit_code = 0
    try:
        with _transport_session(
            args,
            device=device,
            host=host,
            rank=rank,
            expected_ipc_peers=expected_ipc_peers,
        ) as active_session:
            session = active_session
            if session is not None:
                fallback_transport: MPSTensorTransport = (
                    DeferredNcclMPSTensorTransport()
                    if args.transport == "cuda-ipc-deferred-nccl"
                    else TORCH_DISTRIBUTED_P2P
                )
                transport = session.transport(
                    fallback_transport=fallback_transport,
                )
                if expected_ipc_peers and not hasattr(transport, "ipc_peer_ranks"):
                    raise RuntimeError(
                        "same-host peers exist but no CUDA IPC transport was built"
                    )
                if not expected_ipc_peers and transport is not fallback_transport:
                    raise RuntimeError(
                        "no same-host peers exist but a CUDA IPC transport was built"
                    )
            else:
                transport = TORCH_DISTRIBUTED_P2P

            irs = {
                case.name: _make_circuit_ir(
                    case,
                    gates_by_case[case.name],
                    device,
                )
                for case in (*precision, primary)
            }
            reset_mps_gram_eigh_stats()
            reset_mps_svd_fallback_stats()
            if _mps_environment_snapshot() != mps_environment:
                raise RuntimeError("MPS switches changed during setup")
            last_primary_result, measurements = _measure_primary(
                ir=irs[primary.name],
                case=primary,
                manifest=manifest,
                transport_mode=args.transport,
                rank=rank,
                device=device,
                session=session,
                selected_transport=transport,
                single_host=single_host,
                expected_ipc_peers=expected_ipc_peers,
                cross_host_neighbors=cross_host_neighbors,
            )
            factorization_stats = {
                "scope": FACTORIZATION_STATS_SCOPE,
                "gram_eigh": mps_gram_eigh_stats(),
                "svd_fallback": mps_svd_fallback_stats(),
            }
            if _mps_environment_snapshot() != mps_environment:
                raise RuntimeError("MPS switches changed during measurement")
            primary_candidate = _cpu_candidate(last_primary_result, rank=rank)
            primary_driver = last_primary_result.shard_state.config.svd_driver
            del last_primary_result
            torch.cuda.synchronize(device)
            primary_tensors, primary_execution = primary_candidate
            if rank == 0:
                if primary_tensors is None:
                    raise RuntimeError(
                        "rank 0 did not capture the primary candidate MPS"
                    )
            else:
                assert primary_tensors is None

            precision_candidates: dict[str, tuple[torch.Tensor, ...]] = {}
            for case in precision:
                print(
                    f"[rank {rank}] phase=precision case={case.name}",
                    flush=True,
                )
                result = _run_forward(
                    irs[case.name],
                    case=case,
                    device=device,
                    transport=transport,
                )
                captured = _cpu_candidate(result, rank=rank)
                del result
                torch.cuda.synchronize(device)
                captured_tensors, _ = captured
                if rank == 0:
                    if captured_tensors is None:
                        raise RuntimeError(
                            "rank 0 did not capture precision candidate MPS"
                        )
                    precision_candidates[case.name] = captured_tensors
                else:
                    assert captured_tensors is None

        last_accounting = measurements["iteration_accounting"][-1]["result_accounting"]
        last_transport = measurements["iteration_accounting"][-1]["transport_stats"]
        local_record = {
            "rank": rank,
            "local_rank": local_rank,
            "node_rank": node_rank,
            "hostname": host,
            "device": str(device),
            "device_name": str(properties.name),
            "device_capability": f"{properties.major}.{properties.minor}",
            "device_total_memory_bytes": int(properties.total_memory),
            "local_world_size": local_world_size,
            "world_size": world_size,
            "runtime": {
                "torch_version": str(torch.__version__),
                "torch_cuda_version": str(torch.version.cuda),
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "switch_profile": args.mps_switches,
                "mps_environment": _mps_environment_snapshot(),
                "svd_driver": primary_driver,
            },
            "factorization_stats": factorization_stats,
            "gate_digests_sha256": gate_digests,
            "host_samples_seconds": measurements["host_samples_seconds"],
            "device_samples_seconds": measurements["device_samples_seconds"],
            "memory_allocated_samples_bytes": measurements[
                "memory_allocated_samples_bytes"
            ],
            "memory_reserved_samples_bytes": measurements[
                "memory_reserved_samples_bytes"
            ],
            "peak_allocated_bytes": measurements["peak_allocated_bytes"],
            "peak_reserved_bytes": measurements["peak_reserved_bytes"],
            "iteration_accounting": measurements["iteration_accounting"],
            "last_result_accounting": last_accounting,
            "last_iteration_transport_stats": last_transport,
            "last_iteration_link_stats": measurements["last_link_stats"],
            "last_iteration_exchange_stats": measurements["last_exchange_stats"],
            "execution": primary_execution,
        }
        gathered: list[dict[str, Any] | None] = [None] * world_size
        dist.all_gather_object(gathered, local_record)
        complete_records = [record for record in gathered if record is not None]
        if len(complete_records) != world_size:
            raise RuntimeError("failed to gather every rank record")

        if rank == 0:
            try:
                ordered = sorted(
                    complete_records,
                    key=lambda record: int(record["rank"]),
                )
                correctness_cases: list[dict[str, Any]] = []
                print(
                    f"[rank 0] phase=independent_reference case={primary.name}",
                    flush=True,
                )
                correctness_cases.append(
                    _correctness_case(
                        case=primary,
                        gates=gates_by_case[primary.name],
                        candidate=primary_tensors,
                        manifest=manifest,
                        cutoff=float(manifest["cutoff"]),
                    )
                )
                for case in precision:
                    print(
                        f"[rank 0] phase=independent_reference case={case.name}",
                        flush=True,
                    )
                    correctness_cases.append(
                        _correctness_case(
                            case=case,
                            gates=gates_by_case[case.name],
                            candidate=precision_candidates[case.name],
                            manifest=manifest,
                            cutoff=float(manifest["cutoff"]),
                        )
                    )
                payload = _build_payload(
                    args=args,
                    manifest_path=manifest_path,
                    manifest=manifest,
                    manifest_digest=manifest_digest,
                    primary=primary,
                    precision=precision,
                    gate_counts=gate_counts,
                    gate_digests=gate_digests,
                    rank_records=ordered,
                    correctness=_correctness_summary(correctness_cases),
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
                    f"[summary] world_size={world_size} node_count={payload['node_count']} "
                    f"median={payload['timing']['median_seconds']:.6f}s "
                    f"correctness={payload['correctness']['passed']} "
                    f"validation_blockers={len(blockers)}",
                    flush=True,
                )
                exit_code = 2 if blockers else 0
            except Exception:
                traceback.print_exc()
                exit_code = 2
        status = [exit_code]
        dist.broadcast_object_list(status, src=0)
        exit_code = int(status[0])
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return exit_code


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
