#!/usr/bin/env python3
"""Measure fixed-workload statevector strong scaling under torchrun.

Each invocation measures one world size. Artifacts are development evidence:
they retain rank-level timings, memory, communication and invariant checks but
cannot satisfy the ISSUE-044 production release gate by themselves.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import uuid
import zipfile
from email.parser import BytesParser
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
if not sys.flags.isolated and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import flagquantum as fq  # noqa: E402
import flagquantum.runtime as fqr  # noqa: E402
from flagquantum.runtime.executors.statevector.forward import (  # noqa: E402
    _storage_global_indices,
)
from flagquantum.runtime.executors.statevector.forward_executor import (  # noqa: E402
    execute_torch_distributed_statevector,
)

SCHEMA = "flagquantum.statevector.strong_scaling.v1"


PROFILES = {
    "default": {},
    "canonical": {"persistent_qubit_layout": False},
    "serial": {"pipeline_pair_exchange": False},
    "unfused": {"fuse_cross_shard_gates": False},
}
FAMILIES = (
    "fixed",
    "chain",
    "random",
    "random-h",
    "random-x-ry",
    "random-xx-yy",
    "random-zz-ring",
    "diagonal",
    "mixed",
    "product-idle",
    "product-control",
    "product-simple-control",
    "product-mixing",
)


def _wheel_identity(wheel: Path) -> dict[str, Any]:
    """Compare the imported installation with the complete wheel package tree."""
    if not sys.flags.isolated:
        raise ValueError("--installed-wheel requires python -I on each worker")
    if os.getenv("FQ_TRITON_AOT_DIRECTORY"):
        raise ValueError("Unset FQ_TRITON_AOT_DIRECTORY for installed wheel runs")
    package = metadata.distribution("flagquantum")
    root = Path(str(package.locate_file(""))).resolve()
    installed = root / "flagquantum"
    if (
        not root.is_relative_to(Path(sys.prefix).resolve())
        or installed.is_symlink()
        or installed == REPO_ROOT / "flagquantum"
        or Path(fq.__file__).resolve() != installed / "__init__.py"
    ):
        raise ValueError("Expected a non-editable FlagQuantum installation")
    files = {
        path.relative_to(root).as_posix()
        for path in installed.rglob("*")
        if path.is_file() and path.suffix != ".pyc"
    }
    with wheel.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
        with zipfile.ZipFile(stream) as archive:
            headers = [
                name
                for name in archive.namelist()
                if name.endswith(".dist-info/METADATA")
            ]
            if len(headers) != 1:
                raise ValueError("Expected one wheel distribution")
            info = BytesParser().parsebytes(archive.read(headers[0]))
            if (
                info.get("Name", "").lower() != "flagquantum"
                or info.get("Version") != package.version
            ):
                raise ValueError("Installed distribution differs from wheel")
            members = [
                item.filename
                for item in archive.infolist()
                if item.filename.startswith("flagquantum/") and not item.is_dir()
            ]
            if len(members) != len(files) or set(members) != files:
                raise ValueError("Installed file set differs from wheel")
            for name in members:
                path = root / name
                if path.resolve() != path or path.read_bytes() != archive.read(name):
                    raise ValueError(f"Installed file differs from wheel: {name}")
    return {
        "version": package.version,
        "sha256": digest,
        "package_files": len(files),
        "cuda_binaries": sum(name.endswith(".cubin") for name in files),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def _cache_files(directory: Path) -> set[Path]:
    return {p for p in directory.rglob("*.cubin") if p.is_file()}


def _check_worker_build(build: dict[str, Any] | None, device: torch.device) -> None:
    """Reject mixed wheels or drivers before entering the measured workload."""
    digest = hashlib.sha256(json.dumps(build, sort_keys=True).encode()).digest()
    local = torch.tensor(list(digest), dtype=torch.uint8, device=device)
    peers = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, local)
    if any(not torch.equal(local, other) for other in peers):
        raise ValueError("Workers disagree on installed wheel or benchmark driver")


def build_workload(
    n_wires: int,
    depth: int,
    device: torch.device,
    *,
    family: str = "fixed",
    dtype: torch.dtype = torch.complex64,
    seed: int = 618,
) -> fq.Circuit:
    """Build a deterministic fixed circuit whose IR is world-size independent."""

    if n_wires < 6 or depth < 1:
        raise ValueError("n_wires >= 6 and depth >= 1 required")
    if family not in FAMILIES:
        raise ValueError(f"unknown workload {family}")
    circuit = fq.Circuit(n_wires, device=device, dtype=dtype)
    if family != "fixed":
        rng = random.Random(seed)
        if family.startswith("product-"):
            for q in range(n_wires):
                circuit.ry(q, rng.uniform(-2, 2))
                if family != "product-simple-control":
                    circuit.rz(q, rng.random()).rx(q, rng.random())
            active = n_wires - 3
            for layer in range(depth):
                for q in range(3, n_wires - 1):
                    circuit.cx(q, q + 1).rx(q, rng.random())
                if family != "product-idle":
                    for q in range(3):
                        target = 3 + (2 + q + layer) % active
                        partner = 3 + (17 - q) % active
                        circuit.cx(q, target).cz(partner, q)
                        if family == "product-mixing":
                            circuit.rx(q, rng.random())
            return circuit
        for wire in range(n_wires):
            # Consume the same draws so changing the preparation alone
            # preserves the exact random pairings and rotation angles.
            angle = rng.uniform(-2, 2)
            if family in ("random-h", "random-xx-yy", "random-zz-ring"):
                circuit.h(wire)
            else:
                if family == "random-x-ry":
                    circuit.x(wire)
                circuit.ry(wire, angle)
        for _ in range(depth):
            if family == "chain":
                for wire in range(n_wires - 1):
                    circuit.cx(wire, wire + 1).rx(wire, rng.random())
            elif family.startswith("random"):
                order = list(range(n_wires))
                rng.shuffle(order)
                if family == "random-zz-ring":
                    for i, wire in enumerate(order):
                        circuit.rzz(wire, order[(i + 1) % n_wires], 0.33)
                    for wire in range(n_wires):
                        circuit.rx(wire, 0.74)
                    continue
                for i in range(0, n_wires - 1, 2):
                    target, control = order[i : i + 2]
                    if family == "random-xx-yy":
                        circuit.rxx(control, target, rng.random())
                        circuit.ryy(control, target, rng.random())
                    else:
                        circuit.gate("cry", (control, target), theta=rng.random())
                    circuit.cz(control, target).rx(target, rng.random())
            elif family == "diagonal":
                for wire in range(n_wires):
                    circuit.rz(wire, rng.random()).rzz(
                        wire, (wire + 1) % n_wires, rng.random()
                    )
            else:
                last = n_wires - 1
                circuit.rx(last, rng.random()).ry(last, rng.random())
                circuit.rxx(last, 0, rng.random()).cy(1, last)
                circuit.swap(last - 2, last).ryy(last, last - 3, rng.random())
        return circuit
    for layer in range(depth):
        scale = float(layer + 1)
        a = layer % n_wires
        b = (layer * 5 + 3) % n_wires
        c = (layer * 7 + n_wires - 1) % n_wires
        if b == a:
            b = (b + 1) % n_wires
        if c in {a, b}:
            c = (c + 2) % n_wires
        while c in {a, b}:
            c = (c + 1) % n_wires
        circuit.h(a).rx(b, 0.013 * scale).rz(c, -0.017 * scale)
        circuit.cx(a, b).ry(c, 0.011 * scale).cx(b, c)
        circuit.phase(a, 0.007 * scale).rzz(a, c, -0.009 * scale)
    return circuit


def _workload_id(circuit: fq.Circuit) -> str:
    ir = circuit.to_ir().to_dict()
    # The rank-local CUDA ordinal is placement metadata.
    logical = {key: ir[key] for key in ("n_wires", "dtype", "instructions")}
    return hashlib.sha256(json.dumps(logical, sort_keys=True).encode()).hexdigest()


def _logical_indices(result: Any, start: int, end: int) -> torch.Tensor:
    indices = _storage_global_indices(result.shard_state, start, end, plan=result.plan)
    n = result.plan.n_qubits
    mapping = tuple(result.logical_to_physical_qubits)
    if mapping == tuple(range(n)):
        return indices
    if sorted(mapping) != list(range(n)):
        raise ValueError("invalid logical placement")
    logical = torch.zeros_like(indices)
    for wire, physical in enumerate(mapping):
        logical |= ((indices >> (n - 1 - physical)) & 1) << (n - 1 - wire)
    return logical


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _invariants(result: Any, device: torch.device) -> dict[str, Any]:
    """Check logical observables with bounded workspace after rank placement."""
    shard = result.shard_state
    observed_wires = tuple(range(min(3, result.plan.n_qubits)))
    packed = torch.zeros(len(observed_wires) + 5, dtype=torch.float64, device=device)
    # Index and sign buffers for a whole shard can exceed the state itself.
    chunk = 1 << 20
    for start in range(0, shard.shard.local_amplitudes, chunk):
        end = min(start + chunk, shard.shard.local_amplitudes)
        probabilities = shard.amplitudes[:, start:end].abs().square().sum(dim=0)
        indices = _logical_indices(result, start, end)
        values = [probabilities.sum(dtype=torch.float64)]
        for wire in observed_wires:
            bits = (indices >> (result.plan.n_qubits - wire - 1)) & 1
            signs = 1 - 2 * bits.to(probabilities.dtype)
            values.append((probabilities * signs).sum(dtype=torch.float64))
        # Two signed sums of complex amplitudes also detect phase errors.
        data = shard.amplitudes[0, start:end]
        for seed in (618, 2903):
            mixed = (indices ^ seed) * 2654435761
            signs = 1 - 2 * (((mixed ^ (mixed >> 17)) * (seed + 2) >> 29) & 1).to(
                probabilities.dtype
            )
            projection = (data * signs).sum(dtype=torch.complex128)
            values.extend((projection.real, projection.imag))
        packed += torch.stack(values)
    if dist.get_world_size() > 1:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    return {
        "norm": float(packed[0]),
        "projections": packed[-4:].tolist(),
        "z_expectations": {
            str(wire): float(packed[index + 1])
            for index, wire in enumerate(observed_wires)
        },
    }


def _dense_error(result: Any, dense: torch.Tensor) -> float:
    state = result.shard_state.amplitudes
    indices = _logical_indices(result, 0, state.shape[1]).cpu()
    return float((state.cpu() - dense[:, indices]).abs().max())


def _reference_error(actual: dict[str, Any], reference: dict[str, Any]) -> float:
    def values(row: dict[str, Any]) -> list[float]:
        return [row["norm"], *row["z_expectations"].values(), *row["projections"]]

    diff = [abs(a - b) for a, b in zip(values(actual), values(reference), strict=True)]
    return max(diff) if all(map(math.isfinite, diff)) else math.inf


def _run_once(
    circuit: fq.Circuit,
    *,
    device: torch.device,
    options: dict[str, Any],
) -> tuple[Any, float, float]:
    dist.barrier()
    _sync(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    started = time.perf_counter()
    result = fqr.run_native(
        circuit, mode="distributed_statevector", device=device, **options
    )
    end.record()
    _sync(device)
    host_seconds = time.perf_counter() - started
    device_seconds = float(start.elapsed_time(end)) / 1000.0
    dist.barrier()
    return result, host_seconds, device_seconds


def _timing(samples: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(samples)
    return {
        "samples_seconds": samples,
        "sample_count": len(samples),
        "median_seconds": statistics.median(samples),
        "mean_seconds": mean,
        "coefficient_of_variation": (
            statistics.pstdev(samples) / mean if len(samples) > 1 and mean else 0.0
        ),
    }


def _communication_tiers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use measured peer counters, including mixed local and remote routes."""
    intra = max(row["intra_node_communication_bytes"] for row in rows)
    inter = max(row["inter_node_communication_bytes"] for row in rows)
    complete = all(
        row["intra_node_communication_bytes"] + row["inter_node_communication_bytes"]
        == row["communication_bytes"]
        for row in rows
    )
    route = "none"
    if not complete:
        route = "unclassified"
    elif inter:
        route = "inter_node_collective"
    elif intra:
        route = "intra_node_collective"
    return {
        "route_classification": route,
        "intra_node_logical_bytes_per_rank_max": intra,
        "inter_node_logical_bytes_per_rank_max": inter,
        "physical_route": "topology_dependent_nccl_collective",
    }


def _validate_measurements(payload: dict[str, Any]) -> list[str]:
    """Cross-check native measurements against rank-local evidence."""
    blockers = []
    rows = payload["rank_timings"]
    world = payload["world_size"]
    local = payload["local_world_size"]
    workload = payload["workload"]
    n = workload["n_wires"]
    dtype = workload["dtype"]
    semantics = "sharded_across_ranks" if world > 1 else "single_device_fast_path"
    if (
        world < 1
        or local < 1
        or world != local * payload["node_count"]
        or len({(r["hostname"], r["node_rank"]) for r in rows}) != payload["node_count"]
        or len({(r["hostname"], r["local_rank"]) for r in rows}) != world
        or any(
            r["local_rank"] != r["rank"] % local or r["node_rank"] != r["rank"] // local
            for r in rows
        )
    ):
        blockers.append("inconsistent_rank_topology")
    if any(r.get("installed_wheel") != payload.get("installed_wheel") for r in rows):
        blockers.append("rank_wheel_mismatch")
    if any(r.get("workload_sha256") != payload["workload_sha256"] for r in rows):
        blockers.append("rank_workload_mismatch")
    if len({tuple(r["logical_to_physical_qubits"]) for r in rows}) != 1:
        blockers.append("rank_layout_mismatch")
    for row in rows:
        owner = row.get("rank_ownership", {})
        if (
            owner.get("rank") != row["rank"]
            or owner.get("local_amplitudes", 0) * world != 1 << n
            or owner.get("dtype") != f"torch.{dtype}"
            or owner.get("device") != row["device"]
            or row["local_state_bytes"] * world
            != (1 << n) * getattr(torch, dtype).itemsize
            or row["peak_memory_bytes"] < row["local_state_bytes"]
            or sorted(row["logical_to_physical_qubits"]) != list(range(n))
            or row["distribution_semantics"] != semantics
            or payload["distribution_semantics"] != semantics
        ):
            blockers.append("invalid_rank_ownership")
            break
    for key, timing in (
        ("host_samples_seconds", "timing"),
        ("device_samples_seconds", "device_timing"),
    ):
        samples = payload[timing]["samples_seconds"]
        if (
            not rows
            or len(samples) != payload[timing]["sample_count"]
            or any(
                len(r[key]) != len(samples)
                or any(not math.isfinite(t) or t <= 0 for t in r[key])
                for r in rows
            )
            or samples != [max(r[key][i] for r in rows) for i in range(len(samples))]
        ):
            blockers.append(f"invalid_{key}")
    return blockers


def validate_payload(payload: dict[str, Any]) -> tuple[str, ...]:
    blockers = []
    if payload.get("schema_version") != SCHEMA:
        blockers.append("invalid_schema")
    if payload.get("artifact_class") != "measured_development_run":
        blockers.append("invalid_artifact_class")
    if payload.get("scalability_claim_allowed") is not False:
        blockers.append("development_artifact_must_reject_scalability_claim")
    if payload.get("release_gate_allowed") is not False:
        blockers.append("development_artifact_must_reject_release")
    if len(payload.get("rank_timings", [])) != int(payload.get("world_size", 0)):
        blockers.append("incomplete_rank_timings")
    if len(payload.get("rank_peak_memory_bytes", [])) != int(
        payload.get("world_size", 0)
    ):
        blockers.append("incomplete_rank_memory")
    world_size = int(payload.get("world_size", 0))
    rows = payload.get("rank_timings", [])
    if {row.get("rank") for row in rows} != set(range(world_size)):
        blockers.append("invalid_rank_coverage")
    placements = payload.get("rank_placement", [])
    if len(placements) != world_size or any(
        not placement.get("hostname") for placement in placements
    ):
        blockers.append("incomplete_rank_placement")
    node_count = int(payload.get("node_count", 0))
    if placements and len({row.get("hostname") for row in placements}) != node_count:
        blockers.append("node_count_does_not_match_placement")
    communication_tiers = payload.get("communication_tiers", {})
    if communication_tiers.get("route_classification") == "unclassified":
        blockers.append("incomplete_peer_communication_accounting")
    if node_count > 1 and not (
        communication_tiers.get("route_classification") == "inter_node_collective"
        and int(communication_tiers.get("inter_node_logical_bytes_per_rank_max", 0)) > 0
    ):
        blockers.append("missing_inter_node_communication_evidence")
    correctness = payload.get("correctness", {})
    if not correctness.get("passed"):
        blockers.append("correctness_invariants_failed")
    if int(payload.get("timing", {}).get("sample_count", 0)) < 3:
        blockers.append("insufficient_timing_samples")
    if "execution" in payload:
        try:
            blockers.extend(_validate_measurements(payload))
        except (KeyError, TypeError, AttributeError, ValueError):
            blockers.append("malformed_native_measurements")
    return tuple(blockers)


def _gather_rank_rows(
    row: dict[str, Any], device: torch.device
) -> list[dict[str, Any]]:
    """Collect variable-length JSON records without optional NumPy or pickle."""
    world = dist.get_world_size()
    payload = json.dumps(row, separators=(",", ":")).encode("utf-8")
    maximum = torch.tensor(len(payload), device=device, dtype=torch.long)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    buffer = torch.zeros(int(maximum.item()), dtype=torch.uint8, device=device)
    buffer[: len(payload)].copy_(
        torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    )
    gathered = [torch.empty_like(buffer) for _ in range(world)]
    dist.all_gather(gathered, buffer)
    if dist.get_rank() != 0:
        return []
    return [json.loads(bytes(item.cpu().tolist()).rstrip(b"\x00")) for item in gathered]


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.repetitions < 3 or args.warmup < 0:
        raise ValueError("repetitions >= 3 and warmup >= 0 required")
    if not math.isfinite(args.norm_tolerance) or args.norm_tolerance <= 0:
        raise ValueError("positive finite tolerance required")
    if (
        args.exchange_buffer_bytes is not None
        and args.exchange_buffer_bytes < 4 * getattr(torch, args.dtype).itemsize
    ):
        raise ValueError("exchange buffer too small for one amplitude per slot")
    build = _wheel_identity(args.installed_wheel) if args.installed_wheel else None
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if not torch.cuda.is_available():
        raise RuntimeError("strong-scaling evidence requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    from flagquantum.runtime.executors.statevector.sharding.communication.socket_policy import (
        forward_group,
    )

    dtype = getattr(torch, args.dtype)
    circuit = build_workload(
        args.n_wires,
        args.depth,
        device,
        family=args.family,
        seed=args.seed,
        dtype=dtype,
    )
    setup = time.perf_counter()
    with forward_group(
        circuit.to_ir(),
        device,
        automatic=args.transport != "standard"
        and args.profile == "default"
        and args.exchange_buffer_bytes is None,
        socket_job=args.transport == "socket-auto",
        detect=args.transport == "detect",
    ) as transport:
        setup_seconds = time.perf_counter() - setup
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
        node_rank = int(os.environ.get("GROUP_RANK", os.environ.get("NODE_RANK", 0)))
        _check_worker_build(build, device)
        workload_sha256 = _workload_id(circuit)
        options = dict(PROFILES[args.profile])
        if args.exchange_buffer_bytes is not None:
            options["exchange_buffer_bytes"] = args.exchange_buffer_bytes
        cache_dir = os.getenv("TRITON_CACHE_DIR") if build else None
        cache = Path(cache_dir) if cache_dir else None
        before = _cache_files(cache) if cache else set()
        torch.cuda.reset_peak_memory_stats(device)
        cold_result, cold_host, cold_device = _run_once(
            circuit, device=device, options=options
        )
        if not hasattr(cold_result, "shard_state") or cold_result.backend != "nccl":
            raise RuntimeError(
                "native measurement requires the rank-local NCCL executor"
            )
        cold_peak = torch.cuda.max_memory_allocated(device)
        del cold_result
        for _ in range(args.warmup):
            _run_once(
                circuit,
                device=device,
                options=options,
            )
        torch.cuda.reset_peak_memory_stats(device)
        host_samples: list[float] = []
        device_samples: list[float] = []
        last_result = None
        for _ in range(args.repetitions):
            # Release the previous owned shard before allocating its successor.
            last_result = None
            last_result, host_seconds, device_seconds = _run_once(
                circuit,
                device=device,
                options=options,
            )
            host_samples.append(host_seconds)
            device_samples.append(device_seconds)
        assert last_result is not None
        peak_memory = int(torch.cuda.max_memory_allocated(device))
        # Sample outside the synchronized timing loop. The unfused reference
        # may compile additional kernels even when the default uses only AOT.
        measured = _cache_files(cache) if cache else set()
        invariants = _invariants(last_result, device)
        rank_row = {
            "rank": rank,
            "workload_sha256": workload_sha256,
            "group_setup_seconds": setup_seconds,
            "transport_decision": transport,
            "cold_host_seconds": cold_host,
            "cold_device_seconds": cold_device,
            "cold_peak_memory_bytes": cold_peak,
            "rank_ownership": last_result.shard_state.summary(),
            "distribution_semantics": last_result.summary()["distribution_semantics"],
            "local_rank": local_rank,
            "node_rank": node_rank,
            "hostname": platform.node(),
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device),
            "device_uuid": str(
                getattr(torch.cuda.get_device_properties(device), "uuid", "") or ""
            ),
            "override_names": sorted(
                key
                for key in os.environ
                if key.startswith(("FQ_STATEVECTOR_", "FQ_TRITON_"))
            ),
            "host_samples_seconds": host_samples,
            "device_samples_seconds": device_samples,
            "peak_memory_bytes": peak_memory,
            "logical_to_physical_qubits": last_result.logical_to_physical_qubits,
            "wire_layout": last_result.qubit_layout,
            "fusion_enabled": last_result.cross_shard_fusion_enabled,
            "pipeline_enabled": last_result.exchange_pipeline_enabled,
            "local_state_bytes": int(
                last_result.shard_state.amplitudes.numel()
                * last_result.shard_state.amplitudes.element_size()
            ),
            "communication_count": last_result.communication_count,
            "communication_bytes": last_result.communication_bytes,
            "intra_node_communication_bytes": last_result.intra_node_communication_bytes,
            "inter_node_communication_bytes": last_result.inter_node_communication_bytes,
            "executor_peak_scratch_bytes": last_result.peak_scratch_bytes,
            "exchange_workspace_reserved_bytes": (
                last_result.exchange_workspace_reserved_bytes
            ),
            "exchange_workspace_allocation_count": (
                last_result.exchange_workspace_allocation_count
            ),
            "exchange_workspace_reuse_count": (
                last_result.exchange_workspace_reuse_count
            ),
            "invariants": invariants,
        }
        if build is not None:
            rank_row["installed_wheel"] = build
        if args.n_wires <= 18:
            reference_kind = "dense_cpu_all_amplitudes"
            dense = build_workload(
                args.n_wires,
                args.depth,
                torch.device("cpu"),
                family=args.family,
                dtype=dtype,
                seed=args.seed,
            ).state()
            rank_row["reference_error"] = _dense_error(last_result, dense)
            del dense, last_result
        else:
            # Release the measured shard before the canonical comparison.
            del last_result
            reference_kind = "canonical_unfused_observables_and_projections"
            reference = execute_torch_distributed_statevector(
                circuit,
                device=device,
                dtype=dtype,
                persistent_qubit_layout=False,
                fuse_cross_shard_gates=False,
                pipeline_pair_exchange=False,
                **(
                    {"exchange_buffer_bytes": args.exchange_buffer_bytes}
                    if args.exchange_buffer_bytes is not None
                    else {}
                ),
            )
            rank_row["reference_error"] = _reference_error(
                invariants, _invariants(reference, device)
            )
            del reference
        if cache:
            rank_row["triton_cache"] = {
                "initial_cubins": len(before),
                "execution_added": sorted(p.name for p in measured - before),
                "validation_added": sorted(
                    p.name for p in _cache_files(cache) - measured
                ),
            }
        rows = _gather_rank_rows(rank_row, device)
        if rank != 0:
            return None
        hostnames = sorted({row["hostname"] for row in rows})
        node_count = len(hostnames)
        host = [
            max(row["host_samples_seconds"][index] for row in rows)
            for index in range(args.repetitions)
        ]
        device_times = [
            max(row["device_samples_seconds"][index] for row in rows)
            for index in range(args.repetitions)
        ]
        communication_bytes = max(row["communication_bytes"] for row in rows)
        state_bytes = sum(row["local_state_bytes"] for row in rows)
        communication_fraction = communication_bytes / max(
            1, communication_bytes + state_bytes
        )
        invariant_rows = [row["invariants"] for row in rows]
        norm_error = max(abs(row["norm"] - 1.0) for row in invariant_rows)
        rank_invariant_spread = max(
            abs(row["norm"] - invariant_rows[0]["norm"]) for row in invariant_rows
        )
        reference_error = max(row["reference_error"] for row in rows)
        payload = {
            "schema_version": SCHEMA,
            "benchmark": "statevector_strong_scaling",
            "launch_id": uuid.uuid4().hex,
            "artifact_class": "measured_development_run",
            "benchmark_evidence_class": "non_release_smoke",
            "claim_evidence_type": "accelerator_development_performance",
            "non_release_evidence": True,
            "scalability_claim_allowed": False,
            "release_gate_allowed": False,
            "scalability_blockers": [
                "hardware_certification_development_run_not_release_evidence"
            ],
            "backend": "nccl",
            "distribution_semantics": (
                "single_device_fast_path" if world_size == 1 else "sharded_across_ranks"
            ),
            "world_size": world_size,
            "local_world_size": local_world_size,
            "node_count": node_count,
            "rank_placement": [
                {
                    "rank": row["rank"],
                    "node_rank": row["node_rank"],
                    "local_rank": row["local_rank"],
                    "hostname": row["hostname"],
                    "device": row["device"],
                }
                for row in rows
            ],
            "workload": {
                "name": (
                    "issue044_fixed_statevector_forward_v1"
                    if args.family == "fixed"
                    else args.family
                ),
                "family": args.family,
                "seed": args.seed if args.family != "fixed" else None,
                "n_wires": args.n_wires,
                "depth": args.depth,
                "gate_count": len(circuit.to_ir().instructions),
                "dtype": args.dtype,
                "exchange_buffer_bytes": args.exchange_buffer_bytes,
            },
            "workload_sha256": workload_sha256,
            "execution": {
                "entrypoint": "runtime.run_native",
                "profile": args.profile,
                "transport_policy": args.transport,
                "transport_decision": transport,
                "group_setup_seconds": max(row["group_setup_seconds"] for row in rows),
                "net_peer_channels": os.getenv("NCCL_NCHANNELS_PER_NET_PEER"),
                "nccl_cumem_enable": os.getenv("NCCL_CUMEM_ENABLE"),
                "socket_settings": {
                    key: os.environ[key]
                    for key in ("NCCL_SOCKET_NTHREADS", "NCCL_NSOCKS_PERTHREAD")
                    if key in os.environ
                },
                "options": options,
                "warmup": args.warmup,
                "statevector_overrides": {
                    k: v
                    for k, v in os.environ.items()
                    if k.startswith("FQ_STATEVECTOR_")
                    and k
                    in (
                        "FQ_STATEVECTOR_JOINT_EXCHANGE",
                        "FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS",
                        "FQ_STATEVECTOR_AUTO_LAYOUT",
                        "FQ_STATEVECTOR_PERSISTENT_WIRE_LAYOUT",
                        "FQ_STATEVECTOR_CROSS_SHARD_CX_PACK",
                        "FQ_STATEVECTOR_SHARD_COST",
                    )
                },
            },
            "cold_host_seconds": max(row["cold_host_seconds"] for row in rows),
            "cold_device_seconds": max(row["cold_device_seconds"] for row in rows),
            "timing": _timing(host),
            "device_timing": _timing(device_times),
            "rank_timings": rows,
            "rank_peak_memory_bytes": [row["peak_memory_bytes"] for row in rows],
            "communication_fraction": communication_fraction,
            "communication_bytes_per_rank_max": communication_bytes,
            "communication_tiers": _communication_tiers(rows),
            "correctness": {
                "reference_kind": reference_kind,
                "reference_max_error": reference_error,
                "passed": all(math.isfinite(row["reference_error"]) for row in rows)
                and reference_error <= args.norm_tolerance
                and norm_error <= args.norm_tolerance
                and rank_invariant_spread <= args.norm_tolerance,
                "norm_absolute_error": norm_error,
                "rank_invariant_spread": rank_invariant_spread,
                "absolute_tolerance": args.norm_tolerance,
                "global_invariants": invariant_rows[0],
            },
            "hardware_inventory": {
                "cuda_device_names": [row["device_name"] for row in rows],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "nccl": torch.cuda.nccl.version(),
                "python": platform.python_version(),
            },
            "gpu_activity": "cuda_events_with_device_synchronization",
            "validation_blockers": [],
        }
        if build is not None:
            payload["installed_wheel"] = build
        payload["validation_blockers"] = list(validate_payload(payload))
        if args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        if payload["validation_blockers"]:
            raise SystemExit(2)
        return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--installed-wheel",
        type=Path,
        help="Verify this wheel against each isolated worker installation before timing",
    )
    parser.add_argument("--n-wires", type=int, default=24)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--family", choices=FAMILIES, default="fixed")
    parser.add_argument(
        "--seed", type=int, default=618, help="Circuit seed for non-fixed families"
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "standard", "socket-auto", "detect"),
        default="auto",
        help="Auto tunes eligible single-host or multi-rail A800 jobs or explicit NCCL_NET=Socket. Use detect to inspect the live NCCL group, socket-auto to confirm a known Socket deployment, or standard to preserve the existing environment.",
    )
    parser.add_argument("--profile", choices=tuple(PROFILES), default="default")
    parser.add_argument(
        "--dtype", choices=("complex64", "complex128"), default="complex64"
    )
    parser.add_argument("--exchange-buffer-bytes", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--norm-tolerance", type=float, default=3e-5)
    parser.add_argument("--json-output", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
