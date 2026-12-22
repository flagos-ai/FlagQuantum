"""Audit fixed MPS forward series and compute per-circuit scaling diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    LONG,
    NORM_TOL,
    STRESS,
    SUITE,
    Case,
    Gate,
    cycle_stop,
    gates_for,
    qualifies,
    requires_unit_fidelity,
)
from benchmarks.mps_sharded_forward import (
    HOST_PHASES,
    PRECISION_CASES,
    _check_shard_replays,
    boundary_waves,
    make_circuit,
    ownership_check,
    peer_totals,
    plan_sites,
    routed,
)
from flagquantum.simulation.mps.forward_plan import cap_may_bind

# Keep both low-parallelism controls alongside the deeper target circuit.
CASES = (SUITE[0], SUITE[-2], SUITE[-1])
_THRESHOLDS = {8: 0.70, 16: 0.60}
Row = dict[str, Any]


def _expected_sends(
    case: Case,
    gates: list[Gate],
    plan: tuple[tuple[int, ...], ...],
    center: int,
    *,
    structural_rank: bool = False,
    expanded_cx: bool = False,
    solve_last_on_right: bool = False,
    cycle_counts: list[int] | None = None,
) -> tuple[list[dict[str, list[int]]], int]:
    """Replay zero-cutoff shapes, independently of measured traffic counters."""
    owners = {q: r for r, sites in enumerate(plan) for q in sites}
    widths = [1] * (case.wires + 1)
    sends: list[dict[str, list[int]]] = [{} for _ in plan]

    # Fixed single-sample complex64 reports. Boundary gates send the
    # remote site to the solver, then return the updated tensor.
    def send(source: int, target: int, elements: int) -> int:
        if source == target:
            return 0
        counts = sends[source].setdefault(str(target), [0, 0])
        counts[0] += 1
        counts[1] += 8 * elements
        return 8 * elements

    boundary = 0
    # In the fixed QAOA input the first n rotations and n-1 ZZs precede
    # the inward SWAPs, central ZZ and reversed SWAPs.
    start = 2 * case.wires - 1
    stop = start + 2 * (case.wires - 2) + 1
    for index, (wires, _) in enumerate(gates):
        if len(wires) == 1:
            continue
        left, right = sorted(wires)
        if expanded_cx:
            widths[right] *= 2
            continue
        outer = 2 * widths[right + 1]
        peer, solver = owners[right], owners[left]
        side = outer
        if solve_last_on_right and right == plan[-1][0]:
            peer, solver = solver, peer
            side = 2 * widths[left]
        boundary += send(peer, solver, widths[right] * side)
        # Only opt in for proven adjacent native controls on balanced SVD.
        cap = min(case.cap, 2 * widths[right]) if structural_rank else case.cap
        if (
            cycle_counts is not None
            and start <= index < stop
            and min(widths[left], widths[right + 1]) > 2
        ):
            cycle_counts[solver] += 1
            cap = 4
        widths[right] = min(cap, 2 * widths[left], outer)
        boundary += send(solver, peer, widths[right] * side)
    # Each inward QR sends its reduced triangular transfer across the cut.
    for wire in range(center):
        kept = min(2 * widths[wire], widths[wire + 1])
        send(owners[wire], owners[wire + 1], kept * widths[wire + 1])
        widths[wire + 1] = kept
    for wire in range(case.wires - 1, center, -1):
        kept = min(widths[wire], 2 * widths[wire + 1])
        send(owners[wire], owners[wire - 1], kept * widths[wire])
        widths[wire] = kept
    return sends, boundary


def _check_cuquantum(
    row: Row, case: Case, version: str, *, double: bool = False
) -> None:
    report = row["cuquantum_mps"]
    if (
        not version
        or report.get("double", False) is not double
        or report.get("version") != version
        or report.get("passed") is not True
        or "error" in report
    ):
        raise ValueError("Missing or failed cuQuantum comparison")
    profile = row.get("cuq_cycle", False)
    if type(profile) is not bool or profile != ("cycle_stop" in report):
        raise ValueError("Mismatched cycle comparison profile")
    if profile:
        from benchmarks.mps_frozen_inputs import sharded_gates

        gates, metadata = sharded_gates(case)
        stop = cycle_stop(case, gates)
        gpu = report["reference_gpu"]
        if (
            row.get("cycle_rank") is not True
            or row.get("gate_sha256") != metadata["gate_sha256"]
            or row.get("input_archive_sha256", metadata["input_archive_sha256"])
            != metadata["input_archive_sha256"]
            or "balanced_reference_fidelity" not in row
            or type(report["cycle_stop"]) is not type(stop)
            or report["cycle_stop"] != stop
            or ("fixed_gesvd" in report) != (stop is not None)
            or not gpu["device_model"]
            or gpu["device_model"] == "cpu"
            or gpu["torch_version"] != row["torch_version"]
            or not all(
                isinstance(gpu[k], str) and re.fullmatch("[0-9a-f]{64}", gpu[k])
                for k in ("host_token", "device_token")
            )
        ):
            raise ValueError("Invalid rank-bounded cuQuantum evidence")
        if stop is not None:
            fixed = report["fixed_gesvd"]
            if (
                set(fixed) != {"norm2", "strict", "reference", "balanced"}
                or not all(
                    type(x) in (int, float) and math.isfinite(x) for x in fixed.values()
                )
                or fixed["norm2"] <= 0
                or not all(
                    0 <= fixed[k] <= 1 + FIDELITY_TOL
                    for k in ("strict", "reference", "balanced")
                )
            ):
                raise ValueError("Invalid fixed GESVD control")
    elif "fixed_gesvd" in report or "reference_gpu" in report:
        raise ValueError("Unexpected rank-bounded cuQuantum evidence")
    metrics = report["metrics"]
    if (
        set(metrics) != {"gesvd", "sharded"}
        or metrics["sharded"]["norm2"] != row["norm2"]
        or metrics["sharded"]["reference"] != row["fidelity_vs_untruncated"]
        or metrics["gesvd"]["strict"] != 1
        or any(
            not (0 < m["norm2"] < math.inf and 0 <= m["reference"] <= 1 + FIDELITY_TOL)
            for m in metrics.values()
        )
        or not qualifies(metrics, "sharded", case)
    ):
        raise ValueError("Invalid cuQuantum comparison")


def _check_svd_counts(ranks: list[Row], enabled: bool, pairs: int) -> None:
    total = 0
    for rank in ranks:
        counts = rank.get("fused_svd_checks")
        if (
            not isinstance(counts, dict)
            or set(counts) != {"spectra", "wide_spectra"}
            or any(type(v) is not int for v in counts.values())
            or not 0 <= counts["wide_spectra"] <= counts["spectra"]
        ):
            raise ValueError("Invalid fused SVD counts")
        total += counts["spectra"]
    if total > (pairs if enabled else 0):
        raise ValueError("Unexplained fused SVD checks")


def _check_host_phases(phases: Any, times: list[float]) -> None:
    if not isinstance(phases, list) or len(phases) != len(times):
        raise ValueError("Missing per-rank MPS timing phases")
    for sample, total in zip(phases, times, strict=True):
        if (
            not isinstance(sample, dict)
            or set(sample) != set(HOST_PHASES)
            or any(
                type(v) not in (float, int) or not math.isfinite(v) or v < 0
                for v in sample.values()
            )
            or not math.isclose(
                math.fsum(sample.values()), total, rel_tol=1e-10, abs_tol=1e-8
            )
        ):
            raise ValueError("MPS timing phases do not match the rank sample")


def _rank_checks(row: Row, cpu: bool, *, parity_only: bool = False) -> None:
    ranks = row["rank_ownership"]
    hosts: dict[int, str] = {}
    devices: set[str] = set()
    samples = row["samples_ms"]
    if row["benchmark_evidence_class"] != ("local" if cpu else "accelerator_semantics"):
        raise ValueError("Unexpected evidence class")
    measured = any("host_phases_ms" in rank for rank in ranks)
    for r in ranks:
        host = r.get("host_token")
        gpu = r.get("device_token")
        if (
            not host
            or hosts.setdefault(r["node_rank"], host) != host
            or r["device_model"] != row["device_model"]
            or r["torch_version"] != row["torch_version"]
        ):
            raise ValueError("Inconsistent machine or software identity")
        if cpu:
            if (
                gpu is not None
                or row["device_model"] != "cpu"
                or (row["node_count"] != 1 and not parity_only)
            ):
                raise ValueError("Invalid Gloo device or multi-host timing claim")
        else:
            if not gpu or gpu in devices or row["device_model"] == "cpu":
                raise ValueError("Missing or repeated device identity")
            devices.add(gpu)
        times = r.get("samples_ms", [])
        if len(times) != len(samples) or any(
            not math.isfinite(t) or t <= 0 for t in times
        ):
            raise ValueError("Invalid rank samples")
        if measured:
            _check_host_phases(r.get("host_phases_ms"), times)
    if len(set(hosts.values())) != row["node_count"]:
        raise ValueError("Node count does not match distinct hosts")
    if [max(r["samples_ms"][i] for r in ranks) for i in range(len(samples))] != samples:
        raise ValueError(
            "Reported times must equal the slowest rank for each iteration"
        )


def _check_lookahead(
    row: Row,
    gates: list[Gate],
    plan: tuple[tuple[int, ...], ...],
    *,
    expanded: bool,
    solve_right: bool,
) -> None:
    """Rebuild readiness from each wire's previous use in the routed IR."""
    enabled = row.get("wire_lookahead", False)
    if type(enabled) is not bool or (
        enabled
        and (
            not row["planned_exchange"]
            or not row["overlap_boundary_work"]
            or row.get("shard_buckets")
            or row.get("refine_projection")
        )
    ):
        raise ValueError("Invalid wire lookahead mode")
    expected: list[list[int]] = [[] for _ in plan]
    if enabled and not expanded and len(plan) > 1:
        owners = {q: r for r, sites in enumerate(plan) for q in sites}
        sequence = boundary_waves(gates, plan) if row["boundary_waves"] else gates
        previous: dict[int, int] = {}
        local = []
        boundaries = []
        for index, (wires, _) in enumerate(sequence):
            ranks = {owners[q] for q in wires}
            last = max(previous.get(q, -1) for q in wires)
            local.append(
                (next(iter(ranks)) if len(ranks) == 1 else None, last, len(wires))
            )
            previous.update(dict.fromkeys(wires, index))
            if len(ranks) > 1:
                peer = (
                    min(ranks)
                    if solve_right and max(wires) == plan[-1][0]
                    else max(ranks)
                )
                boundaries.append((index, peer))
        for index, peer in boundaries:
            if expected[peer] and expected[peer][-1] > index:
                continue
            ready = [
                (-arity, pos)
                for pos, (owner, last, arity) in enumerate(
                    local[index + 1 : index + 33], index + 1
                )
                if owner == peer and last < index
            ]
            if ready:
                expected[peer].append(min(ready)[1])
    for rank, indices in zip(row["rank_ownership"], expected, strict=True):
        actual = rank.get("lookahead_indices", None if enabled else [])
        if actual != indices or any(type(i) is not int for i in actual):
            raise ValueError("Invalid wire lookahead indices")
        if enabled:
            seconds = rank["p2p"].get("overlap_work_seconds")
            if (
                type(seconds) not in (int, float)
                or not 0 <= seconds < math.inf
                or bool(seconds) != bool(indices)
            ):
                raise ValueError("Invalid wire lookahead timing")


def _check_exchange(
    ranks: list[Row],
    planned: bool,
    *,
    stream_ordered: bool = False,
    defer_sends: bool = False,
    direct_p2p: bool = False,
) -> None:
    """Count send and receive operations, including dynamic descriptors."""
    incoming = [0] * len(ranks)
    for rank in ranks:
        for peer, (count, _) in rank["sends_by_peer"].items():
            incoming[int(peer)] += count
    for rank, received in zip(ranks, incoming, strict=True):
        stats = rank["p2p"]
        sent = stats["logical_tensor_count"]
        if any(
            stats.get(key, 0) != 0
            for key in (
                "local_exchange_count",
                "local_exchange_bytes",
                "local_overlap_count",
                "remote_overlap_count",
                "remote_exchange_count",
                "remote_exchange_bytes",
            )
        ):
            raise ValueError("Diagnostic local exchange cannot certify NCCL scaling")
        ordered_count = stats.get("stream_ordered_count", 0)
        if type(ordered_count) is not int or ordered_count != (
            sent + received if stream_ordered else 0
        ):
            raise ValueError("Unexpected stream-ordered exchange message counts")
        deferred = stats.get("deferred_send_count", 0)
        if type(deferred) is not int or deferred != (
            rank["boundary_messages"] // 2 if defer_sends else 0
        ):
            raise ValueError("Unexpected deferred gate send count")
        direct_count = stats.get("direct_message_count", 0)
        if type(direct_count) is not int or direct_count != (
            sent + received if direct_p2p else 0
        ):
            raise ValueError("Unexpected direct P2P message counts")
        expected = dict(
            physical_message_count=(sent + received) * (1 if planned else 2),
            descriptor_message_count=0 if planned else sent,
            static_payload_message_count=sent if planned else 0,
        )
        if any(
            type(stats.get(k)) is not int or stats[k] != v for k, v in expected.items()
        ):
            raise ValueError("Unexpected MPS exchange message counts")


def _check_chain_graphs(row: Row, baseline: Row, cpu: bool) -> None:
    enabled = row.get("chain_graphs", False)
    if (
        type(enabled) is not bool
        or enabled is not baseline.get("chain_graphs", False)
        or (
            enabled
            and (
                cpu
                or not all(
                    row.get(k)
                    for k in (
                        "shard_streams",
                        "inward_canonicalization",
                        "planned_exchange",
                    )
                )
            )
        )
    ):
        raise ValueError("Mismatched or unsupported chain_graphs")
    for owner in row["rank_ownership"]:
        count = owner.get("chain_replays", None if enabled else 0)
        # Each replay consumes at least two distinct sites in the last sweep.
        if (
            type(count) is not int
            or count < 0
            or (count and (not enabled or 2 * count > len(owner["sites"])))
        ):
            raise ValueError("Invalid canonical chain replay count")


def _check_balanced_reference(row: Row, case: Case) -> None:
    """Check both normalized state overlap and scale for capped diagnostics."""
    other = (row.get("cuquantum_mps") or {}).get("metrics", {}).get("gesvd", {})
    if "balanced" in other and "balanced_reference_fidelity" not in row:
        raise ValueError("Missing capped state fidelity")
    if "balanced_reference_fidelity" in row:
        norm = row.get("balanced_reference_norm2")
        pairs = [(row.get("norm2"), row["balanced_reference_fidelity"])]
        if row.get("cuquantum_mps") is not None:
            pairs.append((other.get("norm2"), other.get("balanced")))
        if type(norm) not in (float, int) or any(
            type(actual) not in (float, int)
            or type(score) not in (float, int)
            or not abs(actual - norm) <= NORM_TOL
            or not abs(score - 1) <= FIDELITY_TOL
            for actual, score in pairs
        ):
            raise ValueError("Invalid capped state fidelity or norm")
    if "balanced_reference_norm2" in row:
        norm = row["balanced_reference_norm2"]
        if (
            (case.family != "brickwork" and "balanced_reference_fidelity" not in row)
            or type(norm) not in (float, int)
            or not 0 < norm < math.inf
        ):
            raise ValueError("Invalid balanced reference")


def _check_projection_policy(row: Row, case: Case) -> None:
    """Older reports predate the long-chain policy. Validate new evidence."""
    _check_balanced_reference(row, case)
    half = row.get("half_projection", False)
    active = row.get("half_projection_active", False)
    if (
        type(half) is not bool
        or (
            half
            and not (
                row.get("sharded_triton") is True
                and row.get("shard_buckets") is True
                and row.get("shard_streams") is True
                and row.get("device") in ("cuda", "cuda:0")
            )
        )
        or active is not (half and case.cap == 64 and 256 < case.wires <= 512)
        or (
            half
            and case.cap == 64
            and 256 < case.wires <= 1024
            and row.get("partial_projection") is not True
        )
    ):
        raise ValueError("Inconsistent half_projection policy")
    if "partial_projection" not in row:
        return
    partial = row["partial_projection"]
    restricted = case.cap == 64 and case.wires > 256
    if (
        type(partial) is not bool
        or row.get("wide_projection_allowed") is not (partial or not restricted)
        or (
            partial
            and (
                not restricted
                or case.wires > 1024
                or not row.get("shard_streams")
                or row.get("device") not in ("cuda", "cuda:0")
            )
        )
    ):
        raise ValueError("Inconsistent partial_projection policy")


def _check_schedule(row: Row, enabled: bool) -> None:
    graph = row.get("expansion_graph", False)
    if type(graph) is not bool or (
        graph and not (enabled and row.get("expansion_buckets"))
    ):
        raise ValueError("Unsupported expansion graph policy")
    pairs = []
    for rank in row["rank_ownership"]:
        builds = rank.get("schedule_builds", 0)
        hits = rank.get("schedule_hits", 0)
        if type(builds) is not int or type(hits) is not int:
            raise ValueError("Invalid schedule counts")
        replays = rank.get("expansion_replays", 0)
        if type(replays) is not int or (
            replays != 0
            and not (
                graph
                and row.get("controlled_expansions")
                and builds == 1
                and replays == hits + 1
            )
        ):
            raise ValueError("Invalid expansion graph replay count")
        pairs.append((builds, hits))
    # A fixed unsupported circuit falls back on every rank.
    if len(set(pairs)) > 1 or any(
        pair != (0, 0) and (not enabled or pair != (1, len(row["samples_ms"])))
        for pair in pairs
    ):
        raise ValueError("Inconsistent schedule counts")


def _check_packed_reports(row: Row, world: int, packed: bool) -> None:
    expected = len(row["samples_ms"]) + 1 if packed and world > 1 else 0
    ranks = row["rank_ownership"]
    for rank in ranks:
        counts = [
            rank.get(key, 0)
            for key in (
                "packed_rows",
                "json_fallback_rows",
                "packed_decodes",
                "report_payload_bytes",
                "report_collective_input_bytes",
            )
        ]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("Invalid packed report counts")
        encoded, fallback, _, payload, total = counts
        if encoded + fallback != expected or not (
            0 < payload < total if expected else payload == total == 0
        ):
            raise ValueError("Inconsistent packed report traffic")
    sources = sum(rank.get("packed_rows", 0) for rank in ranks)
    if any(rank.get("packed_decodes", 0) != sources for rank in ranks):
        raise ValueError("Inconsistent packed report decodes")


def _check_report_decoder(row: Row, world: int, reuse: bool) -> None:
    """Require a cold scope and account for each source on every forward."""
    expected = world * (len(row["samples_ms"]) + 1) if reuse and world > 1 else 0
    for rank in row["rank_ownership"]:
        calls = rank.get("report_decoder_calls", 0)
        hits = rank.get("report_decoder_hits", 0)
        if (
            type(calls) is not int
            or calls != expected
            or type(hits) is not int
            or not 0 <= hits <= max(0, expected - world)
        ):
            raise ValueError("Inconsistent MPS report decoder counts")


def _check(
    row: Row,
    case: Case,
    world: int,
    baseline: Row,
    *,
    parity_only: bool = False,
    cpu_diagnostic: bool = False,
) -> None:
    if row["case"] != asdict(case) or row["world_size"] != world:
        raise ValueError("Mismatched workload or world size")
    auto = "overlap_selection" in row
    profile = "overlap_plan_sha256" in row
    if (
        profile != ("overlap_plan_sha256" in baseline)
        or profile != ("overlap_plan_repeats" in row)
        or (
            profile
            and (
                not auto
                or row["overlap_plan_sha256"] != baseline["overlap_plan_sha256"]
                or type(row["overlap_plan_repeats"]) is not int
                or len(row["samples_ms"]) < 5
                or not isinstance(row["overlap_plan_sha256"], str)
                or len(row["overlap_plan_sha256"]) != 64
                or any(
                    ch not in "0123456789abcdef" for ch in row["overlap_plan_sha256"]
                )
            )
        )
    ):
        raise ValueError("Invalid overlap plan metadata")
    if auto != ("overlap_selection" in baseline) or (
        auto
        and (
            not parity_only
            or not row.get("planned_exchange")
            or not row.get("gate_sha256")
            or "balanced_reference_fidelity" not in row
            or any(
                row.get(key)
                for key in ("shard_buckets", "refine_projection", "fused_report")
            )
            or (not cpu_diagnostic and not row.get("cuquantum_mps"))
        )
    ):
        raise ValueError("Invalid automatic overlap experiment")
    for key in (
        "device_model",
        "torch_version",
        "placement",
        "cost_floor",
        "boundary_waves",
        "overlap_boundary_work",
        "inward_canonicalization",
    ):
        if auto and key == "overlap_boundary_work":
            continue
        if row[key] != baseline[key]:
            raise ValueError(f"Mismatched {key}")
    double_svd = row.get("cpu_double_svd", False)
    if (
        type(double_svd) is not bool
        or double_svd is not baseline.get("cpu_double_svd", False)
        or (double_svd and not cpu_diagnostic)
    ):
        raise ValueError("Invalid CPU SVD precision")
    enabled = True
    for key in ("sharded_triton", "shard_buckets", "shard_streams"):
        mode = row.get(key, False)
        if (
            type(mode) is not bool
            or mode is not baseline.get(key, False)
            or (mode and not enabled)
        ):
            raise ValueError(f"Mismatched {key}")
        enabled = mode
    _check_projection_policy(row, case)
    if row.get("half_projection", False) is not baseline.get("half_projection", False):
        raise ValueError("Mismatched half_projection")
    _check_chain_graphs(row, baseline, cpu_diagnostic)
    planned = row.get("planned_exchange", False)
    if type(planned) is not bool or planned is not baseline.get(
        "planned_exchange", False
    ):
        raise ValueError("Mismatched planned_exchange")
    ordered = row.get("stream_ordered", False)
    if (
        type(ordered) is not bool
        or ordered is not baseline.get("stream_ordered", False)
        or (ordered and (not planned or cpu_diagnostic))
    ):
        raise ValueError("Mismatched stream_ordered mode or unsupported transport")
    defer = row.get("defer_sends", False)
    if (
        type(defer) is not bool
        or defer is not baseline.get("defer_sends", False)
        or (defer and not ordered)
    ):
        raise ValueError("Mismatched or unsupported defer_sends")
    direct = row.get("direct_p2p", False)
    if (
        type(direct) is not bool
        or direct is not baseline.get("direct_p2p", False)
        or (direct and not ordered)
    ):
        raise ValueError("Mismatched or unsupported direct_p2p")
    stats = row.get("shard_svd_stats", False)
    if (
        type(stats) is not bool
        or stats is not baseline.get("shard_svd_stats", False)
        or (stats and (cpu_diagnostic or not row.get("sharded_triton")))
    ):
        raise ValueError("Mismatched or unsupported shard_svd_stats")
    graphs = row.get("projection_graphs", False)
    if (
        type(graphs) is not bool
        or graphs is not baseline.get("projection_graphs", False)
        or (graphs and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported projection_graphs")
    batch_single = row.get("batch_single_eigh", False)
    if (
        type(batch_single) is not bool
        or batch_single is not baseline.get("batch_single_eigh", False)
        or (batch_single and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported batch_single_eigh")
    refine = row.get("refine_projection", False)
    if (
        type(refine) is not bool
        or refine is not baseline.get("refine_projection", False)
        or (
            refine
            and (
                cpu_diagnostic
                or not row.get("projection_graphs")
                or not row.get("planned_exchange")
                or not row.get("structural_rank")
            )
        )
    ):
        raise ValueError("Mismatched or unsupported refine_projection")
    linked = row.get("linked_projection", False)
    if (
        type(linked) is not bool
        or linked is not baseline.get("linked_projection", False)
        or (linked and (not refine or not row.get("gram_graphs")))
    ):
        raise ValueError("Mismatched or unsupported linked_projection")
    narrow_jacobi = row.get("narrow_jacobi", False)
    if (
        type(narrow_jacobi) is not bool
        or narrow_jacobi is not baseline.get("narrow_jacobi", False)
        or (narrow_jacobi and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported narrow_jacobi")
    controlled_projection = row.get("controlled_projection", False)
    if (
        type(controlled_projection) is not bool
        or controlled_projection is not baseline.get("controlled_projection", False)
        or (controlled_projection and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported controlled_projection")
    fast_sweep = row.get("fast_sweep", False)
    if (
        type(fast_sweep) is not bool
        or fast_sweep is not baseline.get("fast_sweep", False)
        or (fast_sweep and (cpu_diagnostic or not row.get("chain_graphs")))
    ):
        raise ValueError("Mismatched or unsupported fast_sweep")
    deferred_sweep = row.get("deferred_sweep", False)
    if (
        type(deferred_sweep) is not bool
        or deferred_sweep is not baseline.get("deferred_sweep", False)
        or (deferred_sweep and (cpu_diagnostic or not row.get("fast_sweep")))
    ):
        raise ValueError("Mismatched or unsupported deferred_sweep")
    long_sweep = row.get("long_sweep", False)
    if (
        type(long_sweep) is not bool
        or long_sweep is not baseline.get("long_sweep", False)
        or (long_sweep and (cpu_diagnostic or not row.get("fast_sweep")))
    ):
        raise ValueError("Mismatched or unsupported long_sweep")
    extended = row.get("extended_prefix", False)
    if (
        type(extended) is not bool
        or extended is not baseline.get("extended_prefix", False)
        or (extended and not (long_sweep and row.get("narrow_sweep")))
    ):
        raise ValueError("Mismatched or unsupported extended_prefix")
    expansion = row.get("expansion_buckets", False)
    if (
        type(expansion) is not bool
        or expansion is not baseline.get("expansion_buckets", False)
        or (
            expansion
            and (
                cpu_diagnostic
                or not (
                    row.get("exact_controls")
                    and row.get("shard_buckets")
                    and row.get("planned_exchange")
                )
            )
        )
    ):
        raise ValueError("Mismatched or unsupported expansion_buckets")
    polar = row.get("polar_sweep", False)
    if (
        type(polar) is not bool
        or polar is not baseline.get("polar_sweep", False)
        or (
            polar
            and (
                cpu_diagnostic
                or not (
                    row.get("exact_controls")
                    and row.get("fast_sweep")
                    and row.get("planned_exchange")
                )
            )
        )
    ):
        raise ValueError("Mismatched or unsupported polar_sweep")
    long_polar = row.get("long_polar", False)
    if (
        type(long_polar) is not bool
        or long_polar is not baseline.get("long_polar", False)
        or (
            long_polar
            and not (polar and row.get("long_sweep") and row.get("narrow_sweep"))
        )
    ):
        raise ValueError("Mismatched or unsupported long_polar")
    if any(r.get("boundary_trial", False) is not False for r in (row, baseline)):
        raise ValueError("Diagnostic boundary_trial cannot certify strong scaling")
    pipeline = row.get("polar_pipeline", False)
    if (
        type(pipeline) is not bool
        or pipeline is not baseline.get("polar_pipeline", False)
        or (pipeline and not (long_polar and deferred_sweep))
    ):
        raise ValueError("Mismatched or unsupported polar_pipeline")
    wide = row.get("wide_prefix", False)
    if (
        type(wide) is not bool
        or wide is not baseline.get("wide_prefix", False)
        or (wide and not extended)
    ):
        raise ValueError("Mismatched or unsupported wide_prefix")
    narrow_sweep = row.get("narrow_sweep", False)
    if (
        type(narrow_sweep) is not bool
        or narrow_sweep is not baseline.get("narrow_sweep", False)
        or (narrow_sweep and (cpu_diagnostic or not row.get("fast_sweep")))
    ):
        raise ValueError("Mismatched or unsupported narrow_sweep")
    compact_gates = row.get("compact_gates", False)
    if (
        type(compact_gates) is not bool
        or compact_gates is not baseline.get("compact_gates", False)
        or (compact_gates and (cpu_diagnostic or not row.get("controlled_projection")))
    ):
        raise ValueError("Mismatched or unsupported compact_gates")
    packed_sites = row.get("packed_sites", False)
    if (
        type(packed_sites) is not bool
        or packed_sites is not baseline.get("packed_sites", False)
        or (packed_sites and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported packed_sites")
    bucket_graphs = row.get("bucket_graphs", False)
    if (
        type(bucket_graphs) is not bool
        or bucket_graphs is not baseline.get("bucket_graphs", False)
        or (bucket_graphs and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported bucket_graphs")
    edge_graphs = row.get("edge_graphs", False)
    if (
        type(edge_graphs) is not bool
        or edge_graphs is not baseline.get("edge_graphs", False)
        or (edge_graphs and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported edge_graphs")
    edge_layers = row.get("edge_layers", False)
    if (
        type(edge_layers) is not bool
        or edge_layers is not baseline.get("edge_layers", False)
        or (edge_layers and not edge_graphs)
    ):
        raise ValueError("Mismatched or unsupported edge_layers")
    gram_graphs = row.get("gram_graphs", False)
    if (
        type(gram_graphs) is not bool
        or gram_graphs is not baseline.get("gram_graphs", False)
        or (gram_graphs and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported gram_graphs")
    full_balance = row.get("full_balance", False)
    if (
        type(full_balance) is not bool
        or full_balance is not baseline.get("full_balance", False)
        or (full_balance and (cpu_diagnostic or not row.get("shard_streams")))
    ):
        raise ValueError("Mismatched or unsupported full_balance")
    grouped = row.get("grouped_residual", False)
    if (
        type(grouped) is not bool
        or grouped is not baseline.get("grouped_residual", False)
        or (grouped and cpu_diagnostic)
    ):
        raise ValueError("Mismatched or unsupported grouped_residual")
    fused = row.get("fused_report", False)
    if (
        type(fused) is not bool
        or fused is not baseline.get("fused_report", False)
        or (fused and not planned)
    ):
        raise ValueError("Mismatched or unsupported fused_report")
    reuse = row.get("reuse_forward_reports", False)
    if (
        type(reuse) is not bool
        or reuse is not baseline.get("reuse_forward_reports", False)
        or (reuse and not fused)
    ):
        raise ValueError("Mismatched or unsupported reuse_forward_reports")
    packed = row.get("packed_forward_reports", False)
    if (
        type(packed) is not bool
        or packed is not baseline.get("packed_forward_reports", False)
        or (packed and not fused)
    ):
        raise ValueError("Mismatched or unsupported packed_forward_reports")
    schedule = row.get("reuse_forward_schedule", False)
    if (
        type(schedule) is not bool
        or schedule is not baseline.get("reuse_forward_schedule", False)
        or (schedule and not planned)
    ):
        raise ValueError("Mismatched or unsupported reuse_forward_schedule")
    if row.get("expansion_graph", False) is not baseline.get("expansion_graph", False):
        raise ValueError("Mismatched expansion_graph")
    _check_schedule(row, schedule)
    _check_packed_reports(row, world, packed)
    _check_report_decoder(row, world, reuse)
    stagger = row.get("stagger_cuts", False)
    if type(stagger) is not bool or stagger is not baseline.get("stagger_cuts", False):
        raise ValueError("Mismatched stagger_cuts")
    saturated = row.get("saturated_cuts", False)
    if (
        type(saturated) is not bool
        or saturated is not baseline.get("saturated_cuts", False)
        or (saturated and not stagger)
    ):
        raise ValueError("Mismatched saturated_cuts")
    edge = row.get("edge_sites", 0)
    if type(edge) is not int or edge < 0 or edge != baseline.get("edge_sites", 0):
        raise ValueError("Mismatched end shard width")
    outward = row.get("outward_splits", False)
    if (
        type(outward) is not bool
        or outward is not baseline.get("outward_splits", False)
        or (outward and not (planned and (saturated or edge)))
    ):
        raise ValueError("Mismatched outward_splits")
    structural = row.get("structural_rank", False)
    if type(structural) is not bool or structural is not baseline.get(
        "structural_rank", False
    ):
        raise ValueError("Mismatched structural_rank")
    combined = row.get("boundary_buckets", False)
    if (
        type(combined) is not bool
        or combined is not baseline.get("boundary_buckets", False)
        or (combined and not row.get("shard_buckets"))
    ):
        raise ValueError("Mismatched boundary_buckets")
    if row.get("cuq_cycle", False) is not baseline.get("cuq_cycle", False) or (
        row.get("cuq_cycle") and (not parity_only or row.get("cuquantum_mps") is None)
    ):
        raise ValueError("Cycle comparisons are only supported for parity")
    if (row.get("cuquantum_mps") is None) != (baseline.get("cuquantum_mps") is None):
        raise ValueError("Mismatched comparison")
    if row.get("cuquantum_mps") is not None:
        _check_cuquantum(row, case, baseline["cuquantum_mps"]["version"])
    local = row["local_world_size"]
    if (
        row["backend"] != ("gloo" if cpu_diagnostic else "nccl")
        or local < 1
        or local * row["node_count"] != world
        or row["distribution_semantics"]
        != ("single_device_fast_path" if world == 1 else "sharded_across_ranks")
        or row["placement"] != "factorization"
        or row["validation_full_gathers"] != 1
        or row["scalability_claim_allowed"]
        or row["release_gate_allowed"]
    ):
        raise ValueError("Invalid topology or evidence class")
    samples = row["samples_ms"]
    if (
        len(samples) < (1 if parity_only else 5)
        or len(samples) != len(baseline["samples_ms"])
        or any(not math.isfinite(v) or v <= 0 for v in samples)
        or statistics.median(samples) != row["median_ms"]
    ):
        raise ValueError("Invalid timing samples")
    from benchmarks.mps_frozen_inputs import audit_sharded_inputs

    original = audit_sharded_inputs(
        case,
        row,
        baseline,
        same_case=not parity_only or row["case"] == baseline["case"],
    )
    if original is None:
        original = gates_for(case)
    gates = original
    if any(len(w) == 2 and abs(w[0] - w[1]) != 1 for w, _ in original):
        source = make_circuit(case, original, torch.device("cpu"))
        centered = cap_may_bind(source.to_ir(), (1,) * (case.wires - 1), case.cap)
        gates = routed(original, centered=centered)
    exact = row.get("exact_controls", False)
    if type(exact) is not bool or exact is not baseline.get("exact_controls", False):
        raise ValueError("Mismatched exact_controls")
    # Reconstruct eligibility from the original operator list, independently
    # of the timed executor, mode decision and recorded message counts.
    pairs = [(w, m) for w, m in gates if len(w) == 2]
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    cuts = Counter(min(w) for w, _ in pairs)
    expand = (
        exact
        and bool(pairs)
        and all(abs(w[0] - w[1]) == 1 and torch.equal(m, cx) for w, m in pairs)
        and (1 << max(cuts.values())) <= min(64, case.cap)
    )
    count = row.get("controlled_expansions", None if exact else 0)
    if type(count) is not int or count != (len(pairs) if expand else 0):
        raise ValueError("Invalid controlled expansion count")
    ranks = row["rank_ownership"]
    if stats or any("fused_svd_checks" in r for r in ranks):
        _check_svd_counts(ranks, stats, len(pairs) - count)
    plan = plan_sites(
        case,
        gates,
        world,
        cost_floor=row["cost_floor"],
        stagger_cuts=stagger,
        saturated_cuts=saturated,
        outward_splits=outward,
        edge_sites=edge,
    )
    solve_right = (
        outward
        and not expand
        and (
            bool(edge)
            or plan
            != plan_sites(
                case,
                gates,
                world,
                cost_floor=row["cost_floor"],
                stagger_cuts=stagger,
                saturated_cuts=saturated,
            )
        )
    )
    if row.get("solve_last_on_right", None if outward else False) is not solve_right:
        raise ValueError("Invalid final boundary solver")
    if (
        len(ranks) != world
        or tuple(tuple(r["sites"]) for r in ranks) != plan
        or row["original_gate_count"] != len(original)
        or row["routed_gate_count"] != len(gates)
        or not ownership_check(ranks, case.wires, gates, expanded_cx=expand)
    ):
        raise ValueError("Invalid site ownership or gate counts")
    if world >= 16 and row["node_count"] < 2:
        raise ValueError("Multi-node measurement required from 16 ranks")
    if (
        world >= 16
        or cpu_diagnostic
        or any("host_token" in rank or "samples_ms" in rank for rank in ranks)
    ):
        _rank_checks(row, cpu_diagnostic, parity_only=parity_only)
    sizes = row["memory"]["tensor_bytes_by_rank"]
    peaks = row["memory"]["torch_peak_allocated_bytes_by_rank"]
    if (
        sizes != [r["bytes"] for r in ranks]
        or peaks != [r["peak_allocated_bytes"] for r in ranks]
        or any(
            (peak is not None if cpu_diagnostic else peak is None or peak < size)
            for peak, size in zip(peaks, sizes, strict=True)
        )
    ):
        raise ValueError("Invalid allocation counters")
    if any(
        (r["node_rank"], r["local_rank"]) != divmod(i, local)
        for i, r in enumerate(ranks)
    ):
        raise ValueError("Rank placement does not match launcher topology")
    center = case.wires // 2 if row["inward_canonicalization"] else case.wires - 1
    active = (
        not expand
        and structural
        and case.family == "brickwork"
        and cap_may_bind(
            make_circuit(case, original, torch.device("cpu"), native_cx=True).to_ir(),
            (1,) * (case.wires - 1),
            case.cap,
        )
    )
    if row.get("structural_rank_active", False) is not active:
        raise ValueError("Invalid structural rank selection")
    cycle = row.get("cycle_rank", False)
    if (
        type(cycle) is not bool
        or cycle is not baseline.get("cycle_rank", False)
        or (
            cycle
            and (
                row["boundary_waves"]
                or row.get("shard_buckets")
                or "balanced_reference_fidelity" not in row
            )
        )
    ):
        raise ValueError("Invalid cycle rank execution mode")
    if auto:
        from benchmarks.mps_overlap_routing import deployment_mode, verify_overlap

        repeats = row.get("overlap_plan_repeats", len(row["samples_ms"]))
        selected = verify_overlap(
            row["overlap_selection"],
            world,
            repeats,
            skip=expand or world == 1,
        )
        if profile:
            selected = deployment_mode(row["overlap_selection"], world, repeats)
        if row["overlap_boundary_work"] is not (selected != "off") or row.get(
            "wire_lookahead"
        ) is not (selected == "wire"):
            raise ValueError("Reported overlap mode differs from calibration")
    elif row.get("wire_lookahead", False) is not baseline.get("wire_lookahead", False):
        raise ValueError("Mismatched wire lookahead")
    _check_lookahead(row, gates, plan, expanded=expand, solve_right=solve_right)
    counts = [0] * world
    tight = cycle and case.family == "qaoa" and 4 < case.cap < 2 ** (case.wires // 2)
    expected, boundary_bytes = _expected_sends(
        case,
        gates,
        plan,
        center,
        structural_rank=active,
        expanded_cx=expand,
        solve_last_on_right=solve_right,
        cycle_counts=counts if tight else None,
    )
    splits = [r.get("cycle_splits", None if cycle else 0) for r in ranks]
    local_count = row.get("local_cycle_splits", None if cycle else 0)
    if (
        any(type(v) is not int for v in (*splits, local_count))
        or splits != counts
        or local_count != sum(counts)
    ):
        raise ValueError("Invalid cycle rank split counts")
    comm = row["communication"]
    if (
        expected != [r["sends_by_peer"] for r in ranks]
        or boundary_bytes != comm["boundary_payload_bytes"]
    ):
        raise ValueError("Unexpected peer destinations or tensor sizes")
    scopes = peer_totals(ranks)
    if "planned_exchange" in row or "planned_exchange" in baseline:
        _check_exchange(
            ranks, planned, stream_ordered=ordered, direct_p2p=direct, defer_sends=defer
        )
    transfers = sum(r["boundary_messages"] for r in ranks) // 2
    sizes = row.get("boundary_bucket_sizes", [] if not combined else None)
    if (
        not isinstance(sizes, list)
        or (sizes and not combined)
        or any(type(size) is not int or not 2 <= size <= 32 for size in sizes)
        or len(sizes) > transfers // 2
        or sum(size - 1 for size in sizes) + transfers // 2
        > sum(len(w) == 2 for w, _ in gates)
    ):
        raise ValueError("Invalid boundary bucket counts")
    if (
        scopes != comm["p2p_by_scope"]
        or transfers != comm["boundary_tensor_transfers"]
        or sum(r["boundary_bytes"] for r in ranks) != 2 * comm["boundary_payload_bytes"]
        or sum(s["sends"] for s in scopes.values()) != transfers + world - 1
        or comm["p2p_sends_including_canonicalization"] != transfers + world - 1
        or sum(s["payload_bytes"] for s in scopes.values())
        != comm["p2p_payload_bytes_including_canonicalization"]
        or (row["node_count"] > 1 and scopes["inter_node"]["sends"] == 0)
    ):
        raise ValueError("Invalid communication counters")
    # Legacy reports omitted the independent norm. Never silently discard
    # an invalid reference when that evidence is present.
    if "reference_norm2" in row:
        norm = row["reference_norm2"]
        if not 0 < norm < math.inf or (
            requires_unit_fidelity(case) and abs(norm - 1) > NORM_TOL
        ):
            raise ValueError("Invalid independent reference norm")
    score = row["fidelity_vs_untruncated"]
    if not parity_only and not (
        abs(row["norm2"] - baseline["norm2"]) <= NORM_TOL
        and abs(score - baseline["fidelity_vs_untruncated"]) <= FIDELITY_TOL
    ):
        raise ValueError("Forward accuracy changed across ranks")
    if not (
        all(
            row[k] is True
            for k in ("passed", "ownership_ok", "transport_ok", "canonical_ok")
        )
        and row["canonical_center"] == center
        and 0 <= row["canonical_residual"] <= FIDELITY_TOL
        and 0 <= row["norm2_delta"] <= NORM_TOL
        and row["norm2"] > 0
        and abs(row["center_norm2"] - row["norm2"]) <= NORM_TOL
        and abs(row["fidelity_vs_local"] - 1) <= FIDELITY_TOL
        and 0 <= score <= 1 + FIDELITY_TOL
        and (
            not requires_unit_fidelity(case)
            or (abs(score - 1) <= FIDELITY_TOL and abs(row["norm2"] - 1) <= NORM_TOL)
        )
    ):
        raise ValueError("Invalid forward accuracy or canonicalization")


def _check_forward_modes(rows: list[Row]) -> None:
    if len({"overlap_selection" in row for row in rows}) > 1:
        raise ValueError("Mixed automatic and fixed overlap")
    if len({"gate_sha256" in row for row in rows}) > 1:
        raise ValueError("Mixed frozen and generated inputs")
    for key in (
        "cpu_double_svd",
        "cycle_rank",
        "wire_lookahead",
        "planned_exchange",
        "exact_controls",
        "structural_rank",
        "stream_ordered",
        "shard_svd_stats",
        "stagger_cuts",
        "saturated_cuts",
        "outward_splits",
        "projection_graphs",
        "batch_single_eigh",
        "grouped_residual",
        "reuse_forward_reports",
        "packed_forward_reports",
        "reuse_forward_schedule",
        "fused_report",
        "refine_projection",
        "narrow_jacobi",
        "controlled_projection",
        "fast_sweep",
        "deferred_sweep",
        "narrow_sweep",
        "long_sweep",
        "extended_prefix",
        "wide_prefix",
        "polar_sweep",
        "long_polar",
        "polar_pipeline",
        "expansion_buckets",
        "expansion_graph",
        "compact_gates",
        "edge_graphs",
        "edge_layers",
        "packed_sites",
        "bucket_graphs",
        "linked_projection",
        "half_projection",
        "defer_sends",
        "direct_p2p",
        "gram_graphs",
        "full_balance",
        "chain_graphs",
    ):
        if key == "wire_lookahead" and rows and "overlap_selection" in rows[0]:
            continue
        if any(r.get(key, False) is not rows[0].get(key, False) for r in rows):
            raise ValueError(f"Inconsistent {key} across workloads")


def strong_series(reports: list[list[Row]]) -> list[Row]:
    """Retain each source row and add ratios relative to the one-rank executor."""
    if len(reports) not in (4, 5) or any(
        len(report) != len(CASES) for report in reports
    ):
        raise ValueError(
            "Expected 1, 2, 4, 8 and optionally 16 ranks with all three workloads"
        )
    if len(reports) == 5 and any(
        not row.get("rank_ownership")
        or any(not rank.get("host_token") for rank in row["rank_ownership"])
        for report in reports
        for row in report
    ):
        raise ValueError("Multi-node series requires placement evidence at every size")
    output = []
    for index, report in enumerate(reports):
        _check_forward_modes(report)
        world = 2**index
        for case, row, base in zip(CASES, report, reports[0], strict=True):
            _check(row, case, world, base)
            speedup = base["median_ms"] / row["median_ms"]
            efficiency = speedup / world
            threshold = _THRESHOLDS.get(world)
            output.append(
                dict(
                    row,
                    scaling="strong",
                    baseline_ms=base["median_ms"],
                    speedup=speedup,
                    efficiency=efficiency,
                    efficiency_target=threshold,
                    target_met=None if threshold is None else efficiency >= threshold,
                    blockers=[
                        "Forward timing series only. Capacity and weak scaling remain unverified."
                    ],
                )
            )
    return output


def verified_strong_series(reports: list[list[Row]]) -> list[Row]:
    """Bind every timed shard to the frozen workload and its validated replay."""
    output = strong_series(reports)
    _verify_frozen_shards(reports)
    return output


def _verify_frozen_shards(reports: list[list[Row]]) -> None:
    from benchmarks.mps_frozen_inputs import sharded_gates

    _check_forward_modes([row for report in reports for row in report])
    reference = reports[-1][0]["rank_ownership"]
    placement = [(r.get("host_token"), r.get("device_token")) for r in reference]
    metadata = [sharded_gates(case)[1] for case in CASES]
    for report in reports:
        for row, expected in zip(report, metadata, strict=True):
            ranks = row["rank_ownership"]
            world = row["world_size"]
            if (
                row["node_count"] != (2 if world == 16 else 1)
                or any(
                    not r.get("host_token") or not r.get("device_token") for r in ranks
                )
                or [(r["host_token"], r["device_token"]) for r in ranks]
                != placement[:world]
            ):
                raise ValueError("Inconsistent strong scaling placement")
            if (
                "balanced_reference_fidelity" not in row
                or "balanced_reference_norm2" not in row
                or any(
                    item.get(key) != expected[key]
                    for item in (row, *ranks)
                    for key in ("gate_sha256", "input_archive_sha256")
                )
            ):
                raise ValueError("Missing frozen inputs or balanced reference")
            _check_shard_replays(ranks, len(row["samples_ms"]), gathered=True)


def reuse_diagnostic(reports: list[list[Row]]) -> list[Row]:
    """Compare matched powers of two starting at one, without issuing a scaling pass."""
    if len(reports) not in (4, 6, 8, 10) or any(
        len(group) != len(CASES) for group in reports
    ):
        raise ValueError(
            "Expected matching baseline and reuse series with all controls"
        )
    toggles = (
        "reuse_forward_schedule",
        "packed_forward_reports",
        "reuse_forward_reports",
    )
    count = len(reports) // 2
    baseline, candidate = reports[:count], reports[count:]
    for enabled, series in ((False, baseline), (True, candidate)):
        for index, group in enumerate(series):
            world = 2**index
            for case, row, base in zip(CASES, group, series[0], strict=True):
                if any(row.get(key) is not enabled for key in toggles):
                    raise ValueError("Unexpected schedule or report policy")
                _check(row, case, world, base)
        _verify_frozen_shards(series)
    output = []
    for index, (left, right) in enumerate(zip(baseline, candidate, strict=True)):
        world = 2**index
        for i, case in enumerate(CASES):
            before, after = left[i], right[i]
            fields = (
                "case",
                "placement",
                "torch_version",
                "backend",
                "device_model",
                "boundary_waves",
                "cost_floor",
                "inward_canonicalization",
                "overlap_boundary_work",
                "shard_streams",
                "shard_buckets",
                "sharded_triton",
                "boundary_buckets",
                "solve_last_on_right",
                "edge_sites",
                "partial_projection",
                "wide_projection_allowed",
            )
            _check_forward_modes([before, dict(after, **dict.fromkeys(toggles, False))])
            if any(before[k] != after[k] for k in fields):
                raise ValueError("Changed setting in reuse comparison")
            if len(before["samples_ms"]) != len(after["samples_ms"]) or (
                before["samples_ms"] == after["samples_ms"]
            ):
                raise ValueError("Mismatched or repeated timing series")
            for a, b in zip(
                before["rank_ownership"], after["rank_ownership"], strict=True
            ):
                if any(
                    a[k] != b[k]
                    for k in (
                        "host_token",
                        "device_token",
                        "sites",
                        "validated_shard_sha256",
                    )
                ):
                    raise ValueError("Changed device, ownership or shard output")
            output.append(
                dict(
                    case=case.name,
                    world_size=world,
                    baseline_ms=before["median_ms"],
                    reuse_ms=after["median_ms"],
                    speedup=before["median_ms"] / after["median_ms"],
                    baseline_efficiency=baseline[0][i]["median_ms"]
                    / (world * before["median_ms"]),
                    reuse_efficiency=candidate[0][i]["median_ms"]
                    / (world * after["median_ms"]),
                    schedule_hits=[r["schedule_hits"] for r in after["rank_ownership"]],
                    decoder_hits=[
                        r["report_decoder_hits"] for r in after["rank_ownership"]
                    ],
                    release_gate_allowed=False,
                    scalability_claim_allowed=False,
                )
            )
    return output


def precision_series(reports: list[list[Row]]) -> list[Row]:
    """Compare cap pairs with exact controls at one, eight and sixteen ranks."""
    worlds = (1, 8, 16)
    if len(reports) != len(worlds) or any(
        len(rows) != len(PRECISION_CASES) for rows in reports
    ):
        raise ValueError("Expected all four precision cases at 1, 8 and 16 ranks")
    flat = [row for report in reports for row in report]
    _check_forward_modes(flat)
    version = (flat[0].get("cuquantum_mps") or {}).get("version")
    results = []
    for world, rows in zip(worlds, reports, strict=True):
        for index, (case, row, base) in enumerate(
            zip(PRECISION_CASES, rows, reports[0], strict=True)
        ):
            if (
                not version
                or (row.get("cuquantum_mps") or {}).get("version") != version
                or row.get("exact_controls") is not True
                or row.get("local_world_size") != min(world, 8)
                or "balanced_reference_fidelity" not in row
                or "reference_norm2" not in row
                or len(row["samples_ms"]) != len(flat[0]["samples_ms"])
                or any("host_token" not in r for r in row["rank_ownership"])
            ):
                raise ValueError("Incomplete precision or placement evidence")
            _check(row, case, world, base)
            speedup = base["median_ms"] / row["median_ms"]
            efficiency = speedup / world
            target = _THRESHOLDS.get(world)
            low = rows[index - 1] if index % 2 else row
            results.append(
                dict(
                    row,
                    scaling="precision_diagnostic",
                    exact_required=requires_unit_fidelity(case),
                    speedup=speedup,
                    efficiency=efficiency,
                    efficiency_target=target,
                    target_met=None if target is None else efficiency >= target,
                    time_ratio_to_lower_cap=row["median_ms"] / low["median_ms"],
                    peak_allocated_bytes=max(
                        row["memory"]["torch_peak_allocated_bytes_by_rank"]
                    ),
                    blockers=[
                        "Paired cap diagnostics do not replace the fixed scaling series."
                    ],
                )
            )
    return results


def cpu_parity(rows: list[Row], long: list[Row] | None = None) -> list[Row]:
    """Check distributed frozen CPU results without producing speed ratios."""
    cases = (*SUITE, *STRESS)
    if len(rows) != len(cases) or rows[0]["world_size"] < 2:
        raise ValueError("Expected complete distributed core and stress sets")
    if long is not None:
        if len(long) != len(LONG):
            raise ValueError("Expected complete long suite")
        rows = [*rows, *long]
        cases = (*cases, *LONG)
    _check_forward_modes(rows)
    results = []
    baseline = rows[0]
    for case, row in zip(cases, rows, strict=True):
        # Core and long suites are calibrated in separate files.
        if long and row is long[0] and "overlap_plan_sha256" in baseline:
            baseline = dict(
                baseline, overlap_plan_sha256=row.get("overlap_plan_sha256")
            )
        if (
            row.get("cuquantum_mps") is not None
            or not row.get("gate_sha256")
            or "balanced_reference_fidelity" not in row
            or row["node_count"] != rows[0]["node_count"]
            or row["local_world_size"] != rows[0]["local_world_size"]
        ):
            raise ValueError("Expected frozen CPU parity with capped references")
        _check(
            row,
            case,
            rows[0]["world_size"],
            baseline,
            parity_only=True,
            cpu_diagnostic=True,
        )
        results.append(
            dict(
                case=case.name,
                world_size=row["world_size"],
                node_count=row["node_count"],
                capped_fidelity=row["balanced_reference_fidelity"],
                untruncated_fidelity=row["fidelity_vs_untruncated"],
                capped_norm_delta=abs(row["balanced_reference_norm2"] - row["norm2"]),
                scalability_claim_allowed=False,
                release_gate_allowed=False,
            )
        )
    return results


def cycle_parity(rows: list[Row]) -> list[Row]:
    """Verify all frozen workloads and separate GPU validation from shard placement."""
    cases = (*SUITE, *STRESS, *LONG)
    if len(rows) != len(cases) or rows[0]["world_size"] < 2:
        raise ValueError("Expected a complete distributed cycle cohort")
    _check_forward_modes(rows)
    base = rows[0]
    cpu = base["backend"] == "gloo"
    ranks = base["rank_ownership"]
    gpu = (base.get("cuquantum_mps") or {}).get("reference_gpu")
    if not gpu:
        raise ValueError("Missing cuQuantum reference GPU")
    results = []
    for case, row in zip(cases, rows, strict=True):
        comparison = row.get("cuquantum_mps") or {}
        if (
            row.get("cuq_cycle") is not True
            or comparison.get("reference_gpu") != gpu
            or row["local_world_size"] != base["local_world_size"]
            or row["node_count"] != base["node_count"]
            or [(r["host_token"], r.get("device_token")) for r in row["rank_ownership"]]
            != [(r["host_token"], r.get("device_token")) for r in ranks]
            or (
                cpu
                and (
                    not isinstance(row.get("snapshot_sha256"), str)
                    or not re.fullmatch("[a-f0-9]{64}", row["snapshot_sha256"])
                )
            )
            or (
                not cpu
                and (
                    "snapshot_sha256" in row
                    or gpu["device_token"] != ranks[0]["device_token"]
                    or gpu["host_token"] != ranks[0]["host_token"]
                )
            )
        ):
            raise ValueError("Inconsistent cycle comparison placement")
        _check(
            row, case, base["world_size"], base, parity_only=True, cpu_diagnostic=cpu
        )
        results.append(
            dict(
                case=case.name,
                world_size=row["world_size"],
                node_count=row["node_count"],
                backend=row["backend"],
                local_world_size=row["local_world_size"],
                distribution_semantics=row["distribution_semantics"],
                rank_ownership=[
                    dict(rank=r["rank"], sites=r["sites"], node_rank=r["node_rank"])
                    for r in row["rank_ownership"]
                ],
                memory=row["memory"],
                communication=row["communication"],
                blockers=[
                    "Parity only. Reference GPU executes outside sharded timing."
                ],
                cycle_stop=comparison["cycle_stop"],
                strict=comparison["metrics"]["sharded"]["strict"],
                capped=row["balanced_reference_fidelity"],
                norm2_delta=abs(row["norm2"] - row["balanced_reference_norm2"]),
                scalability_claim_allowed=False,
                release_gate_allowed=False,
            )
        )
    return results


def direct_parity(rows: list[Row]) -> list[Row]:
    """Validate the full accuracy set without making timing claims."""
    cases = (*SUITE, *STRESS)
    if len(rows) != len(cases) or rows[0]["world_size"] < 2:
        raise ValueError("Expected complete distributed core and stress sets")
    version = (rows[0].get("cuquantum_mps") or {}).get("version")
    results = []
    for case, row in zip(cases, rows, strict=True):
        comparison = row.get("cuquantum_mps") or {}
        if row.get("cuq_cycle") or not version or comparison.get("version") != version:
            raise ValueError("Missing or mismatched cuQuantum version")
        _check(
            row,
            case,
            rows[0]["world_size"],
            rows[0],
            parity_only=True,
        )
        results.append(
            dict(
                case=case.name,
                world_size=row["world_size"],
                version=version,
                **comparison["metrics"],
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verified-strong", action="store_true")
    mode.add_argument("--reuse-diagnostic", action="store_true")
    mode.add_argument("--direct-parity", action="store_true")
    mode.add_argument("--cycle-parity", action="store_true")
    mode.add_argument("--cpu-parity", action="store_true")
    mode.add_argument("--precision-series", action="store_true")
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in args.reports]
    if args.verified_strong:
        rows = verified_strong_series(reports)
    elif args.reuse_diagnostic:
        rows = reuse_diagnostic(reports)
    elif args.cycle_parity:
        if len(reports) != 1:
            parser.error("Supply one complete cycle report")
        rows = cycle_parity(reports[0])
    elif args.precision_series:
        rows = precision_series(reports)
    elif args.cpu_parity:
        if len(reports) > 2:
            parser.error("Supply core and stress together, then optionally long")
        rows = cpu_parity(*reports)
    elif args.direct_parity:
        rows = [item for report in reports for item in direct_parity(report)]
    else:
        rows = strong_series(reports)
    print(json.dumps(rows, indent=2, allow_nan=False))
    if args.verified_strong and any(row["target_met"] is False for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
