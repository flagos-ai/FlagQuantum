"""Verify fixed-density, connected MPS forward runs from one through 64 ranks.

Use --cpu-diagnostic only for local Gloo checks. Only complete NCCL series
evaluate the 64-GPU timing objective. No result certifies memory capacity.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from benchmarks.mps_forward_parity import FIDELITY_TOL, NORM_TOL, Case
from benchmarks.mps_sharded_forward import _check_shard_replays, weak_cases
from benchmarks.mps_strong_scaling import Row, _check, _check_forward_modes

WORLDS = (1, 2, 4, 8, 16, 32, 64)


def split_work(
    case: Case, plan: tuple[tuple[int, ...], ...], *, structural_rank: bool = False
) -> list[int]:
    """Estimate dense split work at the actual solver owner, including cuts."""
    owners = {q: rank for rank, sites in enumerate(plan) for q in sites}
    costs = [0] * len(plan)
    widths = [1] * (case.wires + 1)
    for layer in range(case.depth):
        for q in range(layer % 2, case.wires - 1, 2):
            m, n = 2 * widths[q], 2 * widths[q + 2]
            costs[owners[q]] += m * n * min(m, n)
            cap = min(case.cap, 2 * widths[q + 1]) if structural_rank else case.cap
            widths[q + 1] = min(m, n, cap)
    return costs


def _workload(row: Row, case: Case, world: int) -> list[int]:
    if not (
        row["boundary_waves"]
        and row["inward_canonicalization"]
        and row["overlap_boundary_work"]
        and row["cost_floor"] == 0.35
    ):
        raise ValueError("Expected fixed weak-scaling schedule")
    plan = tuple(tuple(r["sites"]) for r in row["rank_ownership"])
    costs = split_work(
        case, plan, structural_rank=row.get("structural_rank_active", False)
    )
    if min(costs) <= 0 or max(costs) > 1.10 * min(costs):
        raise ValueError("Unbalanced solver work")
    scopes = row["communication"]["p2p_by_scope"]
    # Every cut participates in half of the layers with one send in each
    # direction, then one triangular transfer during canonicalization.
    between = row["node_count"] - 1
    for scope, cuts in (("inter_node", between), ("intra_node", world - 1 - between)):
        if scopes[scope]["sends"] != cuts * (case.depth + 1):
            raise ValueError("Boundary traffic does not cover the connected chain")
    norm = row["local_norm2"]
    score = row["local_fidelity_vs_untruncated"]
    if not (
        0 < norm < math.inf
        and row["norm2_delta"] == abs(row["norm2"] - norm)
        and row["norm2_delta"] <= NORM_TOL * norm
        and abs(row["center_norm2"] - row["norm2"]) <= NORM_TOL * norm
        and 0 <= score <= 1 + FIDELITY_TOL
        and abs(score - row["fidelity_vs_untruncated"]) <= FIDELITY_TOL
    ):
        raise ValueError("Local and sharded reference checks disagree")
    return costs


def weak_series(
    reports: list[list[Row]], *, cpu_diagnostic: bool = False, partial: bool = False
) -> list[Row]:
    """Audit a contiguous prefix of the fixed sizes or require the full run."""
    if (
        not 1 <= len(reports) <= len(WORLDS)
        or (not cpu_diagnostic and not partial and len(reports) != len(WORLDS))
        or any(len(rows) != 2 for rows in reports)
    ):
        raise ValueError(
            "Expected two connected workloads at every required rank count"
        )
    if not (cpu_diagnostic or partial) and any(
        not row.get("gate_sha256") or not row.get("input_archive_sha256")
        for rows in reports
        for row in rows
    ):
        raise ValueError("Full weak scaling requires --frozen-inputs at every size")
    if not (cpu_diagnostic or partial) and any(
        "balanced_reference_fidelity" not in row for rows in reports for row in rows
    ):
        raise ValueError(
            "Full weak scaling requires --balanced-reference at every size"
        )
    results = []
    baselines = []
    for world, rows in zip(WORLDS[: len(reports)], reports, strict=True):
        _check_forward_modes(rows)
        for i, (row, case) in enumerate(zip(rows, weak_cases(world), strict=True)):
            baseline = reports[0][i]
            _check(
                row,
                case,
                world,
                baseline,
                parity_only=True,
                cpu_diagnostic=cpu_diagnostic,
            )
            if len(row["samples_ms"]) < 5 or not all(
                "host_token" in rank for rank in row["rank_ownership"]
            ):
                raise ValueError(
                    "Weak scaling requires placement tokens and five or more samples"
                )
            if row.get("gate_sha256"):
                _check_shard_replays(
                    row["rank_ownership"], len(row["samples_ms"]), gathered=True
                )
            if not cpu_diagnostic and row["local_world_size"] != min(
                world, reports[-1][i]["local_world_size"]
            ):
                raise ValueError(
                    "Expected fixed per-node GPU count after the first full node"
                )
            if i and [
                (r["host_token"], r["device_token"]) for r in row["rank_ownership"]
            ] != [
                (r["host_token"], r["device_token"]) for r in rows[0]["rank_ownership"]
            ]:
                raise ValueError("Device assignments changed between workloads")
            if i and any(
                row[k] != rows[0][k]
                for k in (
                    "node_count",
                    "device_model",
                    "local_world_size",
                    "torch_version",
                    "sharded_triton",
                    "shard_buckets",
                    "shard_streams",
                    "boundary_buckets",
                )
            ):
                raise ValueError("Different configurations within one size")
            costs = _workload(row, case, world)
            if world == 1:
                baselines.append(costs[0])
            work_ratio = sum(costs) / (world * baselines[i])
            if work_ratio < 1:
                raise ValueError("Per-rank solver work shrank")
            assess = world == 64 and not (cpu_diagnostic or partial)
            efficiency = (
                None if cpu_diagnostic else baseline["median_ms"] / row["median_ms"]
            )
            results.append(
                dict(
                    case=case.name,
                    gate_sha256=row.get("gate_sha256"),
                    input_archive_sha256=row.get("input_archive_sha256"),
                    world_size=world,
                    node_count=row["node_count"],
                    backend=row["backend"],
                    stagger_cuts=row.get("stagger_cuts", False),
                    shard_svd_stats=row.get("shard_svd_stats", False),
                    chain_graphs=row.get("chain_graphs", False),
                    projection_graphs=row.get("projection_graphs", False),
                    batch_single_eigh=row.get("batch_single_eigh", False),
                    grouped_residual=row.get("grouped_residual", False),
                    reuse_forward_reports=row.get("reuse_forward_reports", False),
                    packed_forward_reports=row.get("packed_forward_reports", False),
                    reuse_forward_schedule=row.get("reuse_forward_schedule", False),
                    fused_report=row.get("fused_report", False),
                    refine_projection=row.get("refine_projection", False),
                    narrow_jacobi=row.get("narrow_jacobi", False),
                    controlled_projection=row.get("controlled_projection", False),
                    fast_sweep=row.get("fast_sweep", False),
                    deferred_sweep=row.get("deferred_sweep", False),
                    narrow_sweep=row.get("narrow_sweep", False),
                    long_sweep=row.get("long_sweep", False),
                    extended_prefix=row.get("extended_prefix", False),
                    wide_prefix=row.get("wide_prefix", False),
                    polar_sweep=row.get("polar_sweep", False),
                    long_polar=row.get("long_polar", False),
                    polar_pipeline=row.get("polar_pipeline", False),
                    expansion_buckets=row.get("expansion_buckets", False),
                    compact_gates=row.get("compact_gates", False),
                    edge_graphs=row.get("edge_graphs", False),
                    edge_layers=row.get("edge_layers", False),
                    packed_sites=row.get("packed_sites", False),
                    bucket_graphs=row.get("bucket_graphs", False),
                    linked_projection=row.get("linked_projection", False),
                    defer_sends=row.get("defer_sends", False),
                    direct_p2p=row.get("direct_p2p", False),
                    gram_graphs=row.get("gram_graphs", False),
                    full_balance=row.get("full_balance", False),
                    partial_projection=row.get("partial_projection", False),
                    half_projection=row.get("half_projection", False),
                    half_projection_active=row.get("half_projection_active", False),
                    balanced_reference_fidelity=row.get("balanced_reference_fidelity"),
                    balanced_reference_norm2=row.get("balanced_reference_norm2"),
                    stream_ordered=row.get("stream_ordered", False),
                    planned_exchange=row.get("planned_exchange", False),
                    structural_rank=row.get("structural_rank", False),
                    wires_per_rank=case.wires // world,
                    gate_count=row["original_gate_count"],
                    split_costs_by_rank=costs,
                    mean_split_work_vs_one_rank=work_ratio,
                    median_ms=row["median_ms"],
                    efficiency=efficiency,
                    target_met=bool(efficiency is not None and efficiency >= 0.70)
                    if assess
                    else None,
                    p2p_by_scope=row["communication"]["p2p_by_scope"],
                    fidelity_vs_local=row["fidelity_vs_local"],
                    fidelity_vs_untruncated=row["fidelity_vs_untruncated"],
                    scalability_claim_allowed=False,
                    release_gate_allowed=False,
                )
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-diagnostic", action="store_true")
    mode.add_argument("--partial", action="store_true")
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    rows = weak_series(
        [json.loads(p.read_text(encoding="utf-8")) for p in args.reports],
        cpu_diagnostic=args.cpu_diagnostic,
        partial=args.partial,
    )
    print(json.dumps(rows, indent=2, allow_nan=False))
    if any(row["target_met"] is False for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
