"""Check paired ABBA timings for complete sharded MPS forward workloads."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.mps_strong_scaling import CASES, Row, _check

_SETTINGS = (
    "device_model",
    "torch_version",
    "local_world_size",
    "node_count",
    "placement",
    "cost_floor",
    "boundary_waves",
    "overlap_boundary_work",
    "inward_canonicalization",
    "sharded_triton",
    "shard_buckets",
    "shard_streams",
    "planned_exchange",
    "stream_ordered",
    "shard_svd_stats",
    "chain_graphs",
    "exact_controls",
    "saturated_cuts",
    "outward_splits",
    "edge_sites",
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
    "structural_rank",
    "stagger_cuts",
    "boundary_buckets",
)


def _configuration(row: Row) -> tuple[object, ...]:
    ranks = row["rank_ownership"]
    if not ranks or any(
        not r.get("host_token") or not r.get("device_token") or not r.get("samples_ms")
        for r in ranks
    ):
        raise ValueError("Per-rank timing and device identities required")
    version = (row.get("cuquantum_mps") or {}).get("version")
    if not version:
        raise ValueError("Direct cuQuantum MPS comparison required")
    return (
        version,
        tuple(row.get(k, False) for k in _SETTINGS),
        tuple((r["host_token"], r["device_token"]) for r in ranks),
        len(row["samples_ms"]),
    )


def paired_regression(
    groups: list[Row],
    *,
    world: int,
    baseline: str,
    candidate: str,
    compare_single_eigh: bool = False,
    compare_fused_report: bool = False,
    compare_refine_projection: bool = False,
    compare_narrow_jacobi: bool = False,
    compare_controlled_projection: bool = False,
    compare_fast_sweep: bool = False,
    compare_deferred_sweep: bool = False,
    compare_narrow_sweep: bool = False,
    compare_long_sweep: bool = False,
    compare_compact_gates: bool = False,
    compare_edge_graphs: bool = False,
    compare_edge_layers: bool = False,
    compare_packed_sites: bool = False,
    compare_bucket_graphs: bool = False,
    compare_linked_projection: bool = False,
    compare_defer_sends: bool = False,
    compare_direct_p2p: bool = False,
    compare_gram_graphs: bool = False,
    compare_full_balance: bool = False,
) -> Row:
    """Fail on any latency regression above 5% after checking all four runs."""
    if type(world) is not int or world < 2 or len(groups) != len(CASES):
        raise ValueError("Expected a sharded run with all three fixed workloads")
    if not baseline.strip() or not candidate.strip() or baseline == candidate:
        raise ValueError("Distinct implementation names required")
    switches = [
        key
        for key, enabled in (
            ("fused_report", compare_fused_report),
            ("batch_single_eigh", compare_single_eigh),
            ("refine_projection", compare_refine_projection),
            ("narrow_jacobi", compare_narrow_jacobi),
            ("controlled_projection", compare_controlled_projection),
            ("fast_sweep", compare_fast_sweep),
            ("deferred_sweep", compare_deferred_sweep),
            ("narrow_sweep", compare_narrow_sweep),
            ("long_sweep", compare_long_sweep),
            ("compact_gates", compare_compact_gates),
            ("edge_graphs", compare_edge_graphs),
            ("edge_layers", compare_edge_layers),
            ("packed_sites", compare_packed_sites),
            ("bucket_graphs", compare_bucket_graphs),
            ("linked_projection", compare_linked_projection),
            ("defer_sends", compare_defer_sends),
            ("direct_p2p", compare_direct_p2p),
            ("gram_graphs", compare_gram_graphs),
            ("full_balance", compare_full_balance),
        )
        if enabled
    ]
    if len(switches) > 1:
        raise ValueError("Only one comparison setting may vary")
    switch = switches[0] if switches else None
    settings = None
    rows = []
    failed = []
    for case, group in zip(CASES, groups, strict=True):
        runs = group["paired"]
        if group.get("passed") is not True or [
            r.get("implementation") for r in runs
        ] != [baseline, candidate, candidate, baseline]:
            raise ValueError(f"{case.name} requires four successful ABBA blocks")
        for run in runs:
            reference = runs[0]
            if switch is not None:
                # Normalize only the intentionally varied setting. The full
                # validator still checks each run's actual eligibility.
                enabled = run["implementation"] == candidate
                if run.get(switch) is not enabled:
                    raise ValueError("Incorrect comparison sequence")
                reference = {**reference, switch: enabled}
                config = _configuration({**run, switch: False})
            else:
                config = _configuration(run)
            if settings is None:
                settings = config
            if settings != config:
                raise ValueError(
                    f"{case.name} changed devices, settings or sample count"
                )
            _check(run, case, world, reference)
        # Each sample is already the maximum over ranks. Preserve equal weight
        # per iteration even when one block has a large outlier.
        old, new = (
            statistics.median(runs[i]["samples_ms"] + runs[j]["samples_ms"])
            for i, j in ((0, 3), (1, 2))
        )
        if new > 1.05 * old:
            failed.append(case.name)
        rows.append(
            dict(
                case=case.name,
                baseline_ms=old,
                candidate_ms=new,
                ratio=new / old,
                blocks_ms=[r["median_ms"] for r in runs],
            )
        )
    return dict(
        world_size=world,
        baseline=baseline,
        candidate=candidate,
        results=rows,
        failed=failed,
        passed=not failed,
        release_gate_allowed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--compare-single-eigh", action="store_true")
    parser.add_argument("--compare-fused-report", action="store_true")
    parser.add_argument("--compare-refine-projection", action="store_true")
    parser.add_argument("--compare-narrow-jacobi", action="store_true")
    parser.add_argument("--compare-controlled-projection", action="store_true")
    parser.add_argument("--compare-fast-sweep", action="store_true")
    parser.add_argument("--compare-deferred-sweep", action="store_true")
    parser.add_argument("--compare-narrow-sweep", action="store_true")
    parser.add_argument("--compare-long-sweep", action="store_true")
    parser.add_argument("--compare-compact-gates", action="store_true")
    parser.add_argument("--compare-edge-graphs", action="store_true")
    parser.add_argument("--compare-edge-layers", action="store_true")
    parser.add_argument("--compare-packed-sites", action="store_true")
    parser.add_argument("--compare-bucket-graphs", action="store_true")
    parser.add_argument("--compare-linked-projection", action="store_true")
    parser.add_argument("--compare-defer-sends", action="store_true")
    parser.add_argument("--compare-direct-p2p", action="store_true")
    parser.add_argument("--compare-gram-graphs", action="store_true")
    parser.add_argument("--compare-full-balance", action="store_true")
    args = parser.parse_args()
    groups = json.loads(args.report.read_text(encoding="utf-8"))
    result = paired_regression(
        groups,
        world=args.world,
        baseline=args.baseline,
        candidate=args.candidate,
        compare_single_eigh=args.compare_single_eigh,
        compare_fused_report=args.compare_fused_report,
        compare_refine_projection=args.compare_refine_projection,
        compare_narrow_jacobi=args.compare_narrow_jacobi,
        compare_controlled_projection=args.compare_controlled_projection,
        compare_fast_sweep=args.compare_fast_sweep,
        compare_deferred_sweep=args.compare_deferred_sweep,
        compare_narrow_sweep=args.compare_narrow_sweep,
        compare_long_sweep=args.compare_long_sweep,
        compare_compact_gates=args.compare_compact_gates,
        compare_edge_graphs=args.compare_edge_graphs,
        compare_edge_layers=args.compare_edge_layers,
        compare_packed_sites=args.compare_packed_sites,
        compare_bucket_graphs=args.compare_bucket_graphs,
        compare_linked_projection=args.compare_linked_projection,
        compare_defer_sends=args.compare_defer_sends,
        compare_direct_p2p=args.compare_direct_p2p,
        compare_gram_graphs=args.compare_gram_graphs,
        compare_full_balance=args.compare_full_balance,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
