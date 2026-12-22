"""Replay a two-host Gloo ABBA trial against fixed-cap CUDA MPS snapshots."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    fidelity,
    gate_digest,
    inner,
)
from benchmarks.mps_frozen_inputs import sharded_gates
from benchmarks.mps_layout_trial import CASES, ORDER
from benchmarks.mps_shard_snapshot import load_sites, verify_sites
from benchmarks.mps_sharded_forward import (
    _reference_score,
    layout_gates,
    ownership_check,
    peer_totals,
    routed,
)
from flagquantum.runtime.executors.mps.state import initial_mps_ownership


def require(ok: bool, field: str) -> None:
    if not ok:
        raise ValueError(f"Invalid layout trial {field}")


def timing(row: dict[str, Any], repeats: int) -> float:
    samples = [rank["samples_ms"] for rank in row["rank_ownership"]]
    require(
        repeats >= 5
        and len(samples) == 2
        and all(
            len(s) == repeats and all(math.isfinite(x) and x > 0 for x in s)
            for s in samples
        ),
        "samples",
    )
    slowest = list(map(max, *samples))
    value = statistics.median(slowest)
    require(row["samples_ms"] == slowest and row["median_ms"] == value, "rank timing")
    return value


@torch.no_grad()
def audit(
    layout: Path, reference: Path, *, compare_reverse: bool = False
) -> dict[str, Any]:
    rows = [json.loads(s) for s in (layout / "rows.jsonl").read_text().splitlines()]
    refs = [
        json.loads(s) for s in (reference / "reference.jsonl").read_text().splitlines()
    ]
    require(
        len(rows) == len(CASES) * len(ORDER) and len(refs) == len(CASES), "coverage"
    )
    hosts = [r["host_token"] for r in rows[0]["rank_ownership"]]
    require(len(set(hosts)) == 2 and all(hosts), "hosts")
    repeats = len(rows[0]["samples_ms"])
    results = []
    for j, (case, gpu) in enumerate(zip(CASES, refs, strict=True)):
        original, meta = sharded_gates(case)
        require(
            gpu["driver"] == "gesvd"
            and all(
                gpu[k] == refs[0][k]
                for k in ("version", "host_token", "device_token", "device_model")
            ),
            "GPU reference",
        )
        gesvd, anchor = load_sites(reference, case, gpu)
        norm = inner(gesvd, gesvd).real
        parts = initial_mps_ownership(case.wires, 2)
        times = {False: [], True: []}
        plans = []
        counts = {}
        errors, norms = [], []
        for i, on in enumerate(ORDER):
            row = rows[j * len(ORDER) + i]
            ranks = row["rank_ownership"]
            stream = (
                layout_gates(case, original, parts, 1, reverse=compare_reverse and on)
                if compare_reverse or on
                else routed(original, centered=False)
            )
            expected = dict(
                **meta,
                reuse_layout=compare_reverse or on,
                layout_digest=gate_digest(stream),
            )
            require(
                all(
                    r.get("reverse_layout", False) is (compare_reverse and on)
                    for r in [row, *ranks]
                ),
                "layout mode",
            )
            require(
                all(
                    record[k] == v
                    for record in [row, *ranks]
                    for k, v in expected.items()
                )
                and all(gpu[k] == v for k, v in meta.items()),
                "input or route",
            )
            settings = dict(
                world_size=2,
                local_world_size=1,
                node_count=2,
                device="cpu",
                placement="uniform",
                original_gate_count=len(original),
                routed_gate_count=len(stream),
                planned_exchange=True,
                cpu_double_svd=True,
                inward_canonicalization=True,
                reuse_forward_schedule=True,
                passed=True,
                canonical_ok=True,
                ownership_ok=True,
                transport_ok=True,
                release_gate_allowed=False,
                scalability_claim_allowed=False,
            )
            require(all(row[k] == v for k, v in settings.items()), "configuration")
            times[on].append(timing(row, repeats))
            require(ownership_check(ranks, case.wires, stream), "ownership")
            for rank, r in enumerate(ranks):
                require(
                    r["sites"] == list(parts[rank])
                    and r["node_rank"] == rank
                    and r["local_rank"] == 0
                    and r["host_token"] == hosts[rank]
                    and r["schedule_builds"] == 1
                    and r["schedule_hits"] == repeats
                    and 0 <= r["layout_planning_ms"] < math.inf,
                    "rank",
                )
            if on:
                plans.append(max(r["layout_planning_ms"] for r in ranks))
            scopes = peer_totals(ranks)
            comm = row["communication"]
            crossing = ranks[0]["boundary_gates"]
            sends = 2 * crossing + 1
            size = scopes["inter_node"]["payload_bytes"]
            require(
                scopes == comm["p2p_by_scope"]
                and sends
                == scopes["inter_node"]["sends"]
                == comm["p2p_sends_including_canonicalization"]
                and size == comm["p2p_payload_bytes_including_canonicalization"]
                and comm["boundary_tensor_transfers"] == 2 * crossing
                and all(
                    r["boundary_bytes"] == comm["boundary_payload_bytes"] for r in ranks
                ),
                "traffic",
            )
            values = dict(crossings=crossing, sends=sends, bytes=size)
            require(counts.setdefault(on, values) == values, "repeat traffic")
            _, actual, capped, ref, ref_norm = verify_sites(layout / str(i), case, row)
            errors.extend(
                abs(1 - v)
                for v in (
                    fidelity(actual, gesvd),
                    fidelity(anchor, capped),
                    fidelity(gesvd, anchor),
                    _reference_score(gesvd, ref, norm, ref_norm),
                    row["fidelity_vs_local"],
                    row["balanced_reference_fidelity"],
                    row["fidelity_vs_untruncated"],
                )
            )
            norms.extend(
                abs(v) for v in (norm - 1, row["norm2"] - 1, row["norm2"] - norm)
            )
            require(
                all(v <= FIDELITY_TOL for v in errors)
                and all(v <= NORM_TOL for v in norms),
                case.name + " precision",
            )
        off_ms, on_ms = [statistics.geometric_mean(times[k]) for k in (False, True)]
        results.append(
            dict(
                case=case.name,
                off_ms=off_ms,
                on_ms=on_ms,
                speedup=off_ms / on_ms,
                plan_ms=statistics.mean(plans),
                max_infidelity=max(errors),
                max_norm_delta=max(norms),
                **{"base_" + k: v for k, v in counts[False].items()},
                **counts[True],
            )
        )
    return dict(
        compare_reverse=compare_reverse,
        blocks=len(rows),
        repeats=repeats,
        device=refs[0]["device_model"],
        cuquantum=refs[0]["version"],
        wins=sum(r["speedup"] > 1 for r in results),
        geomean=statistics.geometric_mean(r["speedup"] for r in results),
        totals={
            k: sum(r[k] for r in results)
            for k in (
                "base_crossings",
                "crossings",
                "base_sends",
                "sends",
                "base_bytes",
                "bytes",
            )
        },
        cases=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--compare-reverse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = audit(args.layout, args.reference, compare_reverse=args.compare_reverse)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
