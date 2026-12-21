"""Recompute cap-by-cap precision, speed and regression from raw snapshots."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

from benchmarks.mps_balanced_reference import checked_sites
from benchmarks.mps_forward_parity import (
    DRIVERS,
    FIDELITY_TOL,
    NORM_TOL,
    Case,
    Gate,
    Sites,
    dense,
    fidelity,
    gate_digest,
    inner,
    qualifies,
)
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_ring_audit import metric
from benchmarks.mps_small_bonds import ORDER, PAIRS, REPEATS


def require(value: bool, field: str) -> None:
    if not value:
        raise ValueError(f"Invalid small-bond trial {field}")


def latency(samples: list[float]) -> float:
    require(
        len(samples) == REPEATS
        and all(type(t) in (int, float) and 0 < t < math.inf for t in samples),
        "samples",
    )
    return statistics.median(samples)


def abba(
    case: Case, gates: list[Gate], blocks: list[dict[str, Any]]
) -> tuple[float, float]:
    pairs = sum(len(w) == 2 and w[1] == w[0] + 1 for w, _ in gates)
    swaps = sum(2 * (abs(w[0] - w[1]) - 1) for w, _ in gates if len(w) == 2)
    require(tuple(b["mode"] for b in blocks) == ORDER, "order")
    times = []
    for b in blocks:
        adj, group = b["grouped_adjacent"], b["grouped_swaps"]
        require(
            type(adj) is type(group) is int
            and 0 <= adj <= pairs
            and adj not in (1, 2)
            and 0 <= group <= swaps
            and group != 1
            and b["swaps"] == swaps,
            "route",
        )
        if b["mode"] == "previous" and case.cap not in (6, 8):
            require(adj == group == 0, "baseline grouping")
        times.append(latency(b["samples"]))
    return statistics.geometric_mean((times[0], times[3])), statistics.geometric_mean(
        times[1:3]
    )


def assess(
    case: Case, gates: list[Gate], ref: Sites, row: dict[str, Any], data: dict[str, Any]
) -> dict[str, Any]:
    outputs, records = data["outputs"], data["records"]
    keys = {str(i) for i in range(len(ORDER))}
    require(
        set(records) == keys
        and set(outputs) == keys.union(DRIVERS)
        and set(row["cuq_samples"]) == set(DRIVERS)
        and not row["errors"],
        "method coverage",
    )
    require(bool(records["0"]), "empty truncation trace")
    for item in records["0"]:
        require(
            0 <= item["bond"] < case.wires - 1
            and 1 <= item["kept_rank"] < item["original_rank"]
            and item["kept_rank"] <= case.cap
            and item["cutoff"] == 0
            and 0 <= item["discarded_weight"] < math.inf,
            "trace",
        )
    old, new = abba(case, gates, row["blocks"])
    identical = all(
        records[k] == records["0"]
        and all(
            torch.equal(a, b) for a, b in zip(outputs[k], outputs["0"], strict=True)
        )
        for k in keys
    )
    ideal = dense(case.wires, gates)
    norm = inner(ref, ref).real
    checks = {
        k: dict(metric(case, x, ref, ideal), strict=fidelity(x, outputs["gesvd"]))
        for k, x in outputs.items()
    }
    passed = [
        k
        for k, m in checks.items()
        if abs(1 - m["capped"]) <= FIDELITY_TOL and m["norm_delta"] <= NORM_TOL
    ]
    valid = [k for k in checks if qualifies(checks, k, case, capped_norm2=norm)]
    cuq = {k: latency(row["cuq_samples"][k]) for k in DRIVERS}
    best = min((k for k in DRIVERS if k in valid), key=cuq.__getitem__, default=None)
    eligible = best is not None and identical and keys.issubset(valid)
    return dict(
        case=case.name,
        cap=case.cap,
        family=case.family,
        previous_ms=old,
        auto_ms=new,
        latency_ratio=new / old,
        identical=identical,
        records=len(records["0"]),
        metrics=checks,
        capped_norm2=norm,
        independent_pass=passed,
        fq_pass=keys.issubset(passed),
        qualified=valid,
        cuq_ms=cuq,
        best=best,
        speedup=cuq[best] / new if eligible and best else None,
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    require([r["case"] for r in rows] == [c.name for _, c in PAIRS], "coverage")
    regressions = [r["case"] for r in rows if r["latency_ratio"] > 1.05]
    failures = [r["case"] for r in rows if not r["fq_pass"] or not r["identical"]]
    missing = [r["case"] for r in rows if r["speedup"] is None]
    gains = [r["speedup"] for r in rows if r["speedup"] is not None]
    gain = statistics.geometric_mean(gains) if not missing else None
    return dict(
        regressions=regressions,
        fq_failures=failures,
        unqualified=missing,
        wins=sum(x > 1 for x in gains),
        cuq_geomean=gain,
        by_cap={
            str(cap): statistics.geometric_mean(
                1 / r["latency_ratio"] for r in rows if r["cap"] == cap
            )
            for cap in range(2, 9)
        },
        passed=not regressions and not failures and gain is not None and gain >= 1.5,
        release_gate_allowed=False,
    )


def layer_swaps(case: Case, gates: list[Gate], count: int) -> int:
    """Replay the matching boundary and allow only whole SWAP-run fallbacks."""
    seen: set[int] = set()
    possible = {0}
    for wires, _ in gates:
        if len(wires) == 1:
            require(not seen or len(seen) == case.wires, "matching layer")
            continue
        require(len(wires) == 2, "matching pair")
        if len(seen) < case.wires:
            require(seen.isdisjoint(wires), "matching overlap")
            seen.update(wires)
            continue
        distance = abs(wires[0] - wires[1])
        if 3 <= distance <= 65:
            for _direction in range(2):
                possible |= {v + distance - 1 for v in possible}
    require(type(count) is int and count > 0 and count in possible, "layer swaps")
    return count


def assess_double(
    case: Case, gates: list[Gate], ref: Sites, row: dict[str, Any], data: dict[str, Any]
) -> dict[str, Any]:
    methods = ("fq", *DRIVERS)
    outputs = data["outputs"]
    require(
        row["dtype"] == "complex128"
        and not row["errors"]
        and set(outputs) == set(row["samples"]) == set(methods),
        "double coverage",
    )
    require(row.get("roundoff", False) is False, "strict policy")
    ring = case.family == "qaoa"
    expected = dict(
        swaps=2 * (case.wires - 2) * case.depth if ring else 0,
        adjacent=0 if case.family == "random" else (case.wires - 1) * case.depth,
        cycles=case.wires - 5 if ring and case.cap > 4 else 0,
    )
    if row.get("layer", False) and case.family == "random":
        expected["swaps"] = layer_swaps(case, gates, row["counts"]["swaps"])
    require(row["counts"] == expected, "double routing")
    ideal = dense(case.wires, gates)
    norm = inner(ref, ref).real
    metrics = {
        k: dict(
            metric(case, x, ref, ideal, dtype=torch.complex128),
            strict=fidelity(x, outputs["gesvd"]),
        )
        for k, x in outputs.items()
    }
    valid = [k for k in methods if qualifies(metrics, k, case, capped_norm2=norm)]
    times = {k: latency(row["samples"][k]) for k in methods}
    best = min((d for d in DRIVERS if d in valid), key=times.__getitem__, default=None)
    independent = [
        k
        for k in methods
        if abs(metrics[k]["capped"] - 1) <= FIDELITY_TOL
        and metrics[k]["norm_delta"] <= NORM_TOL
    ]
    return dict(
        case=case.name,
        metrics=metrics,
        independent_pass=independent,
        fq_pass="fq" in independent,
        capped_norm2=norm,
        qualified=valid,
        medians_ms=times,
        best=best,
        speedup=times[best] / times["fq"] if best and "fq" in valid else None,
    )


def summarize_double(rows: list[dict[str, Any]]) -> dict[str, Any]:
    require([r["case"] for r in rows] == [c.name for _, c in PAIRS], "coverage")
    failures = [r["case"] for r in rows if not r["fq_pass"]]
    missing = [r["case"] for r in rows if r["speedup"] is None]
    slower = [r["case"] for r in rows if r["speedup"] is not None and r["speedup"] <= 1]
    gain = None if missing else statistics.geometric_mean(r["speedup"] for r in rows)
    return dict(
        fq_failures=failures,
        unqualified=missing,
        slower=slower,
        wins=len(rows) - len(slower) - len(missing),
        cuq_geomean=gain,
        passed=not failures and gain is not None and gain >= 1.5,
        release_gate_allowed=False,
    )


@torch.no_grad()
def audit(directory: Path, *, double: bool = False) -> dict[str, Any]:
    raw = [
        json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()
    ]
    require(len(raw) == len(PAIRS), "coverage")
    require(all(r.get("roundoff", False) is False for r in raw), "strict policy")
    layer = raw[0].get("layer", False)
    require(
        type(layer) is bool
        and (double or not layer)
        and all(r.get("layer", False) is layer for r in raw),
        "layer policy",
    )
    env = {
        key: raw[0][key]
        for key in (
            "device_token",
            "device_model",
            "host_token",
            "torch_version",
            "cuquantum",
        )
    }
    require(
        all(env.values()) and env["device_model"].startswith("NVIDIA A800"), "device"
    )
    rows = []
    for row, (source, case) in zip(raw, PAIRS, strict=True):
        gates = trial_gates(source)
        digest = gate_digest(gates)
        require(
            all(row[k] == v for k, v in env.items())
            and row["case"] == case.name
            and row["gate_sha256"] == digest,
            "identity",
        )
        blob = (directory / (case.name + ".pt")).read_bytes()
        require(
            hashlib.sha256(blob).hexdigest() == row["snapshot_sha256"], "snapshot hash"
        )
        data = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        require(data["case"] == case.name and data["gate_sha256"] == digest, "snapshot")
        check = assess_double if double else assess
        rows.append(check(case, gates, checked_sites(case, gates), row, data))
    return dict(
        environment=env,
        summary=(summarize_double if double else summarize)(rows),
        rows=rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-pass", action="store_true")
    parser.add_argument("--double", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = audit(args.directory, double=args.double)
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.require_pass and not report["summary"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
