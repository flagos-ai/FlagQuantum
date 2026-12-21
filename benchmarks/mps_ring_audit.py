"""Rebuild independent QAOA references and audit all three protocols separately."""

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
    Sites,
    dense,
    fidelity,
    flatten,
    gate_digest,
    inner,
    qualifies,
)
from benchmarks.mps_ring_trial import (
    ABSOLUTE,
    CASES,
    METHODS,
    PROTOCOLS,
    REPEATS,
    gates_for_ring,
    rotation,
)


def require(value: bool, field: str) -> None:
    if not value:
        raise ValueError(f"Invalid QAOA trial {field}")


def timings(row: dict[str, Any], index: int) -> dict[str, float]:
    require(
        not row["errors"] and set(row["samples"]) == set(METHODS),
        "missing method or execution error",
    )
    require(
        row["order"] == [list(rotation(index, t)) for t in range(REPEATS + 1)],
        "rotation",
    )
    medians = {}
    for method, times in row["samples"].items():
        require(
            len(times) == REPEATS
            and all(type(ms) in (float, int) and 0 < ms < math.inf for ms in times),
            "samples",
        )
        medians[method] = statistics.median(times)
    return medians


def metric(
    case: Case,
    sites: Sites,
    ref: Sites,
    ideal: torch.Tensor | Sites,
    *,
    dtype: torch.dtype = torch.complex64,
) -> dict[str, float]:
    left = 1
    require(len(sites) == case.wires, "length")
    for x in sites:
        require(
            x.dtype == dtype
            and x.layout == torch.strided
            and x.ndim == 3
            and tuple(x.shape[:2]) == (left, 2)
            and 0 < x.size(2) <= case.cap
            and bool(torch.isfinite(x).all()),
            "site",
        )
        left = x.size(2)
    require(left == 1, "boundary")
    norm = inner(sites, sites).real
    target = inner(ref, ref).real
    require(0 < norm < math.inf, "norm")
    value = fidelity(sites, ref)
    if isinstance(ideal, list):
        score = fidelity(sites, ideal)
    else:
        score = float(
            torch.vdot(flatten(sites), ideal).abs().square()
            / (norm * torch.vdot(ideal, ideal).real)
        )
    require(all(0 <= f <= 1 + 1e-8 for f in (value, score)), "overlap")
    return dict(
        norm2=norm, capped=value, reference=score, norm_delta=abs(norm - target)
    )


def score(
    case: Case,
    outputs: dict[str, Sites],
    medians: dict[str, float],
    ref: Sites,
    ideal: torch.Tensor,
) -> dict[str, Any]:
    require(set(outputs) == set(METHODS), "methods")
    metrics = {key: metric(case, sites, ref, ideal) for key, sites in outputs.items()}
    norm = inner(ref, ref).real
    comparisons = {}
    for profile in PROTOCOLS:
        names = {driver: profile + "_" + driver for driver in DRIVERS}
        names["fq"] = "fq"
        base = outputs[names["gesvd"]]
        checks = {
            d: dict(metrics[m], strict=fidelity(outputs[m], base))
            for d, m in names.items()
        }
        eligible = [d for d in names if qualifies(checks, d, case, capped_norm2=norm)]
        best = min(
            (d for d in eligible if d != "fq"),
            key=lambda d: medians[names[d]],
            default=None,
        )
        ratio = (
            medians[names[best]] / medians["fq"] if best and "fq" in eligible else None
        )
        comparisons[profile] = dict(
            best=best,
            speedup=ratio,
            qualified=eligible,
            strict={d: c["strict"] for d, c in checks.items()},
        )
    passed = [
        k
        for k, v in metrics.items()
        if abs(v["capped"] - 1) <= FIDELITY_TOL and v["norm_delta"] <= NORM_TOL
    ]
    return dict(
        case=case.name,
        capped_norm2=norm,
        medians_ms=medians,
        metrics=metrics,
        independent_pass=passed,
        comparisons=comparisons,
    )


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    require([r["case"] for r in results] == [c.name for c in CASES[1:]], "paired cases")
    summary = {}
    for profile in PROTOCOLS:
        ratios = [r["comparisons"][profile]["speedup"] for r in results]
        valid = [v for v in ratios if v is not None]
        summary[profile] = dict(
            qualified=len(valid),
            wins=sum(v > 1 for v in valid),
            geomean=(
                statistics.geometric_mean(valid) if len(valid) == len(results) else None
            ),
        )
    counts = {k: sum(k in r["independent_pass"] for r in results) for k in METHODS}
    return dict(protocols=summary, independent=counts)


@torch.no_grad()
def audit(directory: Path) -> dict[str, Any]:
    rows = [
        json.loads(line) for line in (directory / "rows.jsonl").read_text().splitlines()
    ]
    require(len(rows) == len(CASES), "coverage")
    env = {
        k: rows[0][k]
        for k in (
            "device_token",
            "host_token",
            "torch_version",
            "device_model",
            "cuquantum",
        )
    }
    require(all(env.values()), "device")
    results = []
    for i, (case, row) in enumerate(zip(CASES, rows, strict=True)):
        gates = gates_for_ring(case)
        digest = gate_digest(gates)
        require(
            all(row[k] == v for k, v in env.items())
            and row["case"] == case.name
            and row["gate_sha256"] == digest
            and row["abs_cutoff"] == ABSOLUTE
            and row["cycle_stop"] == 2 * case.wires,
            "protocol",
        )
        medians = timings(row, i)
        raw = (directory / (case.name + ".pt")).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == row["snapshot_sha256"], "snapshot hash"
        )
        data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        require(data["gate_sha256"] == digest, "snapshot gates")
        ref = checked_sites(case, gates)
        results.append(
            score(case, data["outputs"], medians, ref, dense(case.wires, gates))
        )
    return dict(
        environment=env,
        control=results[0],
        summary=aggregate(results[1:]),
        cases=results[1:],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
