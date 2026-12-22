"""Audit interleaved complex128 bucket toggles against replayed output hashes.

Both arms run one research engine on one GPU. This isolates the opt-in
change. It cannot certify performance against a released engine.
"""

from __future__ import annotations

import math
from statistics import geometric_mean, median
from typing import Any

from benchmarks.mps_forward_repeats import CASES, LIMIT, _hash, _require

ARCHIVE = "2cff692bb662343170e0a9bda81d3f32ae06f87718f22cac2809239dffb2a0b8"
POLICY = {
    "FQ_MPS_AUTO": "1",
    "FQ_MPS_CYCLE_RANK": "auto",
    "FQ_TRITON_MPS_JACOBI": "1",
    "FQ_TRITON_MPS_JACOBI_DOUBLE": "roundoff",
}


def audit_toggle(
    index: int,
    capture: dict[str, Any],
    replays: tuple[dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    """Use two warmup pairs, then twelve measured pairs in opposite orders."""
    case = CASES[index].name
    _require(
        capture["case"] == case
        and capture["sha"] == ARCHIVE
        and capture["flags"] == POLICY
        and capture["device"] == "NVIDIA A800-SXM4-80GB"
        and capture["torch"] == "2.13.0+cu130",
        "Capture metadata mismatch",
    )
    hashes = []
    for replay in replays:
        fq = replay["errors"][0]
        _require(
            replay["case"] == case
            and replay["fq_passed"] is True
            and fq["k"] == "fq"
            and fq["passed"] is True
            and _hash(fq["h"])
            and 0 <= fq["direct"] <= 1e-11
            and 0 <= fq["physical_error"] <= 1e-11
            and 0 <= fq["norm_error"] <= 1e-10,
            "Unqualified reference",
        )
        hashes.append(fq["h"])
    rows = capture["rows"]
    _require(len(rows) == 28, "Incomplete toggle pairs")
    for pos, row in enumerate(rows):
        j, offset = divmod(pos, 2)
        k = (index + j + offset) % 2
        _require(
            type(row["j"]) is int
            and type(row["k"]) is int
            and (row["j"], row["k"]) == (j, k),
            "Toggle order mismatch",
        )
        _require(row["h"] == hashes[k], "Output differs from reference")
        _require(
            type(row["ms"]) in (float, int)
            and math.isfinite(row["ms"])
            and row["ms"] > 0,
            "Invalid time",
        )
        _require(
            type(row["peak"]) is int
            and type(row["allocated"]) is int
            and row["peak"] >= row["allocated"] > 0,
            "Invalid memory counter",
        )
    groups = [[r for r in rows[4:] if r["k"] == k] for k in range(2)]
    base, batch = [median(r["ms"] for r in group) for group in groups]
    peaks = [max(r["peak"] for r in group) for group in groups]
    extra = [max(r["peak"] - r["allocated"] for r in group) for group in groups]
    return dict(
        case=case,
        base_ms=base,
        batch_ms=batch,
        speedup=base / batch,
        ratio=batch / base,
        within_limit=batch / base <= LIMIT,
        peak_bytes=peaks,
        incremental_peak_bytes=extra,
    )


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    _require([r["case"] for r in results] == [c.name for c in CASES], "Case order")
    return dict(
        cases=results,
        slow_cases=[r["case"] for r in results if r["ratio"] > LIMIT],
        geomean_speedup=geometric_mean(r["speedup"] for r in results),
        release_gate_allowed=False,
    )
