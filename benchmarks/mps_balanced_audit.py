"""Explain capped-reference failures in sharded forward JSON without rerunning CUDA."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from benchmarks.mps_forward_parity import FIDELITY_TOL, NORM_TOL, Case, qualifies


def _number(value: object) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite numeric metric")
    return float(value)


def _pair(a: object, b: object, score: object) -> dict[str, float | bool]:
    left, right, fidelity = _number(a), _number(b), _number(score)
    if min(left, right) <= 0:
        raise ValueError("Expected positive squared norms")
    delta = abs(left - right)
    return dict(
        norm2_delta=delta,
        fidelity=fidelity,
        passed=delta <= NORM_TOL and abs(1 - fidelity) <= FIDELITY_TOL,
    )


def diagnose(row: dict[str, Any]) -> dict[str, Any]:
    """Separate scale and normalized overlap while preserving all source failures."""
    case = Case(**row["case"])
    if case.family != "brickwork" or type(row["passed"]) is not bool:
        raise ValueError("Expected a brickwork result with a boolean verdict")
    actual = _number(row["norm2"])
    capped = _number(row["balanced_reference_norm2"])
    pairs = {
        "sharded_vs_local": _pair(actual, row["local_norm2"], row["fidelity_vs_local"]),
        "sharded_vs_capped": _pair(actual, capped, row["balanced_reference_fidelity"]),
    }
    if _number(row["norm2_delta"]) != pairs["sharded_vs_local"]["norm2_delta"]:
        raise ValueError("Inconsistent local norm difference")
    comparison = row["cuquantum_mps"]
    failures = []
    if comparison is not None:
        if comparison.get("error"):
            failures.append("cuquantum_unavailable")
        else:
            metrics = comparison["metrics"]
            candidate, other = metrics["sharded"], metrics["gesvd"]
            if _number(candidate["norm2"]) != actual or _number(
                candidate["reference"]
            ) != _number(row["fidelity_vs_untruncated"]):
                raise ValueError("Inconsistent sharded state metrics")
            _number(other["reference"])
            pairs["sharded_vs_gesvd"] = _pair(
                actual, other["norm2"], candidate["strict"]
            )
            pairs["gesvd_vs_capped"] = _pair(other["norm2"], capped, other["balanced"])
            if (
                not qualifies(metrics, "sharded", case)
                or comparison["passed"] is not True
            ):
                failures.append("cuquantum_comparison")
    failures.extend(name for name, pair in pairs.items() if not pair["passed"])
    if not row["passed"] and not failures:
        failures.append("other_source_check")
    return dict(
        case=case.name,
        source_passed=row["passed"],
        compared_cuquantum=comparison is not None and "metrics" in comparison,
        pairs=pairs,
        failures=failures,
        passed=row["passed"] and not failures,
        release_gate_allowed=False,
        scalability_claim_allowed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    results = []
    for path in args.reports:
        rows = json.loads(path.read_text())
        if not isinstance(rows, list) or not rows:
            parser.error(f"{path} requires a nonempty sharded report")
        results.extend(diagnose(row) for row in rows)
    print(json.dumps(results, indent=2, allow_nan=False))
    if not all(row["passed"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
