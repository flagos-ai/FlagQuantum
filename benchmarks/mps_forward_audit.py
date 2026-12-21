"""Recompute local forward gates from raw reports without a GPU or cuQuantum."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.mps_forward_parity import (
    DRIVERS,
    FIDELITY_TOL,
    NORM_TOL,
    SUITES,
    gates_for,
    qualifies,
    regression,
    summary,
)


def _positive(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _verify(report: dict[str, Any], name: str) -> dict[str, Any]:
    cases = SUITES[name]
    for key, value in dict(
        schema="mps-forward-parity-v1",
        suite=name,
        fidelity_tolerance=FIDELITY_TOL,
        norm_squared_tolerance=NORM_TOL,
        benchmark_evidence_class="local",
        release_gate_allowed=False,
        scalability_claim_allowed=False,
        distribution_semantics="single_device_fast_path",
    ).items():
        if report.get(key) != value:
            raise ValueError(f"{name} invalid {key}")
    results = report["results"]
    if len(results) != len(cases):
        raise ValueError(f"{name} incomplete")
    rejected = {}
    for case, row in zip(cases, results, strict=True):
        if (
            row["case"] != asdict(case)
            or row.get("error")
            or row["gates"] != len(gates_for(case))
        ):
            raise ValueError(f"{case.name} invalid case or gate count")
        checks = row["metrics"]
        errors = row["errors"]
        if set(checks) & set(errors) or set(checks) | set(errors) != {"fq", *DRIVERS}:
            raise ValueError(f"{case.name} missing or duplicate solver")
        for metrics in checks.values():
            if not _positive(metrics["norm2"]) or any(
                not 0 <= metrics[key] <= 1 + FIDELITY_TOL
                for key in ("reference", "strict")
            ):
                raise ValueError(f"{case.name} invalid metrics")
        eligible = {key for key in checks if qualifies(checks, key, case)}
        samples = row["samples_ms"]
        if (
            not {"fq", "gesvd"} <= eligible
            or set(samples) != eligible
            or sorted(row["qualified"]) != sorted(eligible)
        ):
            raise ValueError(f"{case.name} incorrect solver eligibility")
        if len({len(v) for v in samples.values()}) != 1 or any(
            len(v) < 5 or not all(map(_positive, v)) for v in samples.values()
        ):
            raise ValueError(f"{case.name} invalid timing samples")
        medians = {key: statistics.median(values) for key, values in samples.items()}
        best = min((key for key in DRIVERS if key in eligible), key=medians.__getitem__)
        speedup = medians[best] / medians["fq"]
        if (
            row["median_ms"] != medians
            or row["fastest_cuq"] != best
            or row["speedup"] != speedup
        ):
            raise ValueError(f"{case.name} incorrect ranking or medians")
        rejected[case.name] = {
            k: errors.get(k, "accuracy") for k in DRIVERS if k not in eligible
        }
    verified = summary(results, cases)
    if verified != report["summary"]:
        raise ValueError(f"{name} incorrect summary")
    return dict(
        **verified,
        excluded_drivers=rejected,
        slower_or_equal=[
            case.name
            for case, row in zip(cases, results, strict=True)
            if row["speedup"] <= 1
        ],
    )


def audit(
    current: dict[str, Any], baseline: dict[str, Any], suite: str
) -> dict[str, Any]:
    """Validate both reports independently and apply the existing latency gate."""
    _verify(baseline, suite)
    verified = _verify(current, suite)
    comparison = regression(current, baseline)
    return dict(
        **verified,
        regression=comparison,
        passed=verified["target_met"] and comparison["passed"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("core", "stress"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-baseline", type=Path, required=True)
    parser.add_argument("--long", type=Path)
    parser.add_argument("--long-baseline", type=Path)
    args = vars(parser.parse_args())
    if bool(args["long"]) != bool(args["long_baseline"]):
        parser.error("Supply both --long and --long-baseline")
    result: dict[str, Any] = {}
    for name in SUITES:
        if args[name] is None:
            continue
        try:
            current = json.loads(args[name].read_text(encoding="utf-8"))
            baseline = json.loads(args[name + "_baseline"].read_text(encoding="utf-8"))
            result[name] = audit(current, baseline, name)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as exc:
            result[name] = dict(passed=False, error=str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(entry["passed"] for entry in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
