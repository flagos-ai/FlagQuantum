"""Recompute local forward gates from raw reports without a GPU or cuQuantum."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

from benchmarks.mps_forward_parity import (
    FIDELITY_TOL,
    NORM_TOL,
    SUITES,
    TRIALS,
    capped_evidence,
    comparison_drivers,
    cycle_stop,
    gate_digest,
    gates_for,
    qualifies,
    regression,
    requires_unit_fidelity,
    summary,
)


def _positive(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _verify(
    report: dict[str, Any], name: str, *, diagnostic: bool = False
) -> dict[str, Any]:
    cases = TRIALS[name]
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
    inputs = gates_for
    frozen = "input_archive_sha256" in report
    if name == "routing" and (
        not frozen or report["flags"].get("cuq_cycle", "0") != "0"
    ):
        raise ValueError("Routing trials require frozen gates and a fixed comparator")
    if name == "sweep" and (
        not frozen or report["flags"].get("cuq_cycle", "0") != "0"
    ):
        raise ValueError("Dense sweeps require frozen gates and a fixed comparator")
    if name == "precision" and not frozen:
        raise ValueError("Precision pairs require frozen inputs")
    if frozen:
        from benchmarks.mps_frozen_inputs import archive_digest, trial_gates

        if (
            report["input_archive_sha256"] != archive_digest(name)
            or report.get("check_capped") is not True
        ):
            raise ValueError("Invalid frozen input archive or missing capped checks")
        inputs = trial_gates
    spatial = report["flags"].get("FQ_MPS_SPATIAL_ONE_SITE", "0")
    if spatial not in ("0", "1") or (spatial == "1" and not frozen):
        raise ValueError("Spatial one-site runs require frozen capped inputs")
    if diagnostic and not frozen:
        raise ValueError("Diagnostics require frozen capped inputs")
    independent: dict[str, dict[str, bool]] = {}
    rejected = {}
    adjacent = report["flags"].get("FQ_MPS_GROUP_ADJACENT_REPORTS", "0")
    if adjacent not in ("0", "auto") or (
        adjacent == "auto" and report["flags"].get("FQ_MPS_AUTO") != "1"
    ):
        raise ValueError("Invalid automatic adjacent report policy")
    grouping = report["flags"].get("FQ_MPS_GROUP_SWAP_REPORTS", "0")
    if grouping not in ("0", "auto") or (
        grouping == "auto" and report["flags"].get("FQ_MPS_AUTO") != "1"
    ):
        raise ValueError("Invalid automatic SWAP report policy")
    cycle = report["flags"].get("FQ_MPS_CYCLE_RANK", "0")
    if cycle == "auto" and report["flags"].get("FQ_MPS_AUTO") != "1":
        raise ValueError("Automatic cycle rank requires the auto policy")
    profile = report["flags"].get("cuq_cycle", "0")
    if profile not in ("0", "1") or (profile == "1" and (not frozen or cycle == "0")):
        raise ValueError("Invalid cuQuantum cycle comparison")
    cycle_enabled = cycle == "1" or (
        cycle == "auto" and report["device"].startswith("NVIDIA A800")
    )
    if cycle not in ("0", "1", "auto") or (
        cycle != "0" and report.get("check_capped") is not True
    ):
        raise ValueError("Cycle rank requires independent capped evidence")
    for case, row in zip(cases, results, strict=True):
        gates = inputs(case)
        if frozen and row.get("gate_sha256") != gate_digest(gates):
            raise ValueError(f"{case.name} incorrect frozen gate digest")
        if (
            row["case"] != asdict(case)
            or row.get("error")
            or row["gates"] != len(gates)
        ):
            raise ValueError(f"{case.name} invalid case or gate count")
        # For the fixed suite only the capped QAOA cycle needs this
        # reduction. The center and n-6 reverse SWAPs have width > 4.
        validation = row.get("fq_validation", {})
        enabled = spatial == "1"
        buckets = validation.get("spatial_one_buckets", None if enabled else 0)
        packed = validation.get("spatial_one_gates", None if enabled else 0)
        singles = sum(len(w) == 1 for w, _ in gates)
        # Every eligible fixed case starts with a full rotation layer.
        # QFT and GHZ have no long runs of independent single-site gates.
        eligible = enabled and case.family not in ("ghz", "qft", "sweep")
        if (
            type(buckets) is not int
            or type(packed) is not int
            or not 0 <= 2 * buckets <= packed <= min(singles, 128 * buckets)
            or (eligible and packed < case.wires)
            or (not eligible and packed != 0)
        ):
            raise ValueError(f"{case.name} invalid spatial one-site counts")
        active = (
            cycle_enabled
            and case.family == "qaoa"
            and 4 < case.cap < 2 ** (case.wires // 2)
        )
        expected = case.wires - 5 if active else 0
        pairs = validation.get("grouped_adjacent", 0 if adjacent == "0" else None)
        if (
            type(pairs) is not int
            or pairs < 0
            or pairs in (1, 2)
            or pairs > sum(len(w) == 2 and w[1] == w[0] + 1 for w, _ in gates)
            or (
                pairs
                and (
                    adjacent == "0"
                    or case.cap not in range(2, 9)
                    or not report["device"].startswith("NVIDIA A800")
                )
            )
        ):
            raise ValueError(f"{case.name} invalid grouped adjacent count")
        saved = validation.get("saved_swaps", None if name == "routing" else 0)
        if type(saved) is not int or saved < 0:
            raise ValueError(f"{case.name} invalid saved SWAP count")
        if saved:
            original = sum(2 * (abs(w[0] - w[1]) - 1) for w, _ in gates if len(w) == 2)
            actual = validation.get("swaps")
            if (
                report["flags"].get("FQ_MPS_AUTO") != "1"
                or not report["device"].startswith("NVIDIA A800")
                or not 8 <= case.wires <= 12
                or case.cap < 1 << (case.wires // 2)
                or type(actual) is not int
                or actual < 0
                or saved < 8
                or 5 * saved < original
                or actual + saved != original
                or actual % 2
                or pairs
            ):
                raise ValueError(f"{case.name} invalid exact routing account")
        grouped = validation.get("grouped_swaps", 0 if grouping == "0" else None)
        if (
            type(grouped) is not int
            or grouped < 0
            or grouped == 1
            or grouped > validation.get("swaps", 0)
            or (
                grouped
                and (
                    grouping == "0"
                    or case.cap not in range(2, 9)
                    or not report["device"].startswith("NVIDIA A800")
                )
            )
        ):
            raise ValueError(f"{case.name} invalid grouped SWAP count")
        splits = validation.get("cycle_splits", None if cycle != "0" else 0)
        if type(splits) is not int or splits != expected:
            raise ValueError(f"{case.name} incorrect cycle rank count")
        stop = cycle_stop(case, gates) if profile == "1" else None
        anchor = "cycle_gesvd" if stop is not None else "gesvd"
        if profile == "1":
            if (
                row.get("accuracy_anchor") != anchor
                or "cuq_cycle_stop" not in row
                or type(row["cuq_cycle_stop"]) is not type(stop)
                or row["cuq_cycle_stop"] != stop
            ):
                raise ValueError("Incorrect cycle comparison boundary or anchor")
        elif "accuracy_anchor" in row or "cuq_cycle_stop" in row:
            raise ValueError("Unexpected cycle comparison metadata")
        drivers = comparison_drivers(stop)
        checks = row["metrics"]
        errors = row["errors"]
        if set(checks) & set(errors) or set(checks) | set(errors) != {"fq", *drivers}:
            raise ValueError(f"{case.name} missing or duplicate solver")
        for metrics in checks.values():
            if not _positive(metrics["norm2"]) or any(
                not 0 <= metrics[key] <= 1 + FIDELITY_TOL
                for key in ("reference", "strict")
            ):
                raise ValueError(f"{case.name} invalid metrics")
        capped_norm = capped_evidence(report, row)
        if diagnostic:
            if capped_norm is None:
                raise ValueError("Missing capped reference")
            independent[case.name] = {
                method: (
                    method in checks
                    and abs(checks[method]["capped"] - 1) <= FIDELITY_TOL
                    and abs(checks[method]["norm2"] - capped_norm) <= NORM_TOL
                    and (
                        not requires_unit_fidelity(case)
                        or (
                            abs(checks[method]["norm2"] - 1) <= NORM_TOL
                            and abs(checks[method]["reference"] - 1) <= FIDELITY_TOL
                        )
                    )
                )
                for method in ("fq", *drivers)
            }
        eligible = {
            key
            for key in checks
            if qualifies(checks, key, case, capped_norm2=capped_norm, anchor=anchor)
        }
        samples = row["samples_ms"]
        if (
            (not diagnostic and not {"fq", anchor} <= eligible)
            or set(samples) != eligible
            or sorted(row["qualified"]) != sorted(eligible)
        ):
            raise ValueError(f"{case.name} incorrect solver eligibility")
        if len({len(v) for v in samples.values()}) > 1 or any(
            len(v) < 5 or not all(map(_positive, v)) for v in samples.values()
        ):
            raise ValueError(f"{case.name} invalid timing samples")
        medians = {key: statistics.median(values) for key, values in samples.items()}
        best = min(
            (key for key in drivers if key in eligible),
            key=medians.__getitem__,
            default=None,
        )
        speedup = medians[best] / medians["fq"] if best and "fq" in medians else None
        if (
            row["median_ms"] != medians
            or row["fastest_cuq"] != best
            or row["speedup"] != speedup
        ):
            raise ValueError(f"{case.name} incorrect ranking or medians")
        rejected[case.name] = {
            k: errors.get(k, "accuracy") for k in drivers if k not in eligible
        }
    verified = summary(results, cases)
    if verified != report["summary"]:
        raise ValueError(f"{name} incorrect summary")
    if diagnostic:
        return dict(
            **verified,
            independent_accuracy=independent,
            unavailable=[
                case.name
                for case, row in zip(cases, results, strict=True)
                if row["speedup"] is None
            ],
            comparison_errors={
                case.name: row["errors"]
                for case, row in zip(cases, results, strict=True)
                if row["errors"]
            },
            excluded_drivers=rejected,
            release_gate_allowed=False,
            scalability_claim_allowed=False,
        )
    return dict(
        **verified,
        excluded_drivers=rejected,
        slower_or_equal=[
            case.name
            for case, row in zip(cases, results, strict=True)
            if row["speedup"] <= 1
        ],
    )


def diagnose(report: dict[str, Any]) -> dict[str, Any]:
    """Separate independent accuracy from paired eligibility without imputing times."""
    return _verify(report, report["suite"], diagnostic=True)


def diagnose_cohort(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score one frozen cohort without manufacturing a regression baseline."""
    if set(reports) != set(SUITES):
        raise ValueError("Expected core, stress and long reports")
    reference = reports["core"]
    token = reference.get("device_token")
    if not isinstance(token, str) or not re.fullmatch("[a-f0-9]{64}", token):
        raise ValueError("Missing or invalid physical GPU token")
    details = {}
    rows = []
    cases = []
    counts = set()
    for name, suite in SUITES.items():
        report = reports[name]
        for field in (
            "device_token",
            "device",
            "torch_version",
            "cuquantum_version",
            "flags",
        ):
            value = reference.get(field)
            valid = (
                isinstance(value, dict)
                if field == "flags"
                else isinstance(value, str) and bool(value)
            )
            if not valid or report.get(field) != value:
                raise ValueError(f"Missing or inconsistent cohort {field}")
        details[name] = _verify(report, name, diagnostic=True)
        rows.extend(report["results"])
        cases.extend(suite)
        counts.update(
            len(group)
            for row in report["results"]
            for group in row["samples_ms"].values()
        )
    if len(counts) > 1:
        raise ValueError("Mixed timing sample counts")
    total = summary(rows, tuple(cases))
    speeds = [row["speedup"] for row in rows if row["speedup"] is not None]
    return dict(
        **total,
        cases=len(cases),
        repeats=next(iter(counts), None),
        geomean_without_fastest=statistics.geometric_mean(sorted(speeds)[:-1])
        if total["complete"]
        else None,
        faster_cases=sum(speed > 1 for speed in speeds),
        profile="cycle" if reference["flags"].get("cuq_cycle") == "1" else "fixed",
        suites=details,
        regression_verified=False,
        release_gate_allowed=False,
        scalability_claim_allowed=False,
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


def audit_suite_set(
    pairs: dict[str, tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Validate a complete same-device cohort before pooling any timings."""
    if set(pairs) not in ({"core", "stress"}, set(SUITES)):
        raise ValueError("Expected core and stress with optional long")
    reference = pairs["core"][0]
    if not reference.get("device_token"):
        raise ValueError("Missing device_token for combined evidence")
    counts = set()
    speeds = {}
    changes = {}
    verified = {}
    for name, (current, baseline) in pairs.items():
        for report in (current, baseline):
            if report.get("input_archive_sha256") != reference.get(
                "input_archive_sha256"
            ):
                raise ValueError("Inconsistent combined input archive")
            if report.get("check_capped", False) is not reference.get(
                "check_capped", False
            ):
                raise ValueError("Inconsistent combined capped reference")
            for key in (
                "device_token",
                "device",
                "flags",
                "torch_version",
                "cuquantum_version",
            ):
                if report.get(key) != reference[key]:
                    raise ValueError(f"Inconsistent combined {key}")
        checked = audit(current, baseline, name)
        verified[name] = checked["passed"]
        changes.update(checked["regression"]["latency_ratio"])
        for case, row, old in zip(
            SUITES[name], current["results"], baseline["results"], strict=True
        ):
            counts.update((len(row["samples_ms"]["fq"]), len(old["samples_ms"]["fq"])))
            speeds[case.name] = row["speedup"]
    if len(counts) != 1:
        raise ValueError("Inconsistent combined repeat counts")
    best = max(speeds, key=speeds.__getitem__)
    worst = min(speeds, key=speeds.__getitem__)
    slowest_change = max(changes, key=changes.__getitem__)
    mean = statistics.geometric_mean(speeds.values())
    return dict(
        passed=all(verified.values()) and mean >= 1.5,
        cases=len(speeds),
        repeats=counts.pop(),
        geomean=mean,
        fastest_case=best,
        geomean_without_fastest=statistics.geometric_mean(
            v for k, v in speeds.items() if k != best
        ),
        minimum_speedup=speeds[worst],
        slowest_case=worst,
        worst_regression_case=slowest_change,
        max_latency_ratio=changes[slowest_change],
        same_device_verified=True,
        release_gate_allowed=False,
        scalability_claim_allowed=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--precision",
        type=Path,
        help="Audit a standalone frozen precision-pair report.",
    )
    for name in ("core", "stress"):
        parser.add_argument("--" + name, type=Path)
        parser.add_argument("--" + name + "-baseline", type=Path)
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Also audit the pooled same-device cohort and sensitivity to the largest speedup.",
    )
    parser.add_argument("--long", type=Path)
    parser.add_argument("--long-baseline", type=Path)
    parser.add_argument(
        "--diagnose",
        type=Path,
        help="Explain a frozen suite including unavailable comparisons.",
    )
    parser.add_argument(
        "--cohort",
        action="store_true",
        help="Score one complete frozen cohort without historical regression credit.",
    )
    args = vars(parser.parse_args())
    if args.pop("cohort"):
        if not all(args[name] for name in SUITES) or any(
            value for key, value in args.items() if key not in SUITES
        ):
            parser.error("--cohort requires only --core, --stress and --long")
        cohort = diagnose_cohort(
            {
                name: json.loads(args[name].read_text(encoding="utf-8"))
                for name in SUITES
            }
        )
        print(json.dumps(cohort, indent=2, allow_nan=False))
        if not cohort["target_met"]:
            raise SystemExit(1)
        return
    source = args.pop("diagnose")
    if source:
        if any(args.values()):
            parser.error("--diagnose is a standalone audit")
        diagnostic = diagnose(json.loads(source.read_text(encoding="utf-8")))
        print(json.dumps(diagnostic, indent=2, allow_nan=False))
        if not diagnostic["target_met"]:
            raise SystemExit(1)
        return
    precision = args.pop("precision")
    if precision:
        if any(args.values()):
            parser.error("--precision is a standalone audit")
        verified = _verify(
            json.loads(precision.read_text(encoding="utf-8")), "precision"
        )
        print(json.dumps(verified, indent=2, allow_nan=False))
        if not verified["target_met"]:
            raise SystemExit(1)
        return
    if not all(
        args[key] for key in ("core", "core_baseline", "stress", "stress_baseline")
    ):
        parser.error("Supply core and stress reports and both baselines")
    if bool(args["long"]) != bool(args["long_baseline"]):
        parser.error("Supply both --long and --long-baseline")
    result: dict[str, Any] = {}
    pairs = {}
    for name in SUITES:
        if args[name] is None:
            continue
        try:
            current = json.loads(args[name].read_text(encoding="utf-8"))
            baseline = json.loads(args[name + "_baseline"].read_text(encoding="utf-8"))
            result[name] = audit(current, baseline, name)
            pairs[name] = (current, baseline)
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OverflowError,
        ) as exc:
            result[name] = dict(passed=False, error=str(exc))
    if args["combined"]:
        try:
            if len(pairs) != len(result):
                raise ValueError("Incomplete combined evidence")
            result["combined"] = audit_suite_set(pairs)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            result["combined"] = dict(passed=False, error=str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(entry["passed"] for entry in result.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
