#!/usr/bin/env python3
"""Aggregate fixed-workload MPS strong-scaling artifacts without overclaiming.

The report compares every measured world size with world size one, applies the
manifest's strong-scaling efficiency targets, and keeps independent accuracy,
single-card cuQuantum, regression, and weak-scaling requirements as explicit
unmet or unmeasured gates. A development report never grants a release claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from benchmarks.mps_forward_scaling_core import (
    load_manifest,
    primary_case,
)
from benchmarks.mps_forward_strong_scaling import (
    DEFAULT_MANIFEST,
    add_switch_argument,
    validate_payload,
)

SCHEMA = "flagquantum.mps_forward_strong_scaling.report.v1"


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"artifact contains non-finite JSON constant: {token}")


def _read_json_strict(path: Path) -> tuple[Any, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    value = json.loads(raw.decode("utf-8"), parse_constant=_reject_nonfinite)
    return value, digest


def _uniform(values: list[Any], *, label: str) -> Any:
    unique = {json.dumps(value, sort_keys=True) for value in values}
    if len(unique) != 1:
        raise ValueError(f"{label} must be uniform across measured ranks")
    return values[0]


def _hardware_summary(
    artifacts: list[dict[str, Any]],
) -> dict[str, Any]:
    rows = [row for artifact in artifacts for row in artifact["rank_records"]]
    accelerators = _uniform(
        [
            {
                "device_name": str(row["device_name"]),
                "device_capability": str(row["device_capability"]),
                "device_total_memory_bytes": int(row["device_total_memory_bytes"]),
            }
            for row in rows
        ],
        label="accelerator hardware",
    )
    runtime = {
        "primary_svd_driver": _uniform(
            [row["runtime"]["svd_driver"] for row in rows], label="primary SVD driver"
        ),
        "torch_version": _uniform(
            [str(row["runtime"]["torch_version"]) for row in rows],
            label="torch version",
        ),
        "torch_cuda_version": _uniform(
            [str(row["runtime"]["torch_cuda_version"]) for row in rows],
            label="torch CUDA version",
        ),
        "python_version": _uniform(
            [str(row["runtime"]["python_version"]) for row in rows],
            label="Python version",
        ),
    }
    platforms = sorted({str(row["runtime"]["platform"]) for row in rows})
    return {
        "accelerator": accelerators,
        "runtime": runtime,
        "platforms": platforms,
        "measured_ranks_max": max(
            int(artifact["world_size"]) for artifact in artifacts
        ),
    }


def _strong_target_assessment(
    *,
    target_world: int,
    threshold: float,
    results_by_world: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    result = results_by_world.get(target_world)
    if result is None:
        return {
            "world_size": target_world,
            "threshold": threshold,
            "measured_efficiency": None,
            "passed": False,
            "status": "not_measured",
            "blocker": f"strong_scaling_world_{target_world}_not_measured",
        }
    measured = float(result["strong_scaling_efficiency"])
    passed = math.isfinite(measured) and measured >= threshold
    return {
        "world_size": target_world,
        "threshold": threshold,
        "measured_efficiency": measured,
        "passed": passed,
        "status": "passed" if passed else "failed",
        "blocker": (
            None
            if passed
            else f"strong_scaling_efficiency_below_target_world_{target_world}"
        ),
    }


def _weak_target_assessment(
    *,
    target_world: int,
    threshold: float,
) -> dict[str, Any]:
    return {
        "world_size": target_world,
        "threshold": threshold,
        "measured_efficiency": None,
        "passed": False,
        "status": "not_measured",
        "blocker": f"weak_scaling_world_{target_world}_not_measured",
    }


def _single_card_cuquantum_report(
    *,
    artifact_path: Path | None,
    source_commit: str,
    target_geomean_speedup: float,
) -> dict[str, Any]:
    """Validate an optional fixed-suite single-device cuQuantum comparison."""

    if artifact_path is None:
        return {
            "status": "not_measured",
            "passed": False,
            "target_geomean_speedup": target_geomean_speedup,
            "observed_geomean_speedup": None,
            "blocker": "single_card_cuquantum_comparison_not_integrated",
            "required_input": (
                "a fixed public single-card FlagQuantum-versus-cuQuantum MPS "
                "forward comparison artifact"
            ),
        }

    path = Path(artifact_path)
    raw, digest = _read_json_strict(path)
    if not isinstance(raw, dict):
        raise ValueError(f"cuQuantum artifact {artifact_path} must be a JSON object")
    if raw.get("schema_version") != "flagquantum.mps_cuquantum_forward.report.v1":
        raise ValueError("cuQuantum artifact has an unexpected schema")
    if raw.get("source_revision") != source_commit:
        raise ValueError(
            "cuQuantum artifact source revision does not match the report source commit"
        )
    if (
        raw.get("world_size") != 1
        or raw.get("local_world_size") != 1
        or raw.get("node_count") != 1
        or raw.get("distribution_semantics") != "single_device_fast_path"
        or raw.get("communication_bytes") != 0
    ):
        raise ValueError("cuQuantum artifact is not a single-device comparison")
    if raw.get("scalability_claim_allowed") is not False:
        raise ValueError("cuQuantum artifact must reject scalability claims")

    summary = raw.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("cuQuantum artifact is missing its summary")
    results = raw.get("results")
    if not isinstance(results, list) or not results:
        raise ValueError("cuQuantum artifact is missing per-case results")
    iterations = raw.get("iterations")
    if type(iterations) is not int or iterations < 31:
        raise ValueError("cuQuantum artifact has insufficient timing iterations")
    if summary.get("cases_total") != len(results):
        raise ValueError("cuQuantum artifact case count is inconsistent")

    passed_cases = 0
    ratios: list[float] = []
    fastest_counts: dict[str, int] = {}
    for row in results:
        if not isinstance(row, dict):
            raise ValueError("cuQuantum artifact contains an invalid case row")
        name = row.get("name")
        if row.get("accuracy_passed") is True:
            passed_cases += 1
        if row.get("accuracy_passed") is not True:
            raise ValueError(f"cuQuantum artifact case {name} failed accuracy")
        if row.get("timing_complete") is not True:
            raise ValueError(f"cuQuantum artifact case {name} has incomplete timing")
        fastest = row.get("fastest_qualified_cuquantum")
        qualified = row.get("qualified_cuquantum_drivers")
        if (
            not isinstance(fastest, str)
            or not isinstance(qualified, list)
            or fastest not in qualified
        ):
            raise ValueError(f"cuQuantum artifact case {name} has invalid drivers")
        fastest_counts[fastest] = fastest_counts.get(fastest, 0) + 1

        samples = row.get("samples_ms")
        medians = row.get("median_ms")
        if not isinstance(samples, dict) or not isinstance(medians, dict):
            raise ValueError(f"cuQuantum artifact case {name} is missing timings")
        for engine, values in samples.items():
            if (
                not isinstance(values, list)
                or len(values) != iterations
                or any(
                    type(value) not in (int, float)
                    or not math.isfinite(float(value))
                    or float(value) <= 0.0
                    for value in values
                )
            ):
                raise ValueError(
                    f"cuQuantum artifact case {name} has invalid {engine} samples"
                )
            recorded = medians.get(engine)
            if type(recorded) not in (int, float) or not math.isclose(
                statistics.median(values),
                float(recorded),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"cuQuantum artifact case {name} has an inconsistent "
                    f"{engine} median"
                )
        fastest_median = medians.get(f"cuquantum.{fastest}")
        flagquantum_median = medians.get("flagquantum")
        if (
            type(fastest_median) not in (int, float)
            or type(flagquantum_median) not in (int, float)
            or float(flagquantum_median) <= 0.0
        ):
            raise ValueError(f"cuQuantum artifact case {name} is missing medians")
        ratio = row.get("speedup_vs_fastest_qualified_cuquantum")
        expected_ratio = float(fastest_median) / float(flagquantum_median)
        if (
            type(ratio) not in (int, float)
            or not math.isfinite(float(ratio))
            or not math.isclose(
                float(ratio), expected_ratio, rel_tol=1e-12, abs_tol=1e-12
            )
        ):
            raise ValueError(
                f"cuQuantum artifact case {name} has an inconsistent speedup"
            )
        ratios.append(float(ratio))

    geomean = statistics.geometric_mean(ratios)
    minimum = min(ratios)
    if summary.get("cases_accuracy_passed") != passed_cases:
        raise ValueError("cuQuantum artifact accuracy count is inconsistent")
    if summary.get("accuracy_passed") is not True:
        raise ValueError("cuQuantum artifact accuracy did not pass")
    if (
        summary.get("timing_complete") is not True
        or summary.get("certified_set_complete") is not True
    ):
        raise ValueError("cuQuantum artifact is not a complete certified timing set")
    for key in (
        "arbitrary_circuit_claim_allowed",
        "scalability_claim_allowed",
        "release_gate_allowed",
    ):
        if summary.get(key) is not False:
            raise ValueError(f"cuQuantum artifact {key} must be false")
    summary_geomean = summary.get("cuquantum_geomean_speedup")
    summary_minimum = summary.get("cuquantum_minimum_speedup")
    if type(summary_geomean) not in (int, float) or not math.isclose(
        geomean, float(summary_geomean), rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValueError("cuQuantum artifact geomean speedup is inconsistent")
    if type(summary_minimum) not in (int, float) or not math.isclose(
        minimum, float(summary_minimum), rel_tol=1e-12, abs_tol=1e-12
    ):
        raise ValueError("cuQuantum artifact minimum speedup is inconsistent")
    if summary.get("single_node_target") != target_geomean_speedup:
        raise ValueError(
            "cuQuantum artifact target differs from the strong-scaling manifest"
        )
    passed = geomean >= target_geomean_speedup
    if summary.get("single_node_target_met") is not passed:
        raise ValueError("cuQuantum artifact target assessment is inconsistent")

    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "target_geomean_speedup": target_geomean_speedup,
        "observed_geomean_speedup": geomean,
        "observed_minimum_speedup": minimum,
        "cases_total": len(results),
        "cases_accuracy_passed": passed_cases,
        "timing_complete": True,
        "certified_set_complete": True,
        "source_revision": source_commit,
        "cuquantum_version": str(raw.get("cuquantum_version")),
        "fastest_qualified_driver_counts": fastest_counts,
        "claim_scope": str(summary.get("claim_scope")),
        "artifact": {"path": str(path), "sha256": digest},
        "blocker": None if passed else "single_card_cuquantum_target_not_met",
    }


def build_report(
    *,
    manifest_path: Path,
    artifact_paths: list[Path],
    source_commit: str,
    cuquantum_artifact_path: Path | None = None,
    switch_profile: str = "pinned",
) -> dict[str, Any]:
    """Load, validate, and aggregate one non-release strong-scaling report."""

    if not artifact_paths:
        raise ValueError("at least one scaling artifact is required")
    if not source_commit:
        raise ValueError("source commit must be non-empty")
    manifest, manifest_digest = load_manifest(manifest_path)

    artifacts_by_world: dict[int, dict[str, Any]] = {}
    artifact_index: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for raw_path in artifact_paths:
        path = Path(raw_path).resolve()
        if path in seen_paths:
            raise ValueError(f"duplicate artifact path: {raw_path}")
        seen_paths.add(path)
        raw, artifact_digest = _read_json_strict(path)
        if not isinstance(raw, dict):
            raise ValueError(f"artifact {raw_path} must be a JSON object")
        blockers = list(validate_payload(raw, manifest, switch_profile=switch_profile))
        if raw.get("validation_blockers") not in (None, []):
            for blocker in raw["validation_blockers"]:
                if blocker not in blockers:
                    blockers.append(str(blocker))
        if blockers:
            raise ValueError(
                f"artifact {raw_path} failed validation: {', '.join(blockers)}"
            )
        world = int(raw["world_size"])
        if world in artifacts_by_world:
            raise ValueError(f"duplicate world size {world} in artifacts")
        artifacts_by_world[world] = raw
        artifact_index.append(
            {
                "path": str(raw_path),
                "sha256": artifact_digest,
                "world_size": world,
                "node_count": int(raw["node_count"]),
                "local_world_size": int(raw["local_world_size"]),
                "transport_mode": str(raw["transport_mode"]),
                "manifest_sha256": str(raw["manifest"]["sha256"]),
            }
        )

    if 1 not in artifacts_by_world:
        raise ValueError("a world_size=1 artifact is required as the scaling baseline")
    transport_modes_by_world = {
        world: str(artifacts_by_world[world]["transport_mode"])
        for world in sorted(artifacts_by_world)
    }
    unique_transport_modes = set(transport_modes_by_world.values())
    transport_mode = (
        next(iter(unique_transport_modes))
        if len(unique_transport_modes) == 1
        else "mixed"
    )

    ordered_world_sizes = sorted(artifacts_by_world)
    ordered_artifacts = [artifacts_by_world[world] for world in ordered_world_sizes]
    hardware = _hardware_summary(ordered_artifacts)
    baseline = artifacts_by_world[1]
    baseline_median = float(baseline["timing"]["median_seconds"])

    results_by_world: dict[int, dict[str, Any]] = {}
    for world in ordered_world_sizes:
        artifact = artifacts_by_world[world]
        median = float(artifact["timing"]["median_seconds"])
        if not math.isfinite(median) or median <= 0.0:
            raise ValueError(f"world {world} has an invalid median timing")
        speedup = baseline_median / median
        efficiency = speedup / float(world)
        if not math.isfinite(speedup) or not math.isfinite(efficiency):
            raise ValueError(f"world {world} produced non-finite scaling metrics")
        result = {
            "world_size": world,
            "node_count": int(artifact["node_count"]),
            "local_world_size": int(artifact["local_world_size"]),
            "transport_mode": str(artifact["transport_mode"]),
            "median_seconds": median,
            "speedup_over_world_1": speedup,
            "strong_scaling_efficiency": efficiency,
            "timing_coefficient_of_variation": float(
                artifact["timing"]["coefficient_of_variation"]
            ),
            "rank_imbalance_ratio": float(artifact["rank_imbalance"]["ratio"]),
            "maximum_peak_allocated_bytes": int(
                artifact["memory"]["maximum_peak_allocated_bytes"]
            ),
            "maximum_rank_communication_bytes": int(
                artifact["communication"]["maximum_rank_communication_bytes"]
            ),
            "communication_fraction": float(
                artifact["communication"]["fraction"]
                if "fraction" in artifact["communication"]
                else artifact["communication"]["communication_fraction"]
            ),
            "correctness_passed": bool(artifact["correctness"]["passed"]),
            "validation_passed": not artifact["validation_blockers"],
        }
        results_by_world[world] = result

    strong_targets = []
    for world_key, threshold in sorted(
        manifest["targets"]["strong_scaling_efficiency"].items(),
        key=lambda item: int(item[0]),
    ):
        strong_targets.append(
            _strong_target_assessment(
                target_world=int(world_key),
                threshold=float(threshold),
                results_by_world=results_by_world,
            )
        )
    weak_targets = [
        _weak_target_assessment(
            target_world=int(world_key),
            threshold=float(threshold),
        )
        for world_key, threshold in sorted(
            manifest["targets"]["weak_scaling_efficiency"].items(),
            key=lambda item: int(item[0]),
        )
    ]

    measured_worlds = set(ordered_world_sizes)
    manifest_worlds = [int(value) for value in manifest["world_sizes"]]
    missing_worlds = [
        world for world in manifest_worlds if world not in measured_worlds
    ]

    single_card_cuquantum = _single_card_cuquantum_report(
        artifact_path=cuquantum_artifact_path,
        source_commit=source_commit,
        target_geomean_speedup=float(
            manifest["targets"]["single_card_cuquantum_geomean_speedup"]
        ),
    )

    blockers: list[str] = ["development_artifact_not_release_certificate"]
    if single_card_cuquantum["blocker"]:
        blockers.append(str(single_card_cuquantum["blocker"]))
    blockers.append("certified_regression_baseline_not_integrated")
    for world in missing_worlds:
        blockers.append(f"manifest_world_size_{world}_not_measured")
    for target in strong_targets:
        blocker = target["blocker"]
        if blocker and blocker not in blockers:
            blockers.append(blocker)
    for target in weak_targets:
        blocker = target["blocker"]
        if blocker and blocker not in blockers:
            blockers.append(blocker)
    if hardware["measured_ranks_max"] < 64:
        blockers.append("weak_scaling_64_rank_measurement_not_observed")

    certified_regression = {
        "status": "not_measured",
        "passed": False,
        "maximum_regression_fraction": float(
            manifest["targets"]["certified_regression_fraction"]
        ),
        "observed_worst_regression_fraction": None,
        "blocker": "certified_regression_baseline_not_integrated",
        "required_input": (
            "per-case certified MPS forward baseline timings across the "
            "accepted public workload set"
        ),
    }

    primary = primary_case(manifest)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA,
        "switch_profile": switch_profile,
        "mps_switches": _uniform(
            [a["environment"]["mps_switches"] for a in ordered_artifacts],
            label="MPS switches",
        ),
        "benchmark": "mps_forward_strong_scaling",
        "artifact_class": "derived_development_report",
        "benchmark_evidence_class": "non_release_smoke",
        "claim_evidence_type": "development_strong_scaling",
        "non_release_evidence": True,
        "source_commit": source_commit,
        "scalability_claim_allowed": False,
        "release_gate_allowed": False,
        "distribution_semantics": "sharded_across_ranks",
        "transport_mode": transport_mode,
        "transport_modes_by_world": transport_modes_by_world,
        "manifest": {
            "path": str(manifest_path),
            "schema_version": manifest["schema_version"],
            "sha256": manifest_digest,
            "dtype": manifest["dtype"],
            "cutoff": manifest["cutoff"],
            "rebalance_threshold": manifest["rebalance_threshold"],
            "declared_world_sizes": manifest_worlds,
            "targets": manifest["targets"],
        },
        "workload": {
            "name": primary.name,
            "family": primary.family,
            "wires": primary.wires,
            "depth": primary.depth,
            "cap": primary.cap,
            "seed": primary.seed,
            "gate_count": int(baseline["workload"]["gate_count"]),
            "gate_digest_sha256": str(baseline["workload"]["gate_digest_sha256"]),
        },
        "measurement_protocol": {
            "timing_scope": baseline["timing"]["scope"],
            "statistic": "median",
            "order": "sequential",
            "automatic_transport_drain": True,
            "independent_complex128_reference": True,
            "artifact_world_count": len(ordered_world_sizes),
        },
        "input_artifacts": sorted(
            artifact_index,
            key=lambda item: int(item["world_size"]),
        ),
        "measured_world_sizes": ordered_world_sizes,
        "missing_manifest_world_sizes": missing_worlds,
        "world_results": [results_by_world[world] for world in ordered_world_sizes],
        "strong_scaling_targets": strong_targets,
        "weak_scaling_targets": weak_targets,
        "single_card_cuquantum": single_card_cuquantum,
        "certified_regression": certified_regression,
        "hardware": hardware,
        "certified_strong_scaling_world_sizes": [
            int(target["world_size"])
            for target in strong_targets
            if target["passed"] and target["status"] == "passed"
        ],
        "all_manifest_world_sizes_measured": not missing_worlds,
        "all_strong_scaling_targets_passed": all(
            target["passed"] for target in strong_targets
        ),
        "scalability_blockers": blockers,
    }
    if payload["scalability_claim_allowed"] or payload["release_gate_allowed"]:
        raise AssertionError("development reports must reject scalability claims")
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True)
    return json.loads(encoded)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_switch_argument(parser)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--cuquantum-input", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(
        manifest_path=args.manifest,
        artifact_paths=list(args.input),
        source_commit=args.source_commit,
        switch_profile=args.mps_switches,
        cuquantum_artifact_path=args.cuquantum_input,
    )
    _atomic_write_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
