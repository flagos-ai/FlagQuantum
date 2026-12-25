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
from pathlib import Path
from typing import Any

from benchmarks.mps_forward_scaling_core import (
    load_manifest,
    primary_case,
)
from benchmarks.mps_forward_strong_scaling import (
    DEFAULT_MANIFEST,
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


def build_report(
    *,
    manifest_path: Path,
    artifact_paths: list[Path],
    source_commit: str,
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
        blockers = list(validate_payload(raw, manifest))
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

    blockers: list[str] = [
        "development_artifact_not_release_certificate",
        "single_card_cuquantum_comparison_not_integrated",
        "certified_regression_baseline_not_integrated",
    ]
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

    single_card_cuquantum = {
        "status": "not_measured",
        "passed": False,
        "target_geomean_speedup": float(
            manifest["targets"]["single_card_cuquantum_geomean_speedup"]
        ),
        "observed_geomean_speedup": None,
        "blocker": "single_card_cuquantum_comparison_not_integrated",
        "required_input": (
            "a fixed public single-card FlagQuantum-versus-cuQuantum MPS "
            "forward comparison artifact"
        ),
    }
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
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(
        manifest_path=args.manifest,
        artifact_paths=list(args.input),
        source_commit=args.source_commit,
    )
    _atomic_write_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
