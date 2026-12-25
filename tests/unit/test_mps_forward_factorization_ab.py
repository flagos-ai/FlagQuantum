from __future__ import annotations

import statistics
import subprocess
from pathlib import Path

import pytest

from benchmarks.mps_forward_factorization_ab import (
    DEFAULT_MANIFEST,
    _build_payload,
    _counter_delta,
    _error_record,
    _select_cases,
    _source_snapshot,
    parse_args,
)
from benchmarks.mps_forward_scaling_core import load_manifest, manifest_sha256

pytestmark = pytest.mark.unit


def _measured_record(
    *,
    driver: str,
    case_name: str,
    iterations: int,
    passed: bool = True,
) -> dict:
    host_samples = [1.0 + 0.05 * index for index in range(iterations)]
    device_samples = [0.8 + 0.04 * index for index in range(iterations)]
    gram_selected = 7 if driver in {"gram_eigh", "gram_eigh_fp64"} else 0
    return {
        "status": "measured",
        "driver": driver,
        "requested_driver": driver,
        "case": case_name,
        "timing": {
            "warmups": 2,
            "iterations": iterations,
            "host_samples_seconds": host_samples,
            "device_samples_seconds": device_samples,
            "median_seconds": statistics.median(host_samples),
            "minimum_seconds": min(host_samples),
            "maximum_seconds": max(host_samples),
            "mean_seconds": statistics.fmean(host_samples),
            "coefficient_of_variation": 0.0,
            "device_median_seconds": statistics.median(device_samples),
        },
        "memory": {
            "allocated_samples_bytes": [100] * iterations,
            "reserved_samples_bytes": [200] * iterations,
            "peak_allocated_bytes": 150,
            "peak_reserved_bytes": 250,
        },
        "factorization": {
            "qr_count_last_call": 3,
            "svd_count_last_call": 7,
            "actual_svd_driver_counts_last_call": {driver: 7},
            "svd_fallback_stats": {
                "requested_driver_failures": 0,
                "gesvd_driver_fallbacks": 0,
                "isolated_gesvd_retries": 0,
                "isolated_gesvd_matrices": 0,
                "nonfinite_svd_outputs": 0,
            },
            "gram_eigh_stats": {
                "selected": gram_selected,
                "selected_fp64": (
                    7 if driver == "gram_eigh_fp64" else 0
                ),
                "fp64_retries": 0,
                "fallbacks": 0,
                "ineligible_requests": 0,
                "nonfinite_outputs": 0,
            },
        },
        "execution": {},
        "correctness": {
            "passed": passed,
            "error": None if passed else "failed tolerance",
            "reference": {"independent": True},
            "comparison": None,
            "tolerances": {},
        },
        "gate_count": 10,
        "gate_digest_sha256": "abc",
    }


def _payload(
    monkeypatch: pytest.MonkeyPatch,
    *,
    drivers: tuple[str, ...] = ("gesvd", "gram_eigh"),
    records: list[dict] | None = None,
) -> tuple[dict, object]:
    monkeypatch.setattr(
        "benchmarks.mps_forward_factorization_ab._source_snapshot",
        lambda: {
            "source_commit": "a" * 40,
            "source_tree_dirty": False,
        },
    )
    manifest_path = Path(DEFAULT_MANIFEST)
    manifest, digest = load_manifest(manifest_path)
    cases = _select_cases(manifest, ["primary"])
    case_name = cases[0].name
    args = parse_args(
        [
            "--drivers",
            *drivers,
            "--cases",
            "primary",
            "--warmups",
            "2",
            "--iterations",
            "3",
        ]
    )
    if records is None:
        records = [
            _measured_record(
                driver=driver,
                case_name=case_name,
                iterations=3,
            )
            for driver in drivers
        ]
    payload = _build_payload(
        args=args,
        manifest_path=manifest_path,
        manifest=manifest,
        manifest_digest=digest,
        selected_cases=cases,
        records=records,
        hardware={"device_name": "test device"},
    )
    return payload, args


def test_parse_args_defaults_and_duplicate_driver_rejection() -> None:
    args = parse_args([])
    assert args.drivers == [
        "gesvd",
        "gram_eigh",
        "gram_eigh_fp64",
        "auto",
    ]
    assert args.cases == ["primary"]
    assert args.warmups is None
    assert args.iterations is None
    with pytest.raises(SystemExit):
        parse_args(["--drivers", "gesvd", "gesvd"])
    with pytest.raises(SystemExit):
        parse_args(["--iterations", "2"])


def test_select_cases_expands_all_and_rejects_unknown() -> None:
    manifest, _digest = load_manifest(Path(DEFAULT_MANIFEST))
    cases = _select_cases(manifest, ["all"])
    assert cases[0].role == "primary"
    assert len(cases) == 6
    assert _select_cases(manifest, ["primary"])[0].name == "tfim-64-d12-c64-s302"
    with pytest.raises(ValueError, match="unknown manifest case"):
        _select_cases(manifest, ["missing"])
    with pytest.raises(ValueError, match="requested alone"):
        _select_cases(manifest, ["all", "primary"])
    with pytest.raises(ValueError, match="unique"):
        _select_cases(manifest, ["primary", "primary"])


def test_counter_delta_rejects_backwards_and_missing_keys() -> None:
    assert _counter_delta(
        {"selected": 2, "fallbacks": 0},
        {"selected": 5, "fallbacks": 1},
        label="gram",
    ) == {"selected": 3, "fallbacks": 1}
    with pytest.raises(RuntimeError, match="moved backwards"):
        _counter_delta(
            {"selected": 2},
            {"selected": 1},
            label="gram",
        )
    with pytest.raises(RuntimeError, match="keys changed"):
        _counter_delta(
            {"selected": 2},
            {"selected": 2, "fallbacks": 0},
            label="gram",
        )


def test_source_snapshot_environment_override_and_non_git_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit = "a" * 40
    monkeypatch.setenv("FLAGQUANTUM_SOURCE_COMMIT", commit.upper())
    monkeypatch.setenv("FLAGQUANTUM_SOURCE_TREE_DIRTY", "false")
    assert _source_snapshot() == {
        "source_commit": commit,
        "source_tree_dirty": False,
    }

    monkeypatch.delenv("FLAGQUANTUM_SOURCE_COMMIT")
    monkeypatch.delenv("FLAGQUANTUM_SOURCE_TREE_DIRTY")

    def fail_git(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(
        "benchmarks.mps_forward_factorization_ab.subprocess.run",
        fail_git,
    )
    assert _source_snapshot() == {
        "source_commit": None,
        "source_tree_dirty": None,
    }


def test_build_payload_validates_complete_correct_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload, _args = _payload(monkeypatch)
    assert payload["validation_blockers"] == []
    assert payload["non_release_evidence"] is True
    assert payload["performance_claim_allowed"] is False
    assert payload["default_policy_changed"] is False
    assert payload["manifest"]["sha256"] == manifest_sha256(
        load_manifest(Path(DEFAULT_MANIFEST))[0]
    )
    assert payload["summary"]["correctness_all_passed"] is True
    relative = payload["summary"]["relative_performance"]
    assert relative["rows"][0]["baseline_driver"] == "gesvd"
    assert relative["rows"][0]["median_speedup_over_baseline"] == pytest.approx(
        1.0
    )


def test_validation_flags_incomplete_matrix_and_gram_routing_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "benchmarks.mps_forward_factorization_ab._source_snapshot",
        lambda: {"source_commit": "b" * 40, "source_tree_dirty": False},
    )
    manifest_path = Path(DEFAULT_MANIFEST)
    manifest, digest = load_manifest(manifest_path)
    cases = _select_cases(manifest, ["primary"])
    case_name = cases[0].name
    args = parse_args(
        ["--drivers", "gesvd", "gram_eigh", "--warmups", "2", "--iterations", "3"]
    )
    gram = _measured_record(
        driver="gram_eigh",
        case_name=case_name,
        iterations=3,
    )
    gram["factorization"]["gram_eigh_stats"]["selected"] = 0
    payload = _build_payload(
        args=args,
        manifest_path=manifest_path,
        manifest=manifest,
        manifest_digest=digest,
        selected_cases=cases,
        records=[gram],
        hardware={},
    )
    assert "incomplete_driver_case_matrix" in payload["validation_blockers"]
    assert "gram_driver_selected_zero_with_svd_work" in payload["validation_blockers"]


def test_validation_reports_failures_and_unsupported_drivers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "benchmarks.mps_forward_factorization_ab._source_snapshot",
        lambda: {"source_commit": "c" * 40, "source_tree_dirty": False},
    )
    manifest_path = Path(DEFAULT_MANIFEST)
    manifest, digest = load_manifest(manifest_path)
    cases = _select_cases(manifest, ["primary"])
    case_name = cases[0].name
    args = parse_args(
        ["--drivers", "gesvd", "gesvda", "--warmups", "2", "--iterations", "3"]
    )
    failed = _measured_record(
        driver="gesvd",
        case_name=case_name,
        iterations=3,
        passed=False,
    )
    unsupported = _error_record(
        driver="gesvda",
        case=cases[0],
        reference=None,
        reference_error="RuntimeError: unsupported",
        manifest=manifest,
        error=RuntimeError("driver unsupported"),
    )
    payload = _build_payload(
        args=args,
        manifest_path=manifest_path,
        manifest=manifest,
        manifest_digest=digest,
        selected_cases=cases,
        records=[failed, unsupported],
        hardware={},
    )
    assert payload["summary"]["error_count"] == 1
    assert payload["summary"]["correctness_failed_cases"] == [
        "gesvd:tfim-64-d12-c64-s302",
        "gesvda:tfim-64-d12-c64-s302",
    ]
    assert "correctness_failed" in payload["validation_blockers"]
    assert unsupported["error"] == "RuntimeError: driver unsupported"
