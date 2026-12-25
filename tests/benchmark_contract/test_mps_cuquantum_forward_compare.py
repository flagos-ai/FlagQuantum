"""Contract tests for the fixed FlagQuantum and cuQuantum forward comparison."""

from __future__ import annotations

import copy
import json
import math
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.mps_cuquantum_forward import (
    DRIVERS,
    FIDELITY_TOL,
    MIN_CERTIFIED_ITERATIONS,
    NORM_TOL,
    REFERENCE_NORM_TOL,
    TARGET_SPEEDUP,
    TUNED_FLAGS,
    _cuquantum_vector,
    _reference_only,
    _single_device_scope,
    build_summary,
    compare_baseline,
    configure_environment,
    dense_reference,
    gate_digest,
    gates_for,
    load_suite,
    prepare_execution,
    state_metrics,
    validate_source_revision,
)

pytestmark = pytest.mark.benchmark_contract

MANIFEST_SHA256 = "252c930190060fda0325ff236f2056eb4f5ab33407f2467a38847b4e1e5d9ddf"


def test_fixed_manifest_composition_and_thresholds() -> None:
    suite = load_suite()
    assert suite.manifest_sha256 == MANIFEST_SHA256
    assert len(suite.cases) == 18
    assert Counter(case.family for case in suite.cases) == {
        "random": 3,
        "brickwork": 3,
        "qaoa": 3,
        "tfim": 3,
        "qft": 3,
        "swap": 3,
    }
    assert all(case.cap == 1 << (case.wires // 2) for case in suite.cases)
    assert suite.drivers == DRIVERS == ("gesvd", "gesvdj", "gesvdp")
    assert (suite.warmup, suite.iterations) == (2, 31)
    assert MIN_CERTIFIED_ITERATIONS == 31
    assert (FIDELITY_TOL, NORM_TOL, TARGET_SPEEDUP) == (1e-5, 1e-4, 1.5)


def test_suite_loader_rejects_protocol_tampering(tmp_path: Path) -> None:
    original = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "benchmarks/manifests/mps_cuquantum_forward_v1.json"
        ).read_text(encoding="utf-8")
    )
    mutations = (
        ("looser fidelity", lambda p: p["tolerances"].update(fidelity_error=1e-4)),
        ("looser norm", lambda p: p["tolerances"].update(norm_squared_error=1e-3)),
        ("short timing", lambda p: p["timing"].update(iterations=30)),
        ("unrotated timing", lambda p: p["timing"].update(order="fixed")),
        (
            "different target",
            lambda p: p["targets"].update(single_node_cuquantum_geomean_speedup=1.0),
        ),
        ("different drivers", lambda p: p.update(drivers=list(reversed(DRIVERS)))),
        ("truncating cap", lambda p: p["cases"][0].update(cap=8)),
        ("duplicate case", lambda p: p["cases"][1].update(p["cases"][0])),
    )
    target = tmp_path / "mutated.json"
    for _label, mutate in mutations:
        payload = copy.deepcopy(original)
        mutate(payload)
        target.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_suite(target)


def test_gate_digest_and_independent_reference() -> None:
    suite = load_suite()
    circuits = [case for case in suite.cases if case.wires == 8]
    assert {case.family for case in circuits} == {
        "random",
        "brickwork",
        "qaoa",
        "tfim",
        "qft",
        "swap",
    }
    for case in circuits:
        gates = gates_for(case)
        assert gate_digest(gates) == gate_digest(gates)
        reference = dense_reference(case.wires, gates)
        norm2 = float(torch.vdot(reference, reference).real)
        assert math.isfinite(norm2)
        assert abs(norm2 - 1.0) <= REFERENCE_NORM_TOL

    gates = gates_for(circuits[0])
    changed_matrix = gates[0].matrix.clone()
    changed_matrix[0, 0] += 1
    changed = [
        replace(gates[0], matrix=changed_matrix),
        *gates[1:],
    ]
    assert gate_digest(gates) != gate_digest(changed)


def test_prepare_execution_preserves_native_and_prebuilt_gates() -> None:
    case = next(
        case
        for case in load_suite().cases
        if case.family == "brickwork" and case.wires == 8
    )
    gates = gates_for(case)
    circuit, operands = prepare_execution(case, gates, torch.device("cpu"))
    instructions = circuit.to_ir().instructions
    assert len(instructions) == len(gates) == len(operands)
    assert [gate.native for gate in gates[:9]].count("cx") > 0
    assert all(
        operand.shape == (2,) * (2 * len(targets)) for targets, operand in operands
    )


def test_state_metrics_distinguishes_global_phase_and_norm() -> None:
    expected = torch.tensor([1.0, 1.0j, -1.0, 0.5], dtype=torch.complex128) / math.sqrt(
        3.25
    )
    phase_only = -1j * expected
    metrics = state_metrics(phase_only, expected)
    assert metrics["fidelity_error"] <= 1e-15
    assert metrics["norm_squared_error"] <= 1e-15

    scaled = 1.1 * expected
    metrics = state_metrics(scaled, expected)
    assert metrics["fidelity_error"] <= 1e-15
    assert metrics["norm_squared_error"] == pytest.approx(0.21)

    orthogonal = torch.tensor([0.5, 0.0, 0.0, -1.0], dtype=torch.complex128)
    assert state_metrics(orthogonal, expected)["fidelity_error"] == 1.0
    with pytest.raises(ValueError):
        state_metrics(torch.zeros(4, dtype=torch.complex64), expected)
    with pytest.raises(ValueError):
        state_metrics(torch.ones(3), expected)


def test_cuquantum_chain_conversion_handles_end_sites() -> None:
    first = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    middle = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    last = torch.arange(8, dtype=torch.float32).reshape(4, 2) + 100
    result = _cuquantum_vector([first, middle, last], 3)
    expected = torch.tensordot(
        first.reshape(1, 2, 3).to(torch.complex128),
        middle.reshape(3, 2, 4).to(torch.complex128),
        dims=([-1], [0]),
    )
    expected = torch.tensordot(
        expected, last.reshape(4, 2, 1).to(torch.complex128), dims=([-1], [0])
    ).reshape(-1)
    torch.testing.assert_close(result, expected)
    with pytest.raises(ValueError):
        _cuquantum_vector([first, last], 3)


def test_configure_environment_records_only_selected_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefixes = ("FQ_MPS_", "FQ_TRITON_MPS_")
    prior = {
        key: value for key, value in os.environ.items() if key.startswith(prefixes)
    }
    try:
        monkeypatch.setenv("FQ_MPS_STALE", "yes")
        monkeypatch.setenv("FQ_TRITON_MPS_STALE", "yes")
        flags = configure_environment(
            "tuned",
            "auto",
            ["FQ_MPS_BALANCED_SVD=1"],
        )
        assert "FQ_MPS_STALE" not in flags
        assert "FQ_TRITON_MPS_STALE" not in flags
        for key, value in TUNED_FLAGS.items():
            assert flags[key] == value
        assert flags["FQ_MPS_EXACT_ROUTE"] == "auto"
        assert flags["FQ_MPS_BALANCED_SVD"] == "1"
        with pytest.raises(ValueError):
            configure_environment("unknown", "auto", [])
        with pytest.raises(ValueError):
            configure_environment("tuned", "auto", ["NOT_A_FLAG=1"])
        with pytest.raises(ValueError):
            configure_environment("tuned", "auto", ["FQ_MPS_EMPTY="])
    finally:
        for key in list(os.environ):
            if key.startswith(prefixes):
                del os.environ[key]
        os.environ.update(prior)


def test_report_scope_records_local_topology_without_scalability_claim() -> None:
    scope = _single_device_scope(torch.device("cuda", 3))
    assert scope == {
        "distribution_semantics": "single_device_fast_path",
        "world_size": 1,
        "local_world_size": 1,
        "node_count": 1,
        "rank_placement": [{"rank": 0, "node": 0, "local_rank": 0, "device": 3}],
        "communication_bytes": 0,
        "scalability_claim_allowed": False,
        "scalability_blockers": [
            "single_device_measurement",
            "no_sharded_multi_device_execution",
        ],
    }


def test_source_revision_requires_full_lowercase_commit() -> None:
    revision = "0123456789abcdef0123456789abcdef01234567"
    assert validate_source_revision(revision) == revision
    for invalid in (None, "0123456", revision.upper(), "g" * 40, revision + "0"):
        with pytest.raises(ValueError, match="full lowercase Git commit"):
            validate_source_revision(invalid)


def _summary_rows(speedups: list[float | None]) -> list[dict[str, Any]]:
    return [
        {
            "accuracy_passed": speedup is not None,
            "speedup_vs_fastest_qualified_cuquantum": speedup,
        }
        for speedup in speedups
    ]


def test_summary_enforces_target_and_claim_boundaries() -> None:
    summary = build_summary(
        _summary_rows([2.0, 4.0]),
        iterations=31,
        regression=None,
    )
    assert summary["accuracy_passed"] is True
    assert summary["certified_set_complete"] is True
    assert summary["cuquantum_geomean_speedup"] == pytest.approx(2 * math.sqrt(2))
    assert summary["cuquantum_minimum_speedup"] == 2.0
    assert summary["single_node_target_met"] is True
    assert summary["scalability_claim_allowed"] is False
    assert summary["arbitrary_circuit_claim_allowed"] is False
    assert summary["release_gate_allowed"] is False

    unfinished = build_summary(
        _summary_rows([2.0, None]),
        iterations=31,
        regression=None,
    )
    assert unfinished["accuracy_passed"] is False
    assert unfinished["certified_set_complete"] is False
    assert unfinished["single_node_target_met"] is False

    target_miss = build_summary(
        _summary_rows([1.2, 1.4]),
        iterations=31,
        regression=None,
    )
    assert target_miss["certified_set_complete"] is True
    assert target_miss["single_node_target_met"] is False

    short_history = build_summary(
        _summary_rows([2.0, 4.0]),
        iterations=30,
        regression=None,
    )
    assert short_history["certified_set_complete"] is False
    assert short_history["single_node_target_met"] is False


def _baseline_report(flagquantum_ms: list[float]) -> dict[str, Any]:
    return {
        "schema_version": "flagquantum.mps_cuquantum_forward.report.v1",
        "manifest_sha256": MANIFEST_SHA256,
        "environment": {
            "python_version": "3.12.14",
            "platform": "certified-test-platform",
            "hostname": "certified-test-host",
        },
        "source_revision": "0123456789abcdef0123456789abcdef01234567",
        "device_token": "device-token",
        "distribution_semantics": "single_device_fast_path",
        "world_size": 1,
        "local_world_size": 1,
        "node_count": 1,
        "torch_version": "2.13.0",
        "cuda_version": "13.0",
        "cuquantum_version": "26.12.0",
        "reference_precision": "cpu_complex128_dense",
        "timing_scope": "complete_forward_call_including_state_and_operator_setup",
        "flags": {"FQ_MPS_AUTO": "1"},
        "warmup": 2,
        "iterations": len(flagquantum_ms),
        "drivers": list(DRIVERS),
        "fidelity_tolerance": FIDELITY_TOL,
        "norm_squared_tolerance": NORM_TOL,
        "summary": {"accuracy_passed": True},
        "results": [
            {
                "name": "case-a",
                "gate_sha256": "digest-a",
                "timing_complete": True,
                "samples_ms": {"flagquantum": list(flagquantum_ms)},
            }
        ],
    }


def test_baseline_regression_gate_accepts_within_five_percent() -> None:
    baseline = _baseline_report([10.0] * 31)
    current = copy.deepcopy(baseline)
    current["results"][0]["samples_ms"]["flagquantum"] = [10.5] * 31
    regression = compare_baseline(current, baseline)
    assert regression["compatible"] is True
    assert regression["passed"] is True
    assert regression["failed_cases"] == []

    current["results"][0]["samples_ms"]["flagquantum"] = [10.51] * 31
    regression = compare_baseline(current, baseline)
    assert regression["passed"] is False
    assert regression["failed_cases"] == ["case-a"]
    assert regression["flagquantum_latency_ratio"]["case-a"] > 1.05


def test_baseline_regression_gate_rejects_incompatible_evidence() -> None:
    baseline = _baseline_report([10.0] * 31)
    for key, value in (
        ("manifest_sha256", "different"),
        ("device_token", "different"),
        ("distribution_semantics", "sharded_across_ranks"),
        ("world_size", 2),
        ("torch_version", "different"),
        ("cuquantum_version", "different"),
        ("reference_precision", "other"),
        ("timing_scope", "solver_only"),
        ("flags", {"FQ_MPS_AUTO": "0"}),
        ("iterations", 2),
    ):
        current = copy.deepcopy(baseline)
        current[key] = value
        with pytest.raises(ValueError, match="Baseline mismatch"):
            compare_baseline(current, baseline)

    current = copy.deepcopy(baseline)
    current["environment"]["platform"] = "different"
    with pytest.raises(ValueError, match="environment.platform"):
        compare_baseline(current, baseline)

    current = copy.deepcopy(baseline)
    current["environment"]["hostname"] = "different"
    with pytest.raises(ValueError, match="environment.hostname"):
        compare_baseline(current, baseline)

    bad_accuracy = copy.deepcopy(baseline)
    bad_accuracy["summary"]["accuracy_passed"] = False
    with pytest.raises(ValueError, match="accuracy-certified"):
        compare_baseline(baseline, bad_accuracy)

    short_samples = copy.deepcopy(baseline)
    short_samples["results"][0]["samples_ms"]["flagquantum"] = [10.0] * 30
    with pytest.raises(ValueError, match="Invalid certified timing"):
        compare_baseline(short_samples, baseline)

    changed_input = copy.deepcopy(baseline)
    changed_input["results"][0]["gate_sha256"] = "digest-b"
    with pytest.raises(ValueError, match="input digest mismatch"):
        compare_baseline(changed_input, baseline)


def test_reference_only_checks_all_fixed_cases(
    capsys: pytest.CaptureFixture[str],
) -> None:
    suite = load_suite()
    assert _reference_only(suite) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["cases"]) == 18
    assert all(row["valid"] for row in payload["cases"])
