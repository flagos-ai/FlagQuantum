"""Verify that cached rankings cannot override raw MPS evidence."""

from copy import deepcopy
from dataclasses import asdict
from typing import Any

import pytest

from benchmarks.mps_forward_audit import audit
from benchmarks.mps_forward_parity import STRESS, gates_for, summary

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


@pytest.fixture
def report() -> dict[str, Any]:
    metrics = dict(norm2=1.0, reference=1.0, strict=1.0)
    medians = dict(fq=1.0, gesvd=4.0, gesvdj=2.0)
    rows = [
        dict(
            case=asdict(c),
            gates=len(gates_for(c)),
            errors={"gesvdp": "unsupported"},
            qualified=list(medians),
            metrics={k: metrics.copy() for k in medians},
            median_ms=medians.copy(),
            samples_ms={k: [v] * 5 for k, v in medians.items()},
            speedup=2.0,
            fastest_cuq="gesvdj",
        )
        for c in STRESS
    ]
    return dict(
        schema="mps-forward-parity-v1",
        suite="stress",
        device="test",
        torch_version="test",
        cuquantum_version="test",
        flags={},
        fidelity_tolerance=1e-5,
        norm_squared_tolerance=1e-4,
        benchmark_evidence_class="local",
        release_gate_allowed=False,
        scalability_claim_allowed=False,
        distribution_semantics="single_device_fast_path",
        results=rows,
        summary=summary(rows, STRESS),
    )


def test_recompute_regression(report: dict[str, Any]) -> None:
    checked = audit(report, report, "stress")
    assert checked["passed"]
    assert checked["excluded_drivers"][STRESS[0].name] == {"gesvdp": "unsupported"}
    baseline = deepcopy(report)
    row = baseline["results"][0]
    row["samples_ms"]["fq"] = [0.5] * 5
    row["median_ms"]["fq"] = 0.5
    row["speedup"] = 4.0
    baseline["summary"] = summary(baseline["results"], STRESS)
    result = audit(report, baseline, "stress")
    assert not result["passed"]
    assert result["regression"]["failed"] == [STRESS[0].name]


@pytest.mark.parametrize(
    "bad",
    [
        "driver",
        "sample",
        "metric",
        "solver",
        "median",
        "order",
        "summary",
        "tolerance",
        "short",
        "eligibility",
    ],
)
def test_invalid_evidence(report: dict[str, Any], bad: str) -> None:
    base = deepcopy(report)
    row = report["results"][0]
    if bad == "driver":
        row.update(fastest_cuq="gesvd", speedup=4.0)
    elif bad == "sample":
        row["samples_ms"]["gesvd"][0] = float("nan")
    elif bad == "metric":
        row["metrics"]["fq"]["strict"] = 0.2
    elif bad == "solver":
        row["errors"].clear()
    elif bad == "median":
        row["median_ms"]["fq"] = 0.5
    elif bad == "order":
        report["results"].reverse()
    elif bad == "summary":
        report["summary"]["geomean"] = 5.0
    elif bad == "tolerance":
        report["fidelity_tolerance"] = 1.0
    elif bad == "short":
        row["samples_ms"]["fq"].pop()
    elif bad == "eligibility":
        row["qualified"].remove("gesvdj")
    with pytest.raises(ValueError):
        audit(report, base, "stress")
    with pytest.raises(ValueError):
        audit(base, report, "stress")


def test_long_suite_is_separate(report: dict[str, Any]) -> None:
    from benchmarks.mps_forward_parity import LONG

    rows = report["results"][: len(LONG)]
    for case, row in zip(LONG, rows, strict=True):
        row.update(case=asdict(case), gates=len(gates_for(case)))
    report.update(suite="long", results=rows, summary=summary(rows, LONG))
    assert audit(report, report, "long")["passed"]
    with pytest.raises(ValueError, match="invalid suite"):
        audit(report, report, "core")
    tuned = deepcopy(report)
    tuned["flags"] = {"FQ_MPS_BALANCED_SVD": "auto"}
    with pytest.raises(ValueError, match="flags"):
        audit(report, tuned, "long")


def test_same_device_sensitivity(report: dict[str, Any]) -> None:
    from benchmarks.mps_forward_audit import audit_suite_set
    from benchmarks.mps_forward_parity import SUITE

    report["device_token"] = "1" * 64
    core = deepcopy(report)
    rows = [
        dict(deepcopy(report["results"][0]), case=asdict(c), gates=len(gates_for(c)))
        for c in SUITE
    ]
    rows[0]["samples_ms"]["fq"] = [0.01] * 5
    rows[0]["median_ms"]["fq"] = 0.01
    rows[0]["speedup"] = 200
    core.update(suite="core", results=rows, summary=summary(rows, SUITE))
    pairs = dict(core=(core, deepcopy(core)), stress=(report, deepcopy(report)))
    checked = audit_suite_set(pairs)
    assert checked["passed"] and checked["cases"] == 16
    assert checked["geomean_without_fastest"] == pytest.approx(2.0)
    assert checked["fastest_case"] == SUITE[0].name
    with pytest.raises(ValueError, match="core and stress"):
        audit_suite_set(dict(core=pairs["core"]))
    for key, value in [
        ("device_token", "2" * 64),
        ("flags", {"FQ_MPS_AUTO": "1"}),
        ("device_token", None),
    ]:
        changed = deepcopy(pairs)
        changed["stress"][1][key] = value
        with pytest.raises(ValueError, match=key):
            audit_suite_set(changed)
    for samples in report["results"][0]["samples_ms"].values():
        samples.append(samples[0])
    with pytest.raises(ValueError, match="repeat counts"):
        audit_suite_set(pairs)


def test_capped_checks_are_joint_and_cannot_be_dropped(report):
    baseline = deepcopy(report)
    report["check_capped"] = True
    for row in report["results"]:
        row["capped_norm2"] = 1.0
        row["gate_sha256"] = "a" * 64
        for metric in row["metrics"].values():
            metric["capped"] = 1.0
    assert audit(report, report, "stress")["passed"]
    with pytest.raises(ValueError, match="capped"):
        audit(report, baseline, "stress")
    changed = deepcopy(report)
    changed["results"][0]["gate_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="gate digest"):
        audit(report, changed, "stress")
    for key in ("fq", "gesvd", "gesvdj"):
        for value in (True, None, 0.999, float("nan")):
            invalid = deepcopy(report)
            invalid["results"][0]["metrics"][key]["capped"] = value
            with pytest.raises(ValueError):
                audit(invalid, report, "stress")
    row = report["results"][0]
    row["capped_norm2"] = 0.995
    with pytest.raises(ValueError, match="eligibility"):
        audit(report, report, "stress")
    del row["capped_norm2"]
    with pytest.raises(ValueError, match="capped"):
        audit(report, report, "stress")


@pytest.mark.parametrize("mode", ["1", "auto"])
def test_cycle_evidence_requires_capped_check_and_actual_splits(report, mode):
    report["flags"]["FQ_MPS_CYCLE_RANK"] = mode
    if mode == "auto":
        report["device"] = "NVIDIA A800-SXM4-80GB"
        with pytest.raises(ValueError, match="auto policy"):
            audit(report, report, "stress")
        report["flags"]["FQ_MPS_AUTO"] = "1"
    with pytest.raises(ValueError, match="capped"):
        audit(report, report, "stress")
    report["check_capped"] = True
    for row in report["results"]:
        row["gate_sha256"] = "d" * 64
        row["capped_norm2"] = 1.0
        row["fq_validation"] = dict(
            cycle_splits=7 if row["case"]["family"] == "qaoa" else 0
        )
        for metric in row["metrics"].values():
            metric["capped"] = 1.0
    assert audit(report, report, "stress")["passed"]
    if mode == "auto":
        other = deepcopy(report)
        other["device"] = "NVIDIA H100"
        with pytest.raises(ValueError, match="cycle rank"):
            audit(other, other, "stress")
        other["results"][-2]["fq_validation"]["cycle_splits"] = 0
        assert audit(other, other, "stress")["passed"]
    for index, count in ((-2, 0), (-2, 6), (-2, 7.0), (0, 1)):
        invalid = deepcopy(report)
        invalid["results"][index]["fq_validation"]["cycle_splits"] = count
        with pytest.raises(ValueError, match="cycle rank"):
            audit(invalid, report, "stress")


def test_archive_requires_canonical_gate_bytes(report):
    from benchmarks.mps_forward_parity import gate_digest
    from benchmarks.mps_frozen_inputs import SHA256, frozen_gates

    report.update(check_capped=True, input_archive_sha256=SHA256)
    for case, row in zip(STRESS, report["results"], strict=True):
        row.update(gate_sha256=gate_digest(frozen_gates(case)), capped_norm2=1.0)
        for metric in row["metrics"].values():
            metric["capped"] = 1.0
    assert audit(report, report, "stress")["passed"]
    other = deepcopy(report)
    del other["input_archive_sha256"]
    with pytest.raises(ValueError, match="input archive"):
        audit(report, other, "stress")
    other["input_archive_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="input archive"):
        audit(report, other, "stress")
    report["results"][0]["gate_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="frozen gate"):
        audit(report, report, "stress")


def test_cap_pair_trial_is_separate_and_fails_closed(report: dict[str, Any]) -> None:
    from benchmarks.mps_forward_parity import PRECISION_CASES, SUITES, gate_digest
    from benchmarks.mps_frozen_inputs import SHA256, trial_gates

    assert "precision" not in SUITES
    rows = report["results"][:4]
    for case, row in zip(PRECISION_CASES, rows, strict=True):
        gates = trial_gates(case)
        row.update(
            case=asdict(case),
            gates=len(gates),
            gate_sha256=gate_digest(gates),
            capped_norm2=1.0,
        )
        for metrics in row["metrics"].values():
            metrics["capped"] = 1.0
    report.update(
        results=rows,
        suite="precision",
        check_capped=True,
        input_archive_sha256=SHA256,
        summary=summary(rows, PRECISION_CASES),
    )
    assert audit(report, report, "precision")["passed"]
    assert (
        rows[0]["gate_sha256"]
        == rows[1]["gate_sha256"]
        != rows[2]["gate_sha256"]
        == rows[3]["gate_sha256"]
    )
    rows[3]["metrics"]["gesvd"]["norm2"] = 1 - 1.00287e-4
    with pytest.raises(ValueError, match="eligibility"):
        audit(report, report, "precision")
    del report["input_archive_sha256"]
    with pytest.raises(ValueError, match="frozen inputs"):
        audit(report, report, "precision")


def test_spatial_one_site_evidence(report):
    from benchmarks.mps_forward_parity import gate_digest
    from benchmarks.mps_frozen_inputs import SHA256, frozen_gates

    report["flags"]["FQ_MPS_SPATIAL_ONE_SITE"] = "1"
    with pytest.raises(ValueError, match="frozen capped"):
        audit(report, report, "stress")
    report.update(check_capped=True, input_archive_sha256=SHA256)
    for case, row in zip(STRESS, report["results"], strict=True):
        row.update(
            gate_sha256=gate_digest(frozen_gates(case)),
            capped_norm2=1.0,
            fq_validation=dict(spatial_one_buckets=1, spatial_one_gates=case.wires),
        )
        for metric in row["metrics"].values():
            metric["capped"] = 1.0
    assert audit(report, report, "stress")["passed"]
    for count, gates in ((True, 32), (0, 0), (1, 31), (1, 129), (17, 32), (1000, 2000)):
        bad = deepcopy(report)
        bad["results"][0]["fq_validation"].update(
            spatial_one_buckets=count, spatial_one_gates=gates
        )
        with pytest.raises(ValueError, match="spatial one-site counts"):
            audit(bad, report, "stress")


def test_missing_cuq_preserves_independent_accuracy_without_credit(report):
    from benchmarks.mps_forward_audit import diagnose
    from benchmarks.mps_forward_parity import gate_digest
    from benchmarks.mps_frozen_inputs import SHA256, frozen_gates

    report.update(check_capped=True, input_archive_sha256=SHA256)
    for case, row in zip(STRESS, report["results"], strict=True):
        row.update(gate_sha256=gate_digest(frozen_gates(case)), capped_norm2=1.0)
        for metric in row["metrics"].values():
            metric["capped"] = 1.0
    first = report["results"][0]
    first["metrics"]["gesvd"]["capped"] = 0.98
    first.update(
        qualified=[], samples_ms={}, median_ms={}, speedup=None, fastest_cuq=None
    )
    report["summary"] = summary(report["results"], STRESS)
    evidence = diagnose(report)
    assert evidence["unavailable"] == [STRESS[0].name]
    assert evidence["independent_accuracy"][STRESS[0].name] == dict(
        fq=True, gesvd=False, gesvdj=True, gesvdp=False
    )
    assert not evidence["target_met"] and evidence["geomean"] is None
    with pytest.raises(ValueError, match="eligibility"):
        audit(report, report, "stress")
    first["errors"]["gesvd"] = "Unavailable"
    del first["metrics"]["gesvd"]
    assert (
        diagnose(report)["comparison_errors"][STRESS[0].name]["gesvd"] == "Unavailable"
    )
    first["speedup"] = 9
    with pytest.raises(ValueError, match="ranking"):
        diagnose(report)


def test_cycle_profile_must_keep_all_flat_drivers(report: dict[str, Any]) -> None:
    from benchmarks.mps_forward_parity import gate_digest
    from benchmarks.mps_frozen_inputs import SHA256, trial_gates

    report.update(check_capped=True, input_archive_sha256=SHA256)
    report["flags"].update(FQ_MPS_CYCLE_RANK="1", cuq_cycle="1")
    for case, row in zip(STRESS, report["results"], strict=True):
        row.update(
            gate_sha256=gate_digest(trial_gates(case)),
            capped_norm2=1.0,
            cuq_cycle_stop=None,
            accuracy_anchor="gesvd",
            fq_validation={"cycle_splits": 0},
        )
        for metrics in row["metrics"].values():
            metrics["capped"] = 1.0
    cycle = report["results"][-2]
    cycle.update(
        cuq_cycle_stop=24,
        accuracy_anchor="cycle_gesvd",
        fq_validation={"cycle_splits": 7},
    )
    cycle["metrics"]["cycle_gesvd"] = cycle["metrics"]["gesvd"].copy()
    cycle["metrics"]["gesvd"]["capped"] = 0.98
    cycle["errors"].update(cycle_gesvdj="unsupported", cycle_gesvdp="unsupported")
    cycle["qualified"] = ["cycle_gesvd", "gesvdj", "fq"]
    for field in ("samples_ms", "median_ms"):
        cycle[field]["cycle_gesvd"] = cycle[field].pop("gesvd")
    # The flat Jacobi driver must still win if it is faster and accurate.
    assert audit(report, report, "stress")["passed"]
    for key, value in (
        ("cuq_cycle_stop", 23),
        ("cuq_cycle_stop", 24.0),
        ("accuracy_anchor", "gesvd"),
        ("fastest_cuq", "cycle_gesvd"),
    ):
        invalid = deepcopy(report)
        invalid["results"][-2][key] = value
        with pytest.raises(ValueError, match="anchor|ranking"):
            audit(invalid, report, "stress")
    for method in ("gesvd", "cycle_gesvd"):
        invalid = deepcopy(report)
        del invalid["results"][-2]["metrics"][method]
        with pytest.raises(ValueError, match="missing or duplicate solver"):
            audit(invalid, report, "stress")
    del report["flags"]["cuq_cycle"]
    with pytest.raises(ValueError, match="Unexpected cycle"):
        audit(report, report, "stress")


def test_frozen_cohort_requires_all_cases_and_no_baseline_credit(
    report: dict[str, Any],
) -> None:
    from benchmarks.mps_forward_audit import diagnose_cohort
    from benchmarks.mps_forward_parity import SUITES, gate_digest
    from benchmarks.mps_frozen_inputs import SHA256, trial_gates

    reports = {}
    for name, suite in SUITES.items():
        rows = []
        for case in suite:
            gates = trial_gates(case)
            row = deepcopy(report["results"][0])
            row.update(
                case=asdict(case),
                gates=len(gates),
                gate_sha256=gate_digest(gates),
                capped_norm2=1.0,
            )
            for metrics in row["metrics"].values():
                metrics["capped"] = 1.0
            rows.append(row)
        reports[name] = dict(
            report,
            suite=name,
            flags={"FQ_MPS_AUTO": "1"},
            check_capped=True,
            input_archive_sha256=SHA256,
            device_token="a" * 64,
            results=rows,
            summary=summary(rows, suite),
        )
    cohort = diagnose_cohort(reports)
    assert cohort["cases"] == cohort["faster_cases"] == 19
    assert cohort["geomean"] == pytest.approx(2.0)
    assert not cohort["regression_verified"] and not cohort["release_gate_allowed"]
    with pytest.raises(ValueError, match="core, stress and long"):
        diagnose_cohort({"core": reports["core"]})
    invalid = deepcopy(reports)
    invalid["stress"]["flags"]["cuq_cycle"] = "1"
    with pytest.raises(ValueError, match="flags"):
        diagnose_cohort(invalid)
    bad = reports["stress"]["results"][-2]
    bad["metrics"]["gesvd"]["capped"] = 0.5
    bad.update(
        qualified=[], samples_ms={}, median_ms={}, speedup=None, fastest_cuq=None
    )
    reports["stress"]["summary"] = summary(reports["stress"]["results"], STRESS)
    partial = diagnose_cohort(reports)
    assert partial["geomean"] is None and partial["geomean_without_fastest"] is None
    assert not partial["target_met"] and partial["qualified_cases"] == 18


def test_grouped_swap_accounting(report: dict[str, Any]) -> None:
    report["flags"].update(FQ_MPS_AUTO="1", FQ_MPS_GROUP_SWAP_REPORTS="auto")
    report["device"] = "NVIDIA A800"
    for row in report["results"]:
        row["fq_validation"] = dict(grouped_swaps=0, swaps=0)
    validation = report["results"][-3]["fq_validation"]
    validation.update(grouped_swaps=180, swaps=198)
    assert audit(report, report, "stress")["passed"]
    for bad in (True, -1, 1, 199, None):
        validation["grouped_swaps"] = bad
        with pytest.raises(ValueError, match="grouped SWAP"):
            audit(report, report, "stress")


def test_grouped_adjacent_accounting(report: dict[str, Any]) -> None:
    report["flags"].update(FQ_MPS_AUTO="1", FQ_MPS_GROUP_ADJACENT_REPORTS="auto")
    report["device"] = "NVIDIA A800"
    for row in report["results"]:
        row["fq_validation"] = dict(grouped_adjacent=0)
    validation = report["results"][-1]["fq_validation"]
    validation["grouped_adjacent"] = 66
    assert audit(report, report, "stress")["passed"]
    for bad in (True, -1, 1, 2, 67, None):
        validation["grouped_adjacent"] = bad
        with pytest.raises(ValueError, match="grouped adjacent"):
            audit(report, report, "stress")


def test_dense_sweeps_require_separate_fixed_evidence(report: dict[str, Any]) -> None:
    from benchmarks.mps_forward_audit import diagnose
    from benchmarks.mps_forward_parity import SUITES, SWEEP_CASES, gate_digest
    from benchmarks.mps_frozen_inputs import SHA256, SWEEP_SHA256, trial_gates

    assert "sweep" not in SUITES
    rows = report["results"][:len(SWEEP_CASES)]
    for case, row in zip(SWEEP_CASES, rows, strict=True):
        gates = trial_gates(case)
        row.update(
            case=asdict(case),
            gates=len(gates),
            gate_sha256=gate_digest(gates),
            capped_norm2=1.0,
        )
        for metric in row["metrics"].values():
            metric["capped"] = 1.0
    report.update(
        results=rows,
        suite="sweep",
        check_capped=True,
        input_archive_sha256=SWEEP_SHA256,
        summary=summary(rows, SWEEP_CASES),
    )
    assert diagnose(report)["target_met"]
    report["flags"]["cuq_cycle"] = "1"
    with pytest.raises(ValueError, match="fixed comparator"):
        diagnose(report)
    report["flags"].clear()
    report["input_archive_sha256"] = SHA256
    with pytest.raises(ValueError, match="archive"):
        diagnose(report)


def test_exact_routing_requires_wire_accounting(report: dict[str, Any]) -> None:
    from benchmarks.mps_forward_audit import diagnose
    from benchmarks.mps_forward_parity import ROUTING_CASES, SUITES, gate_digest
    from benchmarks.mps_frozen_inputs import ROUTING_SHA256, SHA256, trial_gates

    assert "routing" not in SUITES
    rows = []
    for case in ROUTING_CASES:
        gates = trial_gates(case)
        row = deepcopy(report["results"][0])
        original = sum(2 * (abs(w[1] - w[0]) - 1) for w, _ in gates if len(w) == 2)
        saved = 2 * (original // 4)
        row.update(
            case=asdict(case),
            gates=len(gates),
            gate_sha256=gate_digest(gates),
            capped_norm2=1.0,
            fq_validation=dict(saved_swaps=saved, swaps=original - saved),
        )
        for metric in row["metrics"].values():
            metric["capped"] = 1.0
        rows.append(row)
    report.update(
        results=rows,
        suite="routing",
        device="NVIDIA A800",
        flags={"FQ_MPS_AUTO": "1"},
        check_capped=True,
        input_archive_sha256=ROUTING_SHA256,
        summary=summary(rows, ROUTING_CASES),
    )
    assert diagnose(report)["target_met"]
    validation = rows[0]["fq_validation"]
    saved = validation["saved_swaps"]
    for bad in (True, -1, None, 4, saved + 2):
        validation["saved_swaps"] = bad
        with pytest.raises(ValueError, match="SWAP|exact routing"):
            diagnose(report)
    validation["saved_swaps"] = saved
    report["flags"]["cuq_cycle"] = "1"
    with pytest.raises(ValueError, match="fixed comparator"):
        diagnose(report)
    report["flags"].pop("cuq_cycle")
    report["input_archive_sha256"] = SHA256
    with pytest.raises(ValueError, match="archive"):
        diagnose(report)
