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
