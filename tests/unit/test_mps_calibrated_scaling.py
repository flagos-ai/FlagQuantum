"""Audit calibrated strong-scaling arithmetic and evidence requirements."""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest

from benchmarks import mps_calibrated_scaling as calibrated
from benchmarks.mps_strong_scaling import CASES

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def _row(world: int, index: int, *, calibrated_layout: bool = False) -> dict[str, Any]:
    medians = {
        1: (100, 200, 300),
        2: (60, 120, 180),
        4: (30, 60, 90),
        8: (100, 50, 40),
    }
    row: dict[str, Any] = {
        "world_size": world,
        "cuquantum_mps": {"passed": True},
        "cost_floor": 0.35,
        "edge_sites": 5 if calibrated_layout and index else 0,
        "median_ms": float(medians[world][index]),
    }
    if calibrated_layout:
        row.update(
            placement_plan_sha256="a" * 64,
            requested_cost_floor=0.35,
            placement_calibrated=bool(index),
        )
    return row


def _reports() -> list[list[dict[str, Any]]]:
    reports = []
    for world in (1, 2, 4, 8):
        reports.append(
            [
                _row(world, index, calibrated_layout=world >= 4)
                for index in range(len(CASES))
            ]
        )
    return reports


def test_audit_uses_rank_one_baseline_and_records_targets(monkeypatch):
    confirmations = []
    checks = []
    monkeypatch.setattr(
        calibrated,
        "_confirm",
        lambda world, evidence, report: confirmations.append((world, evidence)),
    )
    monkeypatch.setattr(
        calibrated,
        "_check",
        lambda row, case, world, base: checks.append((row, case, world, base)),
    )
    verified = []
    monkeypatch.setattr(
        calibrated, "_verify_frozen_shards", lambda reports: verified.append(reports)
    )

    evidence = [
        ("calibration4", "plan4", "replay4"),
        ("calibration8", "plan8", "replay8"),
    ]
    output = calibrated.audit(_reports(), evidence)

    assert [world for world, _ in confirmations] == [4, 8]
    assert confirmations == [(4, evidence[0]), (8, evidence[1])]
    assert len(checks) == len(CASES) * 4
    assert verified == [_reports()]
    for offset, case in enumerate(CASES):
        row, checked_case, world, reference = checks[offset]
        assert checked_case == case
        assert world == 1
        assert row["median_ms"] == reference["median_ms"] == float(100 * (offset + 1))
    eighth = output[9:]
    assert [row["world_size"] for row in eighth] == [8, 8, 8]
    assert [row["target_met"] for row in eighth] == [False, False, True]
    assert eighth[0]["speedup"] == pytest.approx(1.0)
    assert eighth[1]["efficiency"] == pytest.approx(0.5)
    assert eighth[2]["efficiency"] == pytest.approx(0.9375)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("evidence", "Expected consecutive"),
        ("paired", "Expected a separate run"),
        ("default", "Use the default cuts"),
    ],
)
def test_audit_rejects_incomplete_or_incomparable_evidence(
    monkeypatch, mutation, message
):
    monkeypatch.setattr(calibrated, "_confirm", lambda world, evidence, report: None)
    monkeypatch.setattr(calibrated, "_check", lambda *args: None)
    monkeypatch.setattr(calibrated, "_verify_frozen_shards", lambda reports: None)
    reports = _reports()
    evidence = [
        ("calibration4", "plan4", "replay4"),
        ("calibration8", "plan8", "replay8"),
    ]
    if mutation == "evidence":
        evidence = evidence[:1]
    elif mutation == "paired":
        reports[2][0]["paired"] = []
    else:
        reports[1][0].update(cost_floor=0.5)
    with pytest.raises(ValueError, match=message):
        calibrated.audit(reports, evidence)


def test_main_fails_when_any_registered_size_misses(monkeypatch, capsys, tmp_path):
    report = tmp_path / "report.json"
    report.write_text("[]\n", encoding="utf-8")
    monkeypatch.setattr(
        calibrated,
        "audit",
        lambda reports, evidence, partial=False: [{"target_met": False}],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["mps_calibrated_scaling", *([str(report)] * 4), "--partial"],
    )
    with pytest.raises(SystemExit) as error:
        calibrated.main()
    assert error.value.code == 1
    assert json.loads(capsys.readouterr().out) == [{"target_met": False}]


def test_rejected_candidate_requires_unbound_default_fallback():
    chosen = {"cost_floor": 0.35, "edge_sites": 5, "confirmed": False}
    fallback = {"cost_floor": 0.35, "edge_sites": 0}
    assert calibrated._placement_policy(fallback, chosen) == ((0.35, 0), False)

    bound = {
        "cost_floor": 0.35,
        "edge_sites": 5,
        "placement_plan_sha256": "a" * 64,
        "requested_cost_floor": 0.35,
        "placement_calibrated": True,
    }
    with pytest.raises(ValueError, match="Unconfirmed placement change"):
        calibrated._placement_policy(bound, chosen)


def test_confirmed_candidate_requires_complete_plan_binding():
    chosen = {"cost_floor": 0.35, "edge_sites": 5, "confirmed": True}
    assert calibrated._placement_policy(
        {
            "cost_floor": 0.35,
            "edge_sites": 5,
            "placement_plan_sha256": "a" * 64,
            "requested_cost_floor": 0.35,
            "placement_calibrated": True,
        },
        chosen,
    ) == ((0.35, 5), True)
    with pytest.raises(ValueError, match="Unbound placement plan"):
        calibrated._placement_policy(
            {
                "cost_floor": 0.35,
                "edge_sites": 5,
                "placement_plan_sha256": "a" * 64,
                "requested_cost_floor": 0.35,
                "placement_calibrated": False,
            },
            chosen,
        )
