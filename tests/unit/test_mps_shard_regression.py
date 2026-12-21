"""Paired forward comparisons must preserve all workloads and iterations."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from benchmarks import mps_shard_regression as regression
from benchmarks.mps_strong_scaling import CASES, Row

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def _groups() -> list[Row]:
    return [
        dict(
            passed=True,
            paired=[
                dict(
                    implementation=method,
                    median_ms=duration,
                    samples_ms=[duration] * 5,
                    rank_ownership=[
                        dict(
                            host_token="node",
                            device_token=str(i),
                            samples_ms=[duration] * 5,
                        )
                        for i in range(2)
                    ],
                    cuquantum_mps={"version": "test"},
                )
                for method, duration in (
                    ("old", 100),
                    ("new", 105),
                    ("new", 105),
                    ("old", 100),
                )
            ],
        )
        for _ in CASES
    ]


def _compare(groups: list[Row]) -> Row:
    return regression.paired_regression(
        groups, world=2, baseline="old", candidate="new"
    )


def test_pooled_samples_and_regression_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    check = Mock()
    monkeypatch.setattr(regression, "_check", check)
    groups = _groups()
    result = _compare(groups)
    assert check.call_count == 12
    for i, call in enumerate(check.call_args_list):
        case, block = divmod(i, 4)
        runs = groups[case]["paired"]
        assert call.args[0] is runs[block] and call.args[3] is runs[0]
        assert call.args[1:3] == (CASES[case], 2)
    assert result["passed"] and not result["release_gate_allowed"]
    # Both block medians average to 104, but the pooled median is 108.
    a, b = groups[2]["paired"][1:3]
    a.update(samples_ms=[100, 100, 100, 108, 108], median_ms=100)
    b.update(samples_ms=[108] * 5, median_ms=108)
    result = _compare(groups)
    assert result["failed"] == [CASES[2].name] and not result["passed"]
    assert result["results"][2]["ratio"] == pytest.approx(1.08)


@pytest.mark.parametrize(
    "mutation",
    ["order", "version", "device", "settings", "samples", "missing", "failed"],
)
def test_incomparable_blocks_rejected(
    monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    monkeypatch.setattr(regression, "_check", Mock())
    groups = _groups()
    row = groups[-1]["paired"][1]
    if mutation == "order":
        row["implementation"] = "old"
    elif mutation == "version":
        row["cuquantum_mps"]["version"] = "different"
    elif mutation == "device":
        row["rank_ownership"].reverse()
    elif mutation == "settings":
        for run in groups[-1]["paired"]:
            run["shard_streams"] = True
    elif mutation == "samples":
        row["samples_ms"].pop()
    elif mutation == "missing":
        groups.pop()
    else:
        groups[-1]["passed"] = False
    with pytest.raises(ValueError):
        _compare(groups)


def test_real_validation_required() -> None:
    groups = _groups()
    groups[0]["paired"][0].pop("cuquantum_mps")
    with pytest.raises(ValueError, match="cuQuantum"):
        _compare(groups)
    with pytest.raises(ValueError, match="Distinct"):
        regression.paired_regression(groups, world=2, baseline="old", candidate="old")


@pytest.mark.parametrize(
    "switch",
    [
        "batch_single_eigh",
        "fused_report",
        "full_balance",
        "narrow_jacobi",
        "controlled_projection",
        "fast_sweep",
        "deferred_sweep",
        "narrow_sweep",
        "long_sweep",
        "compact_gates",
        "edge_graphs",
        "edge_layers",
        "packed_sites",
        "bucket_graphs",
        "linked_projection",
        "defer_sends",
        "direct_p2p",
        "gram_graphs",
        "refine_projection",
    ],
)
def test_comparison_is_explicit_and_fixes_every_other_mode(monkeypatch, switch):
    check = Mock()
    monkeypatch.setattr(regression, "_check", check)
    groups = _groups()
    for group in groups:
        for row in group["paired"]:
            row[switch] = row["implementation"] == "new"
    with pytest.raises(ValueError, match="changed devices"):
        _compare(groups)

    def compare():
        return regression.paired_regression(
            groups,
            world=2,
            baseline="old",
            candidate="new",
            compare_single_eigh=switch == "batch_single_eigh",
            compare_fused_report=switch == "fused_report",
            compare_refine_projection=switch == "refine_projection",
            compare_narrow_jacobi=switch == "narrow_jacobi",
            compare_controlled_projection=switch == "controlled_projection",
            compare_fast_sweep=switch == "fast_sweep",
            compare_deferred_sweep=switch == "deferred_sweep",
            compare_narrow_sweep=switch == "narrow_sweep",
            compare_long_sweep=switch == "long_sweep",
            compare_compact_gates=switch == "compact_gates",
            compare_edge_graphs=switch == "edge_graphs",
            compare_edge_layers=switch == "edge_layers",
            compare_packed_sites=switch == "packed_sites",
            compare_bucket_graphs=switch == "bucket_graphs",
            compare_linked_projection=switch == "linked_projection",
            compare_defer_sends=switch == "defer_sends",
            compare_direct_p2p=switch == "direct_p2p",
            compare_gram_graphs=switch == "gram_graphs",
            compare_full_balance=switch == "full_balance",
        )

    check.reset_mock()
    assert compare()["passed"] and check.call_count == 12
    for call in check.call_args_list:
        assert call.args[0][switch] is call.args[3][switch]
    altered = groups[1]["paired"][2]
    altered[switch] = False
    with pytest.raises(ValueError, match="sequence"):
        compare()
    altered[switch] = True
    altered["outward_splits"] = True
    with pytest.raises(ValueError, match="changed devices"):
        compare()
