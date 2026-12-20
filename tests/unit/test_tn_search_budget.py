"""Check the paired search benchmark without asserting a speed ratio."""

import math

import pytest

pytestmark = pytest.mark.unit


def test_paired_search_records_work_and_width() -> None:
    ctg = pytest.importorskip("cotengra")
    if ctg.__version__ != "0.8.3":
        pytest.skip("requires the pinned 0.8.3 reference")
    from benchmarks.runners.tn import benchmark_planning_vs_cotengra as bench

    spec = next(item for item in bench.make_workloads() if item.kind == "hyper")
    samples = bench.measure_budgeted_search(spec, 0.002, repeats=2)
    assert [row["backend"] for row in samples] == [
        "native",
        "reference",
        "reference",
        "native",
    ]
    for row in samples:
        assert 0 < row["trials"] <= row["trial_limit"]
        assert row["elapsed_seconds"] > 0
        assert row["flops"] > 0
        assert row["width_log2"] == pytest.approx(math.log2(row["peak_elements"]))
