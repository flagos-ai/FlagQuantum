"""Ensure timing evidence covers both orders and every output."""

import pytest

from benchmarks.mps_double_bucket_audit import ARCHIVE, POLICY, audit_toggle, summarize
from benchmarks.mps_forward_repeats import CASES

pytestmark = pytest.mark.unit


def example(i):
    name = CASES[i].name
    rows = []
    refs = []
    for k in (0, 1):
        fq = dict(
            k="fq", passed=True, direct=0, physical_error=0, norm_error=0, h=str(k) * 64
        )
        refs.append(dict(case=name, fq_passed=True, errors=[fq]))
    for j in range(14):
        for offset in (0, 1):
            k = (i + j + offset) % 2
            rows.append(
                dict(
                    k=k,
                    j=j,
                    ms=999 if j < 2 else 20 + k,
                    h=str(k) * 64,
                    allocated=20,
                    peak=30 + k,
                )
            )
    return (
        dict(
            case=name,
            sha=ARCHIVE,
            flags=POLICY.copy(),
            device="NVIDIA A800-SXM4-80GB",
            torch="2.13.0+cu130",
            rows=rows,
        ),
        tuple(refs),
    )


def test_limit_and_coverage():
    rows = [audit_toggle(i, *example(i)) for i in range(len(CASES))]
    assert rows[0]["incremental_peak_bytes"] == [10, 11]
    assert rows[0]["base_ms"] == 20 and rows[0]["batch_ms"] == 21
    assert not summarize(rows)["slow_cases"]
    with pytest.raises(ValueError, match="Case order"):
        summarize(rows[:-1])
    capture, refs = example(0)
    for row in capture["rows"]:
        if row["k"]:
            row["ms"] = 21.01
    rows[0] = audit_toggle(0, capture, refs)
    assert summarize(rows)["slow_cases"] == [CASES[0].name]


@pytest.mark.parametrize(
    "field,value",
    [("ms", float("nan")), ("peak", 19), ("j", 2), ("k", 0), ("h", "0" * 64)],
)
def test_invalid_warmup(field, value):
    capture, refs = example(1)
    capture["rows"][0][field] = value
    with pytest.raises(ValueError):
        audit_toggle(1, capture, refs)


def test_reject_different_reference_and_missing_pair():
    capture, refs = example(0)
    refs[0]["errors"][0]["direct"] = 1.1e-11
    with pytest.raises(ValueError, match="Unqualified reference"):
        audit_toggle(0, capture, refs)
    capture, refs = example(0)
    capture["rows"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        audit_toggle(0, capture, refs)
