"""Fixed MPS regression reports must preserve failures and incomplete coverage."""

from copy import deepcopy

import pytest

from benchmarks import mps_mutable_regression as regression

pytestmark = pytest.mark.unit


def sample():
    return dict(
        environment={"device_token": "gpu0"},
        controls=False,
        gesvdr=True,
        strict_speedup=2.0,
        rows=[
            dict(
                case="test",
                variant=v,
                passed=True,
                direct=dict(aligned=True, speedup=2.0),
                speedup=2.0,
                medians_ms={"graph": 100.0},
            )
            for v in (0, 1)
        ],
        jobs=[
            dict(
                case="test",
                direct=dict(aligned=True, speedup=2.0),
                speedup=2.0,
                with_build_ms={"graph": 200.0},
            )
        ],
    )


def test_all_latencies_screened_even_without_anchor():
    a = sample()
    b = deepcopy(a)
    b["rows"][0]["medians_ms"]["graph"] = 105.0
    assert regression._compare(a, b)["targets_met"]
    b["rows"][1].update(speedup=None, medians_ms={"graph": 105.01})
    b["jobs"][0]["with_build_ms"]["graph"] = 210.01
    b["strict_speedup"] = None
    result = regression._compare(a, b)
    assert not result["targets_met"] and not result["release_gate_allowed"]
    assert result["rows"]["scored"] == 1
    assert result["rows"]["regressions"] == result["jobs"]["regressions"] == 1
    assert result["issues"][0]["flags"] == ["candidate_unscored", "regression"]


def test_execution_failure_preserved():
    a = sample()
    b = deepcopy(a)
    a["rows"][0]["passed"] = False
    b["rows"][1] = dict(
        case="test", variant=1, errors={"gesvdr": "unsupported"}, speedup=None
    )
    b["strict_speedup"] = None
    result = regression._compare(a, b)
    assert not result["targets_met"]
    assert result["issues"][0]["flags"] == ["baseline_accuracy"]
    assert result["issues"][1]["ratio"] is None
    assert "candidate_error" in result["issues"][1]["flags"]


@pytest.mark.parametrize(
    "change", [dict(controls=True), dict(gesvdr=False), dict(environment={})]
)
def test_mismatched_series(change):
    with pytest.raises(ValueError):
        regression._compare(sample(), dict(sample(), **change))


def test_same_capture_cannot_be_its_own_baseline(monkeypatch):
    monkeypatch.setattr(
        regression, "_protocol", lambda folder: ({"gesvdr": True}, {"same", folder})
    )
    with pytest.raises(ValueError, match="reused"):
        regression.compare("a", "b")


def test_anchor_cannot_mask_a_faster_driver():
    a = sample()
    b = deepcopy(a)
    b["rows"][1]["direct"] = dict(aligned=False, speedup=None)
    result = regression._compare(a, b)
    assert result["direct_speedup"] is None and not result["targets_met"]
    b["rows"][1]["direct"] = dict(aligned=True, speedup=0.5)
    result = regression._compare(a, b)
    assert result["direct_speedup"] == 1.0 and not result["targets_met"]


@pytest.mark.parametrize("enabled", [False, True])
def test_regression_recovers_optional_graph_flags(tmp_path, enabled):
    import hashlib
    import json

    import torch

    flags = (
        dict(sweep_peak=True, retry_invalid=True, fuse_layout=True) if enabled else {}
    )
    file = tmp_path / (regression.WIDE_PAIRS[0][1].name + ".pt")
    torch.save(dict(wide=True, **flags), file)
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    (tmp_path / "rows.jsonl").write_text(
        "".join(
            json.dumps(dict(name=c.name, sha256=digest)) + "\n"
            for _, c in regression.WIDE_PAIRS
        )
    )
    options, _ = regression._protocol(tmp_path)
    assert options["retry_invalid"] is enabled and options["sweep_peak"] is enabled
    assert options["fuse_layout"] is enabled


def test_independent_anchor_blocks_release_even_when_methods_agree():
    candidate = sample()
    candidate["rows"][0]["anchor_delta"] = 1.1e-5
    candidate["rows"][1]["direct"]["anchored"] = False
    result = regression._compare(sample(), candidate)
    assert not result["targets_met"]
    assert [issue["flags"] for issue in result["issues"]] == [
        ["candidate_anchor"],
        ["candidate_direct_anchor"],
    ]
