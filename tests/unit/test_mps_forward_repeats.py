"""Keep repeated forward evidence bound to the input, order and outputs."""

import json

import pytest
import torch

from benchmarks import mps_forward_repeat_capture as capture
from benchmarks import mps_forward_repeats as repeat

pytestmark = pytest.mark.unit


def info():
    return {
        k: dict(
            key=k,
            pid=i + 1,
            device="NVIDIA A800-SXM4-80GB",
            token="a" * 64,
            source_sha256=str(i) * 64,
            torch="2.13",
            flags=repeat.FLAGS.copy()
            if i == 0
            else dict(repeat.FLAGS, FQ_MPS_PRECISE_FORWARD="auto"),
        )
        for i, k in enumerate(repeat.KEYS)
    }


def save(path, data):
    path.write_text(json.dumps(data))


def rows(block, gates, h):
    return [
        dict(
            block=block,
            i=0,
            j=j,
            key=key,
            digest=gates,
            hashes=[h, h],
            ms=[999.0, 999.0] if j == 0 else [1.0, 1.0],
            peaks=[1, 1],
        )
        for j in range(5)
        for key in (repeat.KEYS if (j + block) % 2 == 0 else repeat.KEYS[::-1])
    ]


@pytest.fixture
def sample(tmp_path, monkeypatch):
    case = repeat.CASES[0]
    monkeypatch.setattr(repeat, "CASES", (case,))
    gates = repeat.frozen_gates(case)
    sites = [
        s.to(torch.complex64)
        for s in repeat.expanded(case.wires, gates, torch.device("cpu"))
    ]
    digest = repeat.site_digest(sites)
    torch.save(sites, tmp_path / f"0-{digest}.pt")
    save(tmp_path / "meta.json", info())
    for b in range(repeat.BLOCKS):
        save(tmp_path / f"{b}-0.json", rows(b, repeat.gate_digest(gates), digest))
    return tmp_path


def test_repeats_validate_and_isolate_regressions(sample):
    result = repeat.audit(sample)
    assert result["passed"] and result["geomean_speedup"] == 1
    assert (
        not result["release_gate_allowed"] and not result["scalability_claim_allowed"]
    )
    case = result["results"][0]
    assert len(case["blocks"]) == 4 and case["auto_ms"] == 1
    path = sample / "2-0.json"
    data = json.loads(path.read_text())
    for row in data:
        if row["key"] == "auto":
            row["ms"] = [1.06, 1.06]
    save(path, data)
    result = repeat.audit(sample)
    assert result["accuracy_complete"] and not result["passed"]
    case = result["results"][0]
    assert (
        case["ratio"] == 1 and case["slow_blocks"] == 1 and case["worst_ratio"] == 1.06
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("i", False),
        ("digest", "b" * 64),
        ("key", "auto"),
        ("hashes", ["../x", "a" * 64]),
        ("ms", [True, 1]),
        ("ms", [1, float("nan")]),
        ("ms", [0, 1]),
        ("peaks", [0, 1]),
    ],
)
def test_bad_warmup_rejected(field, value):
    data = rows(0, "g", "a" * 64)
    data[0][field] = value
    with pytest.raises(ValueError):
        repeat.block(data, 0, 0, "g")


@pytest.mark.parametrize(
    "field,value",
    [
        ("token", "b" * 64),
        ("source_sha256", "x"),
        ("flags", {}),
        ("torch", "other"),
        ("pid", 1),
    ],
)
def test_metadata(field, value):
    data = info()
    data["auto"][field] = value
    with pytest.raises(ValueError):
        repeat.metadata(data)


def test_missing_trial_or_malformed_file_is_reported(sample):
    for corrupt in (False, True):
        if corrupt:
            next(sample.glob("*.pt")).write_bytes(b"")
        else:
            path = sample / "1-0.json"
            original = path.read_bytes()
            path.unlink()
        result = repeat.audit(sample)
        assert not result["passed"] and result["geomean_speedup"] is None
        assert "error" in result["results"][0]
        if not corrupt:
            path.write_bytes(original)


def test_wrong_warmup_state_cannot_be_ignored(sample):
    path = sample / "3-0.json"
    data = json.loads(path.read_text())
    bad = [torch.tensor([1, 0], dtype=torch.complex64).reshape(1, 2, 1)] * repeat.CASES[
        0
    ].wires
    h = repeat.site_digest(bad)
    torch.save(bad, sample / f"0-{h}.pt")
    data[0]["hashes"][0] = h
    save(path, data)
    report = repeat.audit(sample)
    assert not report["accuracy_complete"] and not report["passed"]
    assert report["results"][0]["accuracy"]["direct_error"] > 0.1


def test_guard_rejects_external_process(monkeypatch):
    monkeypatch.setattr(capture.subprocess, "check_output", lambda *a, **k: "41\n42\n")
    capture._exclusive("0", {41, 42})
    with pytest.raises(RuntimeError, match="Exclusive"):
        capture._exclusive("0", {41})


def test_source_identity_tracks_catalog(tmp_path):
    for folder in ("mps", "kernels/triton/mps", "kernels/catalog"):
        path = tmp_path / "flagquantum/simulation" / folder
        path.mkdir(parents=True)
        (path / "stub.py").write_text("a=1")
    before = capture._source_hash(tmp_path)
    (tmp_path / "flagquantum/simulation/kernels/catalog/stub.py").write_text("a=2")
    assert capture._source_hash(tmp_path) != before


def test_pair_graph_projection_requires_explicit_matching_audit(sample):
    policy = repeat.worker_flags("auto", pair_graph_projection=True)
    assert policy == dict(
        info()["auto"]["flags"], FQ_MPS_PAIR_GRAPH="1", FQ_MPS_LOCAL_PROJECTION_32="1"
    )
    assert repeat.worker_flags("old", pair_graph_projection=True) == repeat.FLAGS
    with pytest.raises(ValueError, match="flags"):
        repeat.audit(sample, pair_graph_projection=True)
    records = info()
    records["auto"]["flags"] = policy
    save(sample / "meta.json", records)
    assert repeat.audit(sample, pair_graph_projection=True)["passed"]
    with pytest.raises(ValueError, match="flags"):
        repeat.audit(sample)
    for key in ("FQ_MPS_PAIR_GRAPH", "FQ_MPS_LOCAL_PROJECTION_32"):
        for worker in ("auto", "old"):
            data = info()
            data["auto"]["flags"] = policy.copy()
            data[worker]["flags"][key] = "0"
            with pytest.raises(ValueError, match="flags"):
                repeat.metadata(data, pair_graph_projection=True)
