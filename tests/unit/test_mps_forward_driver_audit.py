import json

import pytest
import torch

import benchmarks.mps_forward_crossover_audit as crossover
import benchmarks.mps_forward_driver_audit as audit
import benchmarks.mps_forward_driver_capture as capture
import benchmarks.mps_forward_repeats as repeat
from benchmarks.mps_forward_crossover import orders


@pytest.fixture
def screen(tmp_path, monkeypatch):
    case = audit.CASES[0]
    monkeypatch.setattr(audit, "CASES", (case,))
    path = tmp_path / "case0"
    path.mkdir()
    (path / "done").touch()
    common = dict(device="NVIDIA A800-SXM4-80GB", cu="26.12.0", torch="2.13")
    meta = dict(
        **common,
        flags=capture.FORWARD,
        schema=capture.SCHEMA,
        input_sha256=audit.SHA256,
        token="a" * 64,
        source_sha256="b" * 64,
    )
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    gates = audit.frozen_gates(case)
    sites = [
        s.to(torch.complex64)
        for s in repeat.expanded(case.wires, gates, torch.device("cpu"))
    ]
    h = repeat.site_digest(sites)
    torch.save(sites, path / f"{h}.pt")
    raw = dict(
        **common,
        i=0,
        stop=None,
        digest=audit.gate_digest(gates),
        rows=[dict(k=k, ms=1, h=h) for k in capture.methods(None)],
    )
    (path / "data.json").write_text(json.dumps(raw))
    return tmp_path


def change(folder, edit):
    path = folder / "case0" / "data.json"
    raw = json.loads(path.read_text())
    edit(raw)
    path.write_text(json.dumps(raw))


def test_driver_screen(screen):
    result = audit.audit(screen)
    assert result["passed"] and not result["release_gate_allowed"]
    assert result["results"][0]["paired"] == ["gesvd", "gesvdj", "gesvdp", "gesvdr"]
    with pytest.raises(ValueError):
        audit.audit(screen, historical=True)
    (screen / "meta.json").unlink()
    assert audit.audit(screen, historical=True)["passed"]
    with pytest.raises(FileNotFoundError):
        audit.audit(screen)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(digest="0" * 64),
        lambda d: d.update(stop=0),
        lambda d: d.update(torch="other"),
        lambda d: d["rows"].pop(),
        lambda d: d["rows"][0].update(ok=True),
        lambda d: d["rows"][1].update(ms=True),
        lambda d: d["rows"][2].update(error=""),
        lambda d: d["rows"][3].update(h="f" * 64),
    ],
)
def test_reject_invalid_capture(screen, edit):
    change(screen, edit)
    result = audit.audit(screen)
    assert not result["passed"] and result["results"][0]["error"]


@pytest.mark.parametrize("index", [0, 1])
def test_keep_other_scores_on_error(screen, index):
    def fail(d):
        d["rows"][index] = dict(k=d["rows"][index]["k"], error="unsupported")

    change(screen, fail)
    result = audit.audit(screen)["results"][0]
    assert len(result["eligible"]) == 4 - index
    assert result["paired"] == (result["eligible"] if index else [])
    assert result["rows"][index]["error"] == "unsupported"


@pytest.mark.parametrize("scale", [0, 1.001])
def test_reject_bad_norm_even_if_direction_matches(screen, scale):
    folder = screen / "case0"
    sites = torch.load(next(folder.glob("*.pt")), weights_only=True)
    sites[0] *= scale
    h = repeat.site_digest(sites)
    torch.save(sites, folder / f"{h}.pt")
    change(screen, lambda d: d["rows"][1].update(h=h))
    result = audit.audit(screen)["results"][0]
    assert result["passed"] and "gesvd" not in result["eligible"]


def test_segmented_driver(monkeypatch):
    calls = []
    mid = [torch.ones(1)]

    def run(case, operands, driver, prebuilt, initial=None):
        calls.append((case.cap, len(operands), driver, prebuilt, initial))
        return 1, mid

    monkeypatch.setattr(capture, "run_cuquantum", run)
    case = audit.CASES[14]
    assert len(capture.methods(2)) == 9
    elapsed, _ = capture._run(case, "cycle_gesvd", 2, None, [None] * 3)
    assert elapsed == 2
    assert calls == [(4, 2, "gesvd", True, None), (case.cap, 1, "gesvd", True, mid)]


@pytest.fixture
def comparison(screen, tmp_path, monkeypatch):
    monkeypatch.setattr(crossover, "CASES", audit.CASES)
    qualification = audit.audit(screen)
    meta = qualification["metadata"]
    sess = {}
    for pid, k in enumerate(["old", "auto", "cu"], 1):
        worker = dict(
            key=k, pid=pid, **{f: meta[f] for f in ("device", "torch", "token")}
        )
        if k == "cu":
            worker["cu"] = meta["cu"]
        else:
            worker["flags"] = repeat.FLAGS if k == "old" else meta["flags"]
        sess[k] = worker
    root = tmp_path / "comparison"
    root.mkdir()
    (root / "session0.json").write_text(json.dumps(sess))
    item = qualification["results"][0]
    h = item["rows"][0]["h"]
    (root / f"0-{h}.pt").write_bytes((screen / "case0" / f"{h}.pt").read_bytes())
    rows = []
    for j, order in enumerate(orders(tuple(item["eligible"]))):
        for arm in order:
            r = dict(j=j, i=0, digest=item["digest"], arm=arm)
            if arm in repeat.KEYS:
                r.update(
                    key=arm, hashes=[h, h], ms=[1, 1], samples=[{}, {}], peaks=[12, 11]
                )
            else:
                r.update(
                    key="cu",
                    rows=[dict(k=arm, h=h, ms=2 if arm == "gesvdr" else 3)] * 2,
                )
            rows.append(r)
    (root / "b0-0.json").write_text(json.dumps(dict(session=0, rows=rows)))
    return root, qualification


def test_crossover_validates_every_driver(comparison):
    root, qualification = comparison
    report = crossover.audit(root, 0, qualification)
    assert report["block_passed"] and report["geomean_speedup"] == 2
    assert report["results"][0]["timing"]["all_samples"]["winner"] == "gesvdr"
    assert (
        not report["release_gate_allowed"] and not report["scalability_claim_allowed"]
    )


@pytest.mark.parametrize(
    "edit",
    [
        lambda rows: rows.pop(),
        lambda rows: rows[0].update(digest="1" * 64),
        lambda rows: rows[1].update(arm="old"),
        lambda rows: rows[2]["rows"][0].update(error="runtime failure"),
        lambda rows: rows[2]["rows"][0].update(k="gesvdr"),
        lambda rows: rows[2]["rows"][0].update(h="a" * 64),
        lambda rows: rows[3]["rows"][0].update(ms=False),
        lambda rows: rows[0].update(peaks=[1]),
    ],
)
def test_crossover_no_partial_aggregate(comparison, edit):
    root, qualification = comparison
    path = root / "b0-0.json"
    doc = json.loads(path.read_text())
    edit(doc["rows"])
    path.write_text(json.dumps(doc))
    report = crossover.audit(root, 0, qualification)
    assert not report["paired"] and report["geomean_speedup"] is None
    assert report["results"][0]["error"]


def test_crossover_session_identity(comparison):
    root, qualification = comparison
    path = root / "session0.json"
    data = json.loads(path.read_text())
    data["cu"]["token"] = "f" * 64
    path.write_text(json.dumps(data))
    assert not crossover.audit(root, 0, qualification)["paired"]


def test_crossover_reports_regression(comparison):
    root, qualification = comparison
    path = root / "b0-0.json"
    data = json.loads(path.read_text())
    for r in data["rows"]:
        if r["key"] == "auto":
            r["ms"] = [1.06, 1.06]
    path.write_text(json.dumps(data))
    report = crossover.audit(root, 0, qualification)
    assert report["geomean_speedup"] > 1.5 and not report["block_passed"]
    assert report["regressions"] == [audit.CASES[0].name]
