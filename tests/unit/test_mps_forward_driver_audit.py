import json

import pytest
import torch

import benchmarks.mps_forward_driver_audit as audit
import benchmarks.mps_forward_driver_capture as capture
import benchmarks.mps_forward_repeats as repeat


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
