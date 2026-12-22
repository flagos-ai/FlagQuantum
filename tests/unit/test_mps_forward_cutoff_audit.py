"""Exercise the expanded cutoff protocol with genuine frozen GHZ tensors."""

import json
from pathlib import Path

import pytest
import torch

from benchmarks import mps_forward_cutoff_audit as audit
from benchmarks.mps_forward_repeats import expanded, site_digest


@pytest.fixture
def captures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    case = audit.CASES[0]
    monkeypatch.setattr(audit, "CASES", (case,))
    gates = audit.frozen_gates(case)
    sites = [s.cfloat() for s in expanded(case.wires, gates, torch.device("cpu"))]
    h = site_digest(sites)
    invalid = [s.clone() for s in sites]
    invalid[0].fill_(float("nan"))
    bad = site_digest(invalid)
    screen, timing = tmp_path / "screen", tmp_path / "timing"
    for root in (screen, timing):
        root.mkdir()
        torch.save(sites, root / f"0-{h}.pt")
    torch.save(invalid, screen / f"0-{bad}.pt")
    common = dict(
        device="NVIDIA A800",
        cu="26.12",
        torch="2.13",
        case=case.name,
        stop=None,
        sha=audit.SHA256,
    )
    roster = [(k, e) for k in audit.methods(None)[1:] for e in audit.CUTOFFS]
    sweep = [dict(k=k, eps=e, h=h, ms=1) for k, e in roster]
    sweep[-1]["h"] = bad
    sweep[-2] = dict(k=roster[-2][0], eps=roster[-2][1], error="Unavailable")
    screen_data = dict(
        **common, digest=audit.gate_digest(gates), token="a" * 64, rows=sweep
    )
    (screen / "case0.json").write_text(json.dumps(screen_data))
    arms = [("fq", None), *roster[:-2]]
    rows = []
    for j, order in enumerate(audit.schedule(0, len(arms))):
        for a in order:
            k, e = arms[a]
            ms = 100 if j == 0 else (2 if a == 0 else 4 if a == 3 else 6)
            rows.append(dict(k=k, eps=e, j=j, ms=ms, h=h))
    timed = dict(**common, token="b" * 64, flags=audit.POLICY, rows=rows)
    (timing / "case0.json").write_text(json.dumps(timed))
    return screen, timing


def test_fastest_qualified_cutoff(captures: tuple[Path, Path]) -> None:
    result = audit.audit(*captures)
    assert result["complete"] and result["comparison_passed"]
    assert result["geomean_speedup"] == 2
    assert (
        not result["release_gate_allowed"] and not result["scalability_claim_allowed"]
    )
    (row,) = result["results"]
    assert row["best"]["eps"] == 1e-7 and row["best"]["k"] == "gesvd"
    assert [x["error"] for x in row["screen"] if "error" in x] == [
        "Unavailable",
        "Nonfinite site tensor",
    ]


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "dropped",
        "order",
        "warmup",
        "elapsed",
        "runtime",
        "policy",
        "payload",
        "screen",
    ],
)
def test_invalid_capture_withholds_speedup(
    captures: tuple[Path, Path], fault: str
) -> None:
    screen, timing = captures
    path = (screen if fault == "screen" else timing) / "case0.json"
    data = json.loads(path.read_text())
    rows = data["rows"]
    if fault == "missing":
        path.unlink()
    elif fault == "dropped":
        data["rows"] = [r for r in rows if r["eps"] != 1e-7]
    elif fault == "order":
        rows[1], rows[2] = rows[2], rows[1]
    elif fault == "warmup":
        rows[0]["h"] = "f" * 64
    elif fault == "elapsed":
        rows[-1]["ms"] = True
    elif fault == "runtime":
        data["cu"] = "other"
    elif fault == "policy":
        data["flags"].pop("FQ_MPS_PAIR_GRAPH")
    elif fault == "payload":
        torch.save([], next(timing.glob("*.pt")))
    else:
        rows.pop()
    if fault != "missing":
        path.write_text(json.dumps(data))
    result = audit.audit(*captures)
    assert not result["complete"] and not result["comparison_passed"]
    assert result["geomean_speedup"] is None
    assert result["results"][0]["error"]


def test_screen_to_timing_plan(captures: tuple[Path, Path]) -> None:
    from benchmarks.mps_forward_cutoff_capture import _plan

    screen, timing = captures
    capture = json.loads((timing / "case0.json").read_text())
    assert _plan(screen, 0, None, capture) == [
        (r["j"], (r["k"], r["eps"])) for r in capture["rows"]
    ]
    assert len(_plan(None, 14, 24, capture)) == 32


def test_cycle_preserves_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks import mps_forward_driver_capture as driver

    calls = []
    intermediate = [torch.ones(1, dtype=torch.complex64)]

    def run(case, ops, key, check, *, abs_cutoff, initial=None):
        calls.append((case.cap, len(ops), key, check, abs_cutoff, initial))
        return 1.5, intermediate

    monkeypatch.setattr(driver, "run_cuquantum", run)
    case = driver.CASES[14]
    ms, _ = driver._run(case, "cycle_gesvd", 2, None, [None] * 3, abs_cutoff=1e-7)
    assert ms == 3.0
    assert calls == [
        (4, 2, "gesvd", True, 1e-7, None),
        (case.cap, 1, "gesvd", True, 1e-7, intermediate),
    ]
