"""Exercise the entire crossover plan on an exact frozen GHZ state."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks import mps_forward_crossover_audit as audit
from benchmarks import mps_forward_crossover_series as series
from benchmarks.mps_forward_crossover import BURSTS, orders
from benchmarks.mps_forward_parity import expanded, gate_digest
from benchmarks.mps_forward_repeats import FLAGS, site_digest
from benchmarks.mps_frozen_inputs import frozen_gates

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


@pytest.fixture
def capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[Path], dict[str, Any]]:
    case = series.CASES[0]
    for module in (series, audit):
        monkeypatch.setattr(module, "CASES", (case,))
    gates = frozen_gates(case)
    state = [
        s.to(torch.complex64) for s in expanded(case.wires, gates, torch.device("cpu"))
    ]
    digest = gate_digest(gates)
    h = site_digest(state)
    identity = dict(device="NVIDIA A800", torch="test", token="a" * 64)
    flags = dict(FLAGS, FQ_MPS_PRECISE_FORWARD="auto")
    workers = dict(
        old=dict(identity, key="old", pid=1, flags=FLAGS),
        auto=dict(identity, key="auto", pid=2, flags=flags),
        cu=dict(identity, key="cu", pid=3, cu="test"),
    )
    drivers = ["gesvd", "gesvdj"]
    selected = dict(
        case=case.name, passed=True, eligible=drivers, paired=drivers, digest=digest
    )
    folders = []
    for b, n in enumerate(BURSTS):
        folder = tmp_path / str(b)
        folders.append(folder)
        folder.mkdir()
        torch.save(state, folder / f"0-{h}.pt")
        (folder / "session0.json").write_text(json.dumps(workers))
        rows = []
        for j, order in enumerate(orders(tuple(drivers))):
            for arm in order:
                t = (1 + b) * {"old": 1, "auto": 1, "gesvd": 3, "gesvdj": 2}[arm]
                row = dict(i=0, j=j, arm=arm, digest=digest)
                if arm in drivers:
                    row.update(key="cu", rows=[dict(k=arm, ms=t, h=h)] * n)
                else:
                    row.update(
                        key=arm,
                        ms=[t] * n,
                        hashes=[h] * n,
                        peaks=[1] * n,
                        samples=[{}] * n,
                    )
                rows.append(row)
        (folder / f"b{b}-0.json").write_text(json.dumps(dict(session=0, rows=rows)))
    return folders, dict(
        passed=True,
        historical=False,
        results=[selected],
        metadata=dict(identity, cu="test", flags=flags),
    )


def test_full_series(capture: tuple[list[Path], dict[str, Any]]) -> None:
    folders, q = capture
    with pytest.raises(ValueError, match="all crossover blocks"):
        series.audit_series(folders[:-1], q)
    result = series.audit_series(folders, q)
    assert result["series_passed"] and not result["release_gate_allowed"]
    assert result["geomean_speedup"] == pytest.approx(2)
    path = folders[3] / "b3-0.json"
    data = json.loads(path.read_text())
    for row in data["rows"]:
        if row["arm"] == "auto" and row["j"]:
            row["ms"] = [4.4, 4.4]
    path.write_text(json.dumps(data))
    result = series.audit_series(folders, q)
    assert result["complete"] and not result["series_passed"]
    assert result["failed_blocks"] == result["cases"][0]["slow_blocks"] == [3]


@pytest.mark.parametrize("fault", ["copy", "tensor", "missing", "driver", "warmup"])
def test_reject_invalid_block(
    capture: tuple[list[Path], dict[str, Any]], fault: str
) -> None:
    folders, q = capture
    path = folders[2] / "b2-0.json"
    if fault == "tensor":
        next(folders[2].glob("*.pt")).unlink()
    elif fault == "missing":
        path.unlink()
    else:
        data = json.loads(path.read_text())
        for row in data["rows"]:
            if fault == "copy" and row["arm"] == "old" and row["j"]:
                row["ms"] = [2.0] * 8
            if fault == "driver" and row["arm"] == "gesvdj":
                row["rows"][0]["error"] = "failed"
            if fault == "warmup" and not row["j"]:
                row["j"] = False
        path.write_text(json.dumps(data))
    result = series.audit_series(folders, q)
    assert not result["complete"] and not result["series_passed"]
    assert result["geomean_speedup"] is None
    case = result["cases"][0]
    if fault == "copy":
        assert case["repeated_timings"] == [dict(arm="old", first=1, repeated=2)]
    else:
        assert case["unpaired_blocks"] == [2]
