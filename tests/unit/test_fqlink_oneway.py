"""Offline capture checks use synthetic timestamps with independent epochs."""

import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import pytest

from benchmarks.fqlink.bench_oneway import analyze

pytestmark = pytest.mark.unit


def test_match_only_consecutive_pairs() -> None:
    rx = StringIO(
        "seq,fpga_rx_ns,ok\n0,10000,1\n1,20000,1\n2,830000,1\n3,840000,1\n4,920000,1\n"
    )
    tx = StringIO(
        "seq,gpu_submit_ns\n0,99000000\n1,99010000\n2,99820000\n3,99830000\n4,99840000\n"
    )
    out = analyze(rx, 5, tx)
    assert out["gap_categories"] == {"both_long": 1, "rx_long": 1}
    assert out["fpga_interarrival"] == dict(
        intervals=4,
        max_ns=810000,
        above_10us=2,
        above_50us=2,
        above_700us=1,
        p50_ns=10000,
        p99_ns=810000,
        **{"p99.9_ns": 810000, "p99.99_ns": 810000},
    )
    assert out["unchecked"] == 0


def test_missing_packets_do_not_inflate_gaps() -> None:
    rx = StringIO("seq,fpga_rx_ns\n1,0\n3,900000\n4,900005\n")
    tx = StringIO("seq,gpu_submit_ns\n1,20\n2,21\n3,22\n4,900000\n")
    out = analyze(rx, 6, tx)
    assert out["missing"] == 3
    assert out["unchecked"] == 3
    assert out["gap_categories"] == {"submit_long": 1}
    assert out["largest_rx_events"] == [
        dict(seq=4, rx_gap_ns=5, submit_gap_ns=899978, category="submit_long")
    ]


@pytest.mark.parametrize(
    "data", ["0,1\n0,2", "1,1\n0,2", "0,3\n1,2", "0,-1", "0,1.1", "2,1", "0", "0,1,1"]
)
def test_invalid_rows(data: str) -> None:
    with pytest.raises(ValueError):
        analyze(StringIO("seq,fpga_rx_ns\n" + data), 2)


@pytest.mark.parametrize("data", ["1,1", "0,1\n1,2\n1,3", "0,1\n1,0"])
def test_invalid_submit_log(data: str) -> None:
    with pytest.raises(ValueError):
        analyze(
            StringIO("seq,fpga_rx_ns\n0,0\n1,10"),
            2,
            StringIO("seq,gpu_submit_ns\n" + data),
        )


@pytest.mark.parametrize(
    ("data", "status"),
    [("0,0,1\n1,60000,1", 0), ("0,0,0\n1,1,1", 1), ("1,1,", 1), ("0,0,x", 2)],
)
def test_standalone(tmp_path: Path, data: str, status: int) -> None:
    path = tmp_path / "rx.csv"
    path.write_text("seq,fpga_rx_ns,ok\n" + data, encoding="utf8")
    script = Path(__file__).resolve().parents[2] / "benchmarks/fqlink/bench_oneway.py"
    run = subprocess.run(
        [sys.executable, "-S", str(script), str(path), "--expected", "2"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert run.returncode == status
    if status == 2:
        assert "ok must be" in run.stderr
    else:
        out = json.loads(run.stdout)
        assert out["submit_for_same_pairs"] is None
        if status == 0:
            assert out["gap_categories"] == {"rx_only_log": 1}
