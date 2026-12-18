"""Exercise parity transport, unsupported programs and finite-size scans."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import flagquantum as fq
from examples.qec import surgery_program as program
from examples.qec.surgery_plan import _compile
from examples.qec.surgery_scan import _bracket, _scan
from flagquantum.errors import CapabilityError

stim = pytest.importorskip("stim", minversion="1.16")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("word", ["XXX", "ZIZ", "IZZ"])
def test_ghz_sign_and_graph_distance(d: int, word: str) -> None:
    source = fq.Circuit(3).h(0).cx(0, 1).cx(1, 2).z(2).x(0)
    c, sign = program._compile_program(source, word, d, 0.002)
    assert sign == (1 if word == "IZZ" else -1)
    assert len(c.shortest_graphlike_error()) == d
    ideal = c.without_noise()
    raw = ideal.compile_sampler(seed=2026).sample(32)
    det, obs = ideal.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=raw, separate_observables=True
    )
    assert not det.any()
    assert (obs == (sign < 0)).all()


def test_reverse_control_and_rotation() -> None:
    source = fq.Circuit(2).x(1).h(0).cx(0, 1).h(0).h(1).cx(1, 0)
    c, sign = program._compile_program(source, "IX", 3, 0.002)
    assert sign == -1
    c.detector_error_model(decompose_errors=True)


@pytest.mark.parametrize("mode", ["--ir", "--plan"])
def test_replay_and_matching(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    source = fq.Circuit(2).y(1).h(0).cx(0, 1)
    path = tmp_path / "source.json"
    path.write_text(
        json.dumps(_compile(source) if mode == "--plan" else source.to_ir().to_dict()),
        encoding="utf-8",
    )
    out = tmp_path / "bell.stim"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "program",
            mode,
            str(path),
            "--observable",
            "ZZ",
            "--export",
            str(out),
            "--shots",
            "513",
        ],
    )
    program.main()
    result = json.loads(capsys.readouterr().out)
    assert result["expected_sign"] == -1
    assert result["decoder"] == "sparse_blossom"
    assert result["failures"] < result["raw_flips"]
    assert stim.Circuit.from_file(out).num_detectors == result["detectors"]


@pytest.mark.parametrize("gate", ["t", "s", "tdg"])
def test_unsupported_phase(gate: str) -> None:
    with pytest.raises(CapabilityError, match="lowered gate"):
        program._compile_program(getattr(fq.Circuit(1), gate)(0), "Z", 3, 0.002)


def test_refuse_random_parity() -> None:
    with pytest.raises(CapabilityError, match="deterministic"):
        program._compile_program(fq.Circuit(1).h(0), "Z", 3, 0.002)
    with pytest.raises(ValueError, match="nontrivial"):
        program._compile_program(fq.Circuit(1), "I", 3, 0.002)


def test_overlap_does_not_establish_a_crossing() -> None:
    points = [
        dict(noise=0.004, intervals=[(0.1, 0.2), (0.01, 0.05)]),
        dict(noise=0.006, intervals=[(0.1, 0.2), (0.15, 0.25)]),
    ]
    assert _bracket(points)["brackets"] == []
    points.append(dict(noise=0.008, intervals=[(0.2, 0.25), (0.3, 0.4)]))
    assert _bracket(points)["brackets"] == [[0.004, 0.008]]


@pytest.mark.parametrize(
    "ds,ps",
    [
        ([5, 3], [0.001, 0.002]),
        ([3, 5], [0.002, 0.002]),
        ([3, 5], [0.001, float("nan")]),
    ],
)
def test_invalid_grid(ds: list[int], ps: list[float]) -> None:
    with pytest.raises(ValueError):
        _scan(ds, ps, 5, 1)


def test_seven_distance_repeated_rounds_fit_stim_adapter() -> None:
    pytest.importorskip("flagquantum.qec.decoders._sparse_blossom")
    c, _ = program._compile_program(
        fq.Circuit(3).h(0).cx(0, 1).cx(1, 2), "XXX", 7, 0.002
    )
    assert "REPEAT 6" in str(c)
    assert program._decode(c, 8, 77, decompose=True)["shots"] == 8
