"""Checkpoint replay accounting, inference continuity and file safety."""

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")


import flagquantum as fq
from flagquantum.experimental import qec
from flagquantum.qec._surgery.estimation import checkpoint, strata
from flagquantum.qec._surgery.estimation.sequential import _tilt_grid, _tilted_sequence

pytestmark = pytest.mark.unit
pytest.importorskip("stim", minversion="1.16")
pytest.importorskip("pymatching")


def _plan(distance: int = 3, gates: int = 1) -> dict:
    c = fq.Circuit(1)
    for _ in range(gates):
        c.h(0)
    return qec.compile_surgery_execution(
        c,
        qec.optimize_surgery_resources(
            c,
            distances=(distance,),
            parallelism=(1,),
            physical_qubit_budget=100000,
            error_budget=0,
            physical_error=0,
            raw_state_error=0,
        ),
    )


def _options() -> dict:
    return dict(
        expected="0",
        noise=0,
        shots_by_order=(1024,),
        target_width=1e-12,
        batch_shots=31,
        seed=14,
    )


@pytest.mark.parametrize("tilted", [False, True])
def test_resume_interrupted_stage_reproduces_every_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tilted: bool
) -> None:
    path = tmp_path / "nested" / "run.json"
    plan = _plan()
    opts = dict(_options(), tilted=tilted)
    baseline = qec.estimate_surgery_stratified(plan, **opts)
    original = strata._Layout._replay_flips
    completed = baseline["stages"][2]["total_shots"]
    draws = 0

    def count(self, plan, events, bits, checked, **kwargs):
        nonlocal draws
        draws += len(bits)
        if draws > completed + 31:
            raise InterruptedError
        return original(self, plan, events, bits, checked, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(strata._Layout, "_replay_flips", count)
        with pytest.raises(InterruptedError):
            qec.estimate_surgery_stratified(plan, checkpoint=path, **opts)
    assert json.loads(path.read_text())["state"]["stages"] == baseline["stages"][:3]
    draws = 0

    def resumed(self, plan, events, bits, checked, **kwargs):
        nonlocal draws
        draws += len(bits)
        return original(self, plan, events, bits, checked, **kwargs)

    monkeypatch.setattr(strata._Layout, "_replay_flips", resumed)
    assert (
        qec.estimate_surgery_stratified(plan, checkpoint=str(path), **opts) == baseline
    )
    assert draws == 1024 - completed
    assert qec.estimate_surgery_stratified(plan, checkpoint=path, **opts) == baseline
    assert draws == 1024 - completed


def test_cumulative_extension_keeps_original_tilt_and_stops_early(
    tmp_path: Path,
) -> None:
    plan = _plan()
    opts = dict(_options(), tilted=True, checkpoint=tmp_path / "run.json")
    opts["target_width"] = 0.07
    base = qec.estimate_surgery_stratified(plan, **opts)
    assert not base["target_met"]
    more = qec.estimate_surgery_stratified(plan, extra_shots=8192, **opts)
    assert more["target_met"] and 1024 < more["total_shots"] < 9216
    assert more["stages"][: len(base["stages"])] == base["stages"]
    for stage in more["stages"]:
        lo, hi = _tilted_sequence(
            stage["failures"][0], stage["shots"][0], 1 - 0.95, _tilt_grid(1024)
        )
        assert (stage["lower"], stage["upper"]) == (lo, hi)
    assert more == qec.estimate_surgery_stratified(plan, **opts)
    assert more == qec.estimate_surgery_stratified(plan, extra_shots=8192, **opts)
    with pytest.raises(ValueError, match="exhausted"):
        qec.estimate_surgery_stratified(plan, extra_shots=9000, **opts)


def test_resume_directed_groups_and_exact_costs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan(7, 2)
    opts = dict(
        expected="0",
        noise=1e-6,
        shots_by_order=(1, 2, 3, 4, 512, 192),
        target_width=1.25e-18,
        auto_extend=True,
        direct_five=True,
        checkpoint=tmp_path / "run.json",
    )
    base = qec.estimate_surgery_stratified(plan, **opts)
    assert base["total_shots"] == 705
    original = strata._Layout._replay_flips
    draws = 0

    def count(self, plan, events, bits, checked, **kwargs):
        nonlocal draws
        draws += len(bits)
        return original(self, plan, events, bits, checked, **kwargs)

    monkeypatch.setattr(strata._Layout, "_replay_flips", count)
    with pytest.raises(ValueError, match="one draw"):
        qec.estimate_surgery_stratified(plan, extra_shots=1, **opts)
    first = qec.estimate_surgery_stratified(plan, extra_shots=64, **opts)
    assert first["total_shots"] == 769 and draws == 64
    second = qec.estimate_surgery_stratified(plan, extra_shots=256, **opts)
    assert second["stages"][: len(first["stages"])] == first["stages"]
    assert second["total_shots"] == 961 and draws == 256
    assert second["cutoff"]["sampled_budget"] == 960
    assert second["extra_shots"] == 256
    assert second == qec.estimate_surgery_stratified(plan, extra_shots=256, **opts)
    assert draws == 256
    with pytest.raises(ValueError, match="reduce"):
        qec.estimate_surgery_stratified(plan, extra_shots=64, **opts)


def test_checkpoint_invalid_options_and_exact_only(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    opts = dict(expected="0", noise=0, shots_by_order=(1,))
    plan = _plan(gates=2)
    with pytest.raises(ValueError, match="target_width"):
        qec.estimate_surgery_stratified(plan, checkpoint=path, **opts)
    opts["target_width"] = 0.01
    with pytest.raises(ValueError, match="requires a checkpoint"):
        qec.estimate_surgery_stratified(plan, extra_shots=20, **opts)
    with pytest.raises(ValueError, match="existing"):
        qec.estimate_surgery_stratified(plan, checkpoint=path, extra_shots=20, **opts)
    for value in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative"):
            qec.estimate_surgery_stratified(
                plan, checkpoint=path, extra_shots=value, **opts
            )
    base = qec.estimate_surgery_stratified(plan, checkpoint=path, **opts)
    assert base["target_met"] and base["total_shots"] == 1
    assert qec.estimate_surgery_stratified(plan, checkpoint=path, **opts) == base


def test_reject_invalid_or_incompatible_checkpoint_before_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.json"
    opts = dict(_options(), checkpoint=path)
    plan = _plan()
    qec.estimate_surgery_stratified(plan, **opts)
    original = path.read_bytes()

    def fail(*args, **kwargs):
        pytest.fail("unexpected replay")

    monkeypatch.setattr(strata._Layout, "_replay_flips", fail)
    for change in (
        dict(seed=2),
        dict(expected="1"),
        dict(tilted=True),
        dict(shots_by_order=(1025,)),
        dict(target_width=0.2),
        dict(batch_shots=23),
        dict(confidence=0.99),
    ):
        with pytest.raises(ValueError, match="incompatible"):
            qec.estimate_surgery_stratified(plan, **(opts | change))
    with pytest.raises(ValueError, match="incompatible"):
        qec.estimate_surgery_stratified(_plan(gates=3), **opts)
    assert path.read_bytes() == original
    record = json.loads(original)
    record["state"]["stages"][-1]["failures"][0] = 999999
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        qec.estimate_surgery_stratified(plan, **opts)
    record["sha256"] = hashlib.sha256(checkpoint._encode(record["state"])).hexdigest()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="increment"):
        qec.estimate_surgery_stratified(plan, **opts)
    path.write_bytes(original[:100])
    with pytest.raises(ValueError, match="invalid checkpoint"):
        qec.estimate_surgery_stratified(plan, **opts)
    assert path.read_bytes() == original[:100]


def test_failed_publication_preserves_prior_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.json"
    plan = _plan()
    opts = dict(_options(), checkpoint=path)
    base = qec.estimate_surgery_stratified(plan, **opts)
    original = path.read_bytes()

    def fail(*args):
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError, match="write failed"):
            qec.estimate_surgery_stratified(plan, extra_shots=512, **opts)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    assert qec.estimate_surgery_stratified(plan, **opts) == base


def test_checkpoint_rejects_stale_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "run.json"
    original = checkpoint._Checkpoint.save

    def stale(self, rows, history):
        path.write_bytes(b"other experiment")
        original(self, rows, history)

    monkeypatch.setattr(checkpoint._Checkpoint, "save", stale)
    with pytest.raises(RuntimeError, match="changed during sampling"):
        qec.estimate_surgery_stratified(_plan(), checkpoint=path, **_options())
    assert path.read_bytes() == b"other experiment"


def test_interruption_during_extension_restores_new_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _plan()
    opts = _options()
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    opts["tilted"] = True
    base = qec.estimate_surgery_stratified(plan, checkpoint=a, **opts)
    b.write_bytes(a.read_bytes())
    control = qec.estimate_surgery_stratified(
        plan, checkpoint=a, extra_shots=8192, **opts
    )
    original = checkpoint._Checkpoint.save

    def stop(self, rows, history):
        original(self, rows, history)
        if len(history) == len(base["stages"]) + 1:
            raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint._Checkpoint, "save", stop)
        with pytest.raises(InterruptedError):
            qec.estimate_surgery_stratified(
                plan, checkpoint=b, extra_shots=8192, **opts
            )
    with pytest.raises(ValueError, match="exhausted"):
        qec.estimate_surgery_stratified(plan, checkpoint=b, extra_shots=9000, **opts)
    assert qec.estimate_surgery_stratified(plan, checkpoint=b, **opts) == control
    assert a.read_bytes() == b.read_bytes()
