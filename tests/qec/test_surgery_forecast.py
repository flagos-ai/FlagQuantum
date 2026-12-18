"""Read-only planning with fixed confidence-sequence settings."""

import json

import pytest

from flagquantum.experimental import qec
from flagquantum.qec._surgery.estimation.sequential import _tilt_grid, _tilted_sequence
from tests.qec.test_surgery_checkpoint import _options, _plan

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("tilted", [False, True])
def test_report_and_checkpoint_match_without_replay(tmp_path, tilted):
    path = tmp_path / "stage.json"
    opts = dict(_options(), tilted=tilted, checkpoint=path)
    plan = _plan()
    report = qec.estimate_surgery_stratified(plan, **opts)
    saved = path.read_bytes()
    snapshot = json.dumps(report)
    current = report["stages"][-1]["width"]
    target = current * 0.8
    r = qec.forecast_surgery_budget(path, target_width=target, shots_per_second=500)
    assert r == qec.forecast_surgery_budget(
        report, target_width=target, shots_per_second=500
    )
    assert r["status"] == "projected"
    assert r["projected_width"] <= target
    assert r["additional_seconds"] == r["additional_shots"] / 500 > 0
    assert r["remaining_budget"] == 0
    assert path.read_bytes() == saved and json.dumps(report) == snapshot
    met = qec.forecast_surgery_budget(path, target_width=current, shots_per_second=1)
    assert met["status"] == "target_met"
    assert met["additional_shots"] == met["additional_seconds"] == 0
    if tilted:
        strict = qec.forecast_surgery_budget(path)
        assert strict["status"] == "projected_grid_floor"
        assert strict["additional_shots"] is strict["additional_seconds"] is None
        extended = qec.estimate_surgery_stratified(plan, extra_shots=4096, **opts)
        assert qec.forecast_surgery_budget(path) == qec.forecast_surgery_budget(
            extended
        )
        p = extended["strata"][0]["conditional_rate"]
        lo, hi = _tilted_sequence(round(1e14 * p), 10**14, 0.05, _tilt_grid(1024))
        assert qec.forecast_surgery_budget(path)["projected_floor"] == pytest.approx(
            hi - lo
        )


def test_early_stop_and_invalid_checkpoint(tmp_path):
    path = tmp_path / "stage.json"
    opts = dict(_options(), target_width=1, tilted=True, checkpoint=path)
    report = qec.estimate_surgery_stratified(_plan(), **opts)
    r = qec.forecast_surgery_budget(path, target_width=0.2)
    assert r == qec.forecast_surgery_budget(report, target_width=0.2)
    assert r["remaining_budget"] == 1024 - r["sampled_shots"] > 0
    assert r["additional_seconds"] is None
    record = json.loads(path.read_bytes())
    record["state"]["forecast"]["initial_pool"] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        qec.forecast_surgery_budget(path)


def test_zero_hits_and_tail():
    report = dict(
        target_width=0.01,
        confidence=0.95,
        tail_mass=0.01,
        interval_method="tilted_odds_cs",
        shots_by_order=[100],
        strata=[dict(exact=False, shots=100, failures=0, mass=0.99)],
        stages=[dict(shots=[100], failures=[0], width=0.055)],
    )
    assert qec.forecast_surgery_budget(report)["status"] == "tail_floor"
    r = qec.forecast_surgery_budget(report, target_width=0.02)
    assert r["zero_failure_groups"] == 1
    assert r["projected_floor"] == 0.01
    assert r["status"] == "projected"
    n = 100 + r["additional_shots"]
    assert r["projected_width"] == pytest.approx(
        0.01 + 0.99 * _tilted_sequence(0, n, 0.05, _tilt_grid(100))[1]
    )
    report["stages"][0]["shots"] = [99]
    with pytest.raises(ValueError, match="inconsistent"):
        qec.forecast_surgery_budget(report)


@pytest.mark.parametrize("speed", [0, -1, True, float("nan"), float("inf")])
def test_bad_speed(speed):
    with pytest.raises(ValueError, match="shots_per_second"):
        qec.forecast_surgery_budget({}, shots_per_second=speed)


def test_legacy_resume_adds_forecast_metadata(tmp_path):
    import hashlib

    from flagquantum.qec._surgery.estimation.checkpoint import _encode

    path = tmp_path / "legacy.json"
    opts = dict(_options(), checkpoint=path)
    plan = _plan()
    report = qec.estimate_surgery_stratified(plan, **opts)
    state = json.loads(path.read_bytes())["state"]
    del state["forecast"]
    path.write_bytes(
        _encode(dict(state=state, sha256=hashlib.sha256(_encode(state)).hexdigest()))
    )
    with pytest.raises(ValueError, match="legacy"):
        qec.forecast_surgery_budget(path)
    assert qec.estimate_surgery_stratified(plan, **opts) == report
    updated = qec.estimate_surgery_stratified(plan, extra_shots=512, **opts)
    assert qec.forecast_surgery_budget(
        path, target_width=0.1
    ) == qec.forecast_surgery_budget(updated, target_width=0.1)


def test_replay_cap_and_invalid_target():
    n = 2**53 - 1
    report = dict(
        target_width=1e-20,
        confidence=0.95,
        tail_mass=0,
        interval_method="beta_mixture_cs",
        shots_by_order=[n],
        strata=[dict(exact=False, shots=n, failures=0, mass=1)],
        stages=[dict(shots=[n], failures=[0], width=1e-12)],
    )
    assert qec.forecast_surgery_budget(report)["status"] == "budget_limit"
    with pytest.raises(ValueError, match="target_width"):
        qec.forecast_surgery_budget(report, target_width=float("nan"))
