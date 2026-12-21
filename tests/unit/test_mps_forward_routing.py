"""Calibration must precede replay and never hide invalid evidence."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from benchmarks import mps_forward_routing as routing
from flagquantum.runtime.executors.mps.routing import select_forward_world

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def test_inclusive_quartiles_prefer_smaller_group_and_respect_limit():
    times = {8: [1.0] * 5, 4: [9.5] * 5, 2: [1, 3, 4, 11, 11], 1: [10.0] * 5}
    assert select_forward_world(times, available=2) == 1
    assert select_forward_world(times, available=4) == 4
    assert select_forward_world(times, available=8) == 8
    with pytest.raises(ValueError, match="No qualified"):
        select_forward_world({4: [1.0] * 5}, available=2)


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf")])
def test_bad_timing_cannot_win(bad):
    with pytest.raises(ValueError, match="finite"):
        select_forward_world({1: [1.0] * 5, 2: [bad] * 5}, available=2)


@pytest.fixture
def reports(monkeypatch):
    # Isolate policy from the separately tested transport and rank validators.
    monkeypatch.setattr(routing, "_check", lambda *a, **k: None)
    monkeypatch.setattr(routing, "_rank_checks", lambda *a, **k: None)
    case = next(iter(routing.CASES.values()))
    monkeypatch.setattr(routing, "CASES", {case.name: case})
    identity = dict(
        host_token="a", device_token=None, device_model="cpu", torch_version="test"
    )
    return {
        n: [
            dict(
                case=asdict(case),
                world_size=n,
                rank_ownership=[dict(identity) for _ in range(n)],
                passed=True,
                local_norm2=1.0,
                norm2=1.0,
                norm2_delta=0.0,
                fidelity_vs_untruncated=1.0,
                local_fidelity_vs_untruncated=1.0,
                reference_norm2=1.0,
                samples_ms=[10 / n] * 5,
                median_ms=10 / n,
                **dict.fromkeys(routing._MODES, False),
            )
        ]
        for n in [1, 2]
    }


@pytest.mark.parametrize(
    "change",
    [
        {"passed": False},
        {"norm2_delta": 1},
        {"local_fidelity_vs_untruncated": 0.5},
        {"planned_exchange": True},
        {"stream_ordered": True},
        {"defer_sends": True},
        {"half_projection": True},
        {"narrow_sweep": True},
        {"direct_p2p": True},
        {"packed_sites": True},
        {"bucket_graphs": True},
        {"linked_projection": True},
        {"shard_svd_stats": True},
        {"stagger_cuts": True},
        {"samples_ms": [1.0]},
    ],
)
def test_reject_invalid_candidate_and_refuse_bad_baseline(reports, change):
    reports[2][0].update(change)
    plan = routing.compile_plan(reports, cpu=True)
    assert list(plan["choices"].values())[0]["world_size"] == 1
    assert plan["rejected"][0]["world_size"] == 2
    reports[1][0]["passed"] = False
    with pytest.raises(ValueError, match="baseline"):
        routing.compile_plan(reports, cpu=True)


def test_no_gpu_plan_without_direct_comparison(reports):
    with pytest.raises(ValueError, match="cuTensorNet"):
        routing.compile_plan(reports, cpu=False)


def test_replay_binds_hardware_policy_and_circuit(reports):
    plan = routing.compile_plan(reports, cpu=True)
    modes = plan["modes"]
    ids = plan["identities"]["2"]
    assert routing.replay_names(plan, ids, modes, cpu=True) == list(routing.CASES)
    for changed, opts in (
        ([dict(r, host_token="other") for r in ids], modes),
        (ids, dict(modes, structural_rank=True)),
    ):
        with pytest.raises(ValueError, match="placement"):
            routing.replay_names(plan, changed, opts, cpu=True)
    choice = next(iter(plan["choices"].values()))
    choice["world_size"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        routing.replay_names(plan, ids, modes, cpu=True)
    choice["world_size"] = 2
    choice["fingerprint"] = "different"
    with pytest.raises(ValueError, match="Stale"):
        routing.replay_names(plan, ids, modes, cpu=True)


def test_independent_run_reports_misses_instead_of_reselecting(reports):
    plan = routing.compile_plan(reports, cpu=True)
    with pytest.raises(ValueError, match="Reused"):
        routing.audit(plan, reports, reports)
    trials = deepcopy(reports)
    for w, t in [(1, 11.0), (2, 15.0)]:
        trials[w][0].update(samples_ms=[t] * 5, median_ms=t)
    result = routing.audit(plan, reports, trials)
    assert result["regressions"] == list(routing.CASES)
    assert result["comparison"][0]["best_world"] == 1
    assert result["comparison"][0]["world_size"] == 2
    assert result["geomean_vs_one"] == pytest.approx(11 / 15)
    with pytest.raises(ValueError, match="Incomplete"):
        routing.audit_replay(plan, "abc", trials, {})
    replay = deepcopy(trials[2])
    replay[0].update(samples_ms=[5.1] * 5, median_ms=5.1, route_plan_sha256="abc")
    assert routing.audit_replay(plan, "abc", trials, {2: replay})[0][
        "speedup"
    ] == pytest.approx(11 / 5.1)
    with pytest.raises(ValueError, match="digest"):
        routing.audit_replay(plan, "def", trials, {2: replay})
