"""Placement decisions must survive both orders and exact replay."""

from dataclasses import asdict

import pytest

from benchmarks import mps_shard_placement as placement

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def samples():
    return [[t] * 5 for t in (100, 95, 80, 70, 96, 99, 94, 100)]


def test_both_orders_required_and_identical_layout_ignored():
    assert placement.choose_floor(samples(), [0, 1, 2, 3]) == 0.5
    assert placement.choose_floor(samples(), [0, 0, 2, 3]) == 0.35
    blocks = samples()
    blocks[4] = [94] * 5
    assert placement.choose_floor(blocks, [0, 1, 2, 3]) == 0.8


@pytest.mark.parametrize("bad", [False, 0, -1, float("nan"), float("inf")])
def test_invalid_block_rejected_even_for_unused_candidate(bad):
    blocks = samples()
    blocks[2][1] = bad
    with pytest.raises(ValueError, match="timings"):
        placement.choose_floor(blocks, [0, 1, 2, 3])


@pytest.fixture
def calibration(monkeypatch):
    case = placement.CASES["brickwork-32-14-32-302"]
    modes = dict.fromkeys(placement._MODES, False)
    modes.update(placement="factorization", stagger_cuts=True)
    rank = dict(
        host_token="a", device_token="b", device_model="GPU", torch_version="test"
    )
    monkeypatch.setattr(placement, "_validate", lambda *args: None)
    series = [
        dict(
            modes,
            case=asdict(case),
            world_size=8,
            rank_ownership=[rank] * 8,
            cost_floor=floor,
            samples_ms=block,
        )
        for floor, block in zip(placement.SWEEP, samples(), strict=True)
    ]
    return [dict(series[-1], series=series)]


def test_calibration_order_and_frozen_replay(calibration):
    plan = placement.compile_placement(calibration)
    ids = plan["identities"]
    modes = plan["modes"]
    assert placement.replay_floors(plan, ids, modes) == {"brickwork-32-14-32-302": 0.5}
    with pytest.raises(ValueError, match="match"):
        placement.replay_floors(plan, ids[:-1], modes)
    with pytest.raises(ValueError, match="match"):
        placement.replay_floors(plan, ids, dict(modes, stagger_cuts=False))
    entry = next(iter(plan["choices"].values()))
    entry["floor"] = 0.8
    with pytest.raises(ValueError, match="decision"):
        placement.replay_floors(plan, ids, modes)
    entry["fingerprint"] = "changed"
    with pytest.raises(ValueError, match="circuit"):
        placement.replay_floors(plan, ids, modes)
    calibration[0]["series"][1]["cost_floor"] = 0.8
    with pytest.raises(ValueError, match="order"):
        placement.compile_placement(calibration)


def test_nonadjacent_calibration_uses_swap_routing():
    assert placement._select("qft-10-1-32-302", [[1] * 5] * 8, 2, {}) == 0.35
