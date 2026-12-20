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


@pytest.mark.parametrize(
    "world,widths",
    [(8, [5] + [9] * 6 + [5]), (16, [5, 3, 5, 3, 5, 3, 5, 3, 3, 5, 3, 5, 3, 5, 3, 5])],
)
def test_end_shards_cover_chain(world, widths):
    from flagquantum.runtime.executors.mps.state import staggered_edge_ownership

    parts = staggered_edge_ownership(64, world, 5)
    assert list(map(len, parts)) == widths
    assert [s for part in parts for s in part] == list(range(64))
    assert all(part[0] % 2 == part[-1] % 2 for part in parts[1:-1])


@pytest.mark.parametrize(
    "sites,world,width", [(32, 2, 3), (32, 8, 0), (16, 8, 7), (33, 8, 3)]
)
def test_invalid_end_shards(sites, world, width):
    from flagquantum.runtime.executors.mps.state import staggered_edge_ownership

    with pytest.raises(ValueError):
        staggered_edge_ownership(sites, world, width)


@pytest.mark.parametrize("width", [-1, True, 3, 3.0])
def test_end_shards_require_staggered_checkerboard(width):
    case = placement.CASES["brickwork-32-14-32-302"]
    with pytest.raises(ValueError):
        placement.plan_sites(case, [], 8, stagger_cuts=True, edge_sites=width)
    with pytest.raises(ValueError):
        placement.plan_sites(
            case, [((0, 1), None), ((2, 3), None)], 8, edge_sites=width
        )


def test_end_shard_replay(calibration):
    series = [
        dict(
            calibration[0]["series"][0],
            cost_floor=f,
            edge_sites=e,
            samples_ms=[80.0 if e == 3 else 100.0] * 5,
        )
        for f, e in placement.placement_sweep(True)
    ]
    groups = [dict(series[-1], series=series)]
    plan = placement.compile_placement(groups)
    ids, modes = plan["identities"], plan["modes"]
    name = "brickwork-32-14-32-302"
    assert placement.replay_placements(plan, ids, modes) == {name: (0.35, 3)}
    with pytest.raises(ValueError):
        placement.replay_floors(plan, ids, modes)
    with pytest.raises(ValueError):
        placement.replay_placements(dict(plan, edge_widths=[3, 7, 5]), ids, modes)
    plan["choices"][name]["edge_sites"] = 5
    with pytest.raises(ValueError):
        placement.replay_placements(plan, ids, modes)
    series[4]["samples_ms"] = [96.0] * 5
    plan = placement.compile_placement(groups)
    assert placement.replay_placements(plan, ids, modes) == {name: (0.35, 0)}
    plan["choices"][name]["edge_sites"] = False
    with pytest.raises(ValueError):
        placement.replay_placements(plan, ids, modes)
    series[4]["edge_sites"] = 7
    with pytest.raises(ValueError):
        placement.compile_placement(groups)


def test_saturated_policy_is_frozen_even_when_all_floors_match(calibration):
    case = placement.CASES["brickwork-64-16-64-302"]
    series = [
        dict(row, case=asdict(case), saturated_cuts=True)
        for row in calibration[0]["series"]
    ]
    plan = placement.compile_placement([dict(series[-1], series=series)])
    ids, modes = plan["identities"], plan["modes"]
    assert modes["saturated_cuts"] is True
    assert placement.replay_floors(plan, ids, modes) == {case.name: 0.35}
    with pytest.raises(ValueError, match="match"):
        placement.replay_floors(plan, ids, dict(modes, saturated_cuts=False))
    with pytest.raises(ValueError, match="match"):
        placement.replay_floors(
            plan, ids, {k: v for k, v in modes.items() if k != "saturated_cuts"}
        )
