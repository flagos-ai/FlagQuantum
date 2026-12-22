"""Placement decisions must survive both orders and exact replay."""

import hashlib
import json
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


def test_exact_edges_require_wins_in_both_orders(calibration):
    name = "brickwork-512-10-32-302"
    levels = placement.placement_sweep(False, exact=True)
    assert [e for _, e in levels] == [0, 8, 16, 24, 24, 16, 8, 0]
    series = [
        dict(
            calibration[0]["series"][0],
            case=asdict(placement.CASES[name]),
            cost_floor=floor,
            edge_sites=edge,
            exact_controls=True,
            polar_sweep=True,
            long_polar=True,
            expansion_buckets=True,
            deferred_sweep=True,
            controlled_expansions=2555,
            balanced_reference_fidelity=1.0,
            samples_ms=[t] * 5,
        )
        for (floor, edge), t in zip(
            levels, (100, 70, 85, 90, 96, 87, 98, 100), strict=True
        )
    ]
    group = dict(series[-1], series=series, exact_edge_sweep=True)
    plan = placement.compile_placement([group])
    ids, modes = plan["identities"], plan["modes"]
    assert plan["version"] == 3
    assert placement.replay_placements(plan, ids, modes) == {name: (0.35, 16)}
    raw = json.dumps(plan).encode()
    blocks = [
        dict(series[i], samples_ms=[t] * 7)
        for i, t in zip((0, 2, 5, 7), (100, 89, 94, 100), strict=True)
    ]
    report = dict(
        blocks[1],
        paired=blocks,
        placement_calibrated=True,
        requested_cost_floor=0.35,
        placement_plan_sha256=hashlib.sha256(raw).hexdigest(),
    )
    assert placement.verify_exact_replay([report], raw)[name]["confirmed"]
    trial = [
        dict(b, edge_sites=16, polar_pipeline=i in (1, 2)) for i, b in enumerate(blocks)
    ]
    paired = dict(report, polar_pipeline=True, paired=trial)
    assert placement.verify_exact_replay([paired], raw, pipeline=True)[name][
        "confirmed"
    ]
    with pytest.raises(ValueError):
        placement.verify_exact_replay([paired], raw)
    trial[2]["polar_pipeline"] = False
    with pytest.raises(ValueError, match="pipeline order"):
        placement.verify_exact_replay([paired], raw, pipeline=True)
    trial[2].update(polar_pipeline=True, edge_sites=8)
    with pytest.raises(ValueError, match="order"):
        placement.verify_exact_replay([paired], raw, pipeline=True)
    blocks[2]["samples_ms"] = [96] * 7
    assert not placement.verify_exact_replay([report], raw)[name]["confirmed"]
    with pytest.raises(ValueError, match="Changed replay"):
        placement.verify_exact_replay([report], raw + b" ")
    blocks[2]["edge_sites"] = 8
    with pytest.raises(ValueError, match="order"):
        placement.verify_exact_replay([report], raw)
    for change in (
        dict(version=2),
        dict(edge_widths=[8, 24, 16]),
        dict(levels=[0.35, 0.5]),
    ):
        with pytest.raises(ValueError):
            placement.replay_placements(dict(plan, **change), ids, modes)
    with pytest.raises(ValueError):
        placement.replay_floors(plan, ids, modes)
    with pytest.raises(ValueError):
        placement.replay_placements(plan, ids, dict(modes, long_polar=False))
    plan["choices"][name]["samples"][2] = [99] * 5
    with pytest.raises(ValueError, match="decision"):
        placement.replay_placements(plan, ids, modes)
    series[2]["samples_ms"] = [99] * 5
    assert placement.replay_placements(
        placement.compile_placement([group]), ids, modes
    ) == {name: (0.35, 0)}
    del series[1]["balanced_reference_fidelity"]
    with pytest.raises(ValueError, match="balanced"):
        placement.compile_placement([group])


def test_exact_edge_policy_rejects_truncation_and_nonstandard_modes():
    modes = dict.fromkeys(
        (
            "exact_controls",
            "polar_sweep",
            "long_polar",
            "stagger_cuts",
            "expansion_buckets",
        ),
        True,
    )
    with pytest.raises(ValueError):
        placement.placement_sweep(True, exact=True)
    for case, world, flags in (
        ("brickwork-512-12-32-777", 16, modes),
        ("brickwork-512-10-32-302", 2, modes),
        ("brickwork-512-10-32-302", 16, dict(modes, polar_sweep=False)),
    ):
        with pytest.raises(ValueError, match="Unsupported exact edge"):
            placement._select_placement(case, samples(), world, flags, True, exact=True)


def test_frozen_placement_uses_benchmark_bytes_on_every_host(calibration, monkeypatch):
    name = "brickwork-32-14-32-302"
    _, frozen = placement.sharded_gates(placement.CASES[name])
    group = calibration[0]
    for row in [group, *group["series"]]:
        row.update(frozen)
        row["rank_ownership"] = [dict(rank, **frozen) for rank in row["rank_ownership"]]

    def forbid_generation(*args):
        pytest.fail("Frozen placement regenerated gates")

    monkeypatch.setattr(placement, "gates_for", forbid_generation)
    monkeypatch.setattr(placement, "_fingerprint", forbid_generation)
    plan = placement.compile_placement(calibration)
    entry = plan["choices"][name]
    assert entry["fingerprint"] == frozen
    args = (plan, plan["identities"], plan["modes"])
    assert placement.replay_placements(*args, frozen_inputs=True) == {name: (0.5, 0)}
    with pytest.raises(ValueError, match="input policy"):
        placement.replay_placements(*args, frozen_inputs=False)
    for key in frozen:
        with monkeypatch.context() as patch:
            patch.setitem(entry["fingerprint"], key, "0" * 64)
            with pytest.raises(ValueError, match="Changed circuit"):
                placement.replay_placements(*args, frozen_inputs=True)
        for obj in (group["series"][1], group["series"][2]["rank_ownership"][3]):
            with monkeypatch.context() as patch:
                patch.setitem(obj, key, "0" * 64)
                with pytest.raises(ValueError, match="placement inputs"):
                    placement.compile_placement(calibration)


def test_frozen_replay_distinguishes_selection_and_confirmation(calibration):
    name = "brickwork-32-14-32-302"
    _, frozen = placement.sharded_gates(placement.CASES[name])
    source = calibration[0]["series"][0]

    def trial(edge, t):
        return dict(
            source,
            **frozen,
            edge_sites=edge,
            samples_ms=[t] * 5,
            balanced_reference_fidelity=1.0,
            balanced_reference_norm2=1.0,
            rank_ownership=[
                dict(
                    rank,
                    **frozen,
                    sites=[i + edge],
                    shard_sha256=["a" * 64] * 6,
                    validated_shard_sha256="a" * 64,
                )
                for i, rank in enumerate(source["rank_ownership"])
            ],
        )

    series = [
        dict(trial(e, (80 if e == 3 else 100) + i / 100), cost_floor=f)
        for i, (f, e) in enumerate(placement.placement_sweep(True))
    ]
    groups = [dict(series[-1], series=series)]
    raw = json.dumps(placement.compile_placement(groups)).encode()
    blocks = [
        trial(e, t) for e, t in zip((0, 3, 3, 0), (110, 90, 91, 111), strict=True)
    ]
    report = dict(
        blocks[1],
        paired=blocks,
        placement_plan_sha256=hashlib.sha256(raw).hexdigest(),
        requested_cost_floor=0.35,
        placement_calibrated=True,
    )

    def check():
        return placement.verify_placement_replay(groups, raw, [report])[name]

    assert check()["confirmed"]
    with pytest.raises(ValueError, match="Incomplete"):
        placement.verify_placement_replay(groups, raw, [])
    with pytest.raises(ValueError, match="summary"):
        placement.verify_placement_replay(groups, raw + b" ", [report])
    blocks[2]["samples_ms"] = [106] * 5
    assert not check()["confirmed"]
    blocks[2]["samples_ms"] = series[0]["samples_ms"]
    with pytest.raises(ValueError, match="repeated timing"):
        check()
    blocks[2]["samples_ms"] = [91] * 5
    blocks[2]["rank_ownership"][0]["shard_sha256"][1] = "b" * 64
    with pytest.raises(ValueError, match="outputs"):
        check()
    blocks[2]["rank_ownership"][0]["shard_sha256"][1] = "a" * 64
    blocks[2]["edge_sites"] = 5
    with pytest.raises(ValueError, match="order"):
        check()
    blocks[2]["edge_sites"] = 3
    series[1]["samples_ms"] = [93] * 5
    with pytest.raises(ValueError, match="calibration"):
        check()
