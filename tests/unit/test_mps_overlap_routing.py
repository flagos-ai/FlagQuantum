"""Opposite-order calibration and held-out replay checks."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks import mps_overlap_routing as routing
from benchmarks.mps_strong_scaling import _check_forward_modes
from flagquantum.runtime.executors.mps.routing import (
    OVERLAP_ORDER,
    select_forward_overlap,
)

pytestmark = [pytest.mark.unit, pytest.mark.benchmark_contract]


def test_both_orders_tail_and_equivalence():
    blocks = [[v] * 5 for v in (100, 95, 80, 80, 95, 100)]
    ok = [True] * 6

    def choose():
        return select_forward_overlap(blocks, equivalent=ok)

    assert choose() == "wire"
    blocks[3][-1] = 100
    assert choose() == "layer"
    blocks[3][-1] = 80
    ok[2] = False
    assert choose() == "layer"
    blocks[4] = [96] * 5
    assert choose() == "off"
    ok[5] = False
    with pytest.raises(ValueError, match="reference"):
        choose()
    ok[5] = True
    blocks[3][0] = float("nan")
    with pytest.raises(ValueError):
        choose()


def test_raw_rank_replay():
    def block(mode, v):
        return dict(
            mode=mode,
            ranks=[
                dict(rank=i, ms=[v if i else 1] * 5, equivalent=True) for i in range(2)
            ],
        )

    data = dict(
        selected="wire",
        calibration_ms=500,
        calibration=[
            block(m, v)
            for m, v in zip(OVERLAP_ORDER, (10, 9, 7, 7, 9, 10), strict=True)
        ],
        replay=[
            block(m, v)
            for m, v in zip(
                ("off", "wire", "wire", "off"), (10, 20, 20, 10), strict=True
            )
        ],
        latency_ratio=2.0,
    )

    def check():
        return routing.verify_overlap(data, 2, 5, skip=False)

    assert check() == "wire"
    for obj, key, bad in [
        (data, "selected", "off"),
        (data, "calibration_ms", 5),
        (data, "latency_ratio", 1.0),
        (data["replay"][0], "mode", "wire"),
        (data["calibration"][1]["ranks"][0], "rank", False),
        (data["replay"][2]["ranks"][1], "equivalent", False),
        (data["calibration"][3]["ranks"][1], "ms", [0] * 5),
    ]:
        original = obj[key]
        obj[key] = bad
        with pytest.raises(ValueError):
            check()
        obj[key] = original


def test_no_exchange():
    row = dict(selected="off", skipped=True)
    assert routing.verify_overlap(row, 1, 5, skip=True) == "off"
    with pytest.raises(ValueError):
        routing.verify_overlap(dict(row, skipped=1), 1, 5, skip=True)
    with pytest.raises(ValueError, match="Mixed"):
        _check_forward_modes([{}, dict(overlap_selection=row)])


def test_reject_changed_candidates(monkeypatch):
    monkeypatch.setattr(routing.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(routing.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(routing.dist, "barrier", lambda: None)
    monkeypatch.setattr(routing, "all_gather_json", lambda x: [x])

    def run(mode):
        return SimpleNamespace(
            shard_state=SimpleNamespace(
                local_tensors={0: torch.tensor([mode == "layer"])}
            ),
            truncation_records=(mode == "wire",),
        )

    data = routing.calibrate_overlap(
        run, torch.device("cpu"), 5, reuse=False, skip=False
    )
    assert data["selected"] == "off"
    assert [b["ranks"][0]["equivalent"] for b in data["calibration"]] == [
        True,
        False,
        False,
        False,
        False,
        True,
    ]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ([9] * 5, [9] * 5, "wire"),
        ([9] * 5, [9] * 4 + [10.6], "off"),
        ([9] * 5, [10] * 5, "off"),
        ([9.6] * 5, [9.6] * 5, "off"),
        ([9] * 5, [9] * 4 + [10.5], "wire"),
    ],
)
def test_profile_admission(first, second, expected):
    replay = [
        {"ranks": [dict(rank=0, equivalent=True, ms=values)]}
        for values in ([10] * 5, first, second, [10] * 5)
    ]
    ratio = (first[0] * second[0]) ** 0.5 / 10
    data = dict(selected="wire", latency_ratio=ratio, replay=replay)
    assert routing.deployment_mode(data, 1, 5) == expected
    assert data["selected"] == "wire"


def test_no_profile_for_empty_or_missing_cases():
    with pytest.raises(ValueError, match="Empty"):
        routing.audit_profile_replay(b"[]", [], cpu=True)
    with pytest.raises(ValueError, match="requested cases"):
        routing.load_profiles([], ["missing"], [], {}, cpu=True, local_world=1)
    assert routing.deployment_mode({"selected": "off", "skipped": True}, 1, 5) == "off"
