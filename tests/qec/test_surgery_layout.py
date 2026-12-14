"""Check tile exclusion, resource timing and signed physical circuit fragments."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from math import sqrt

import pytest

import flagquantum as fq
from examples.qec import surgery_layout as layout
from examples.qec import surgery_tiles as tiles
from examples.qec.surgery_plan import _compile, _machine
from flagquantum.errors import CapabilityError

pytestmark = pytest.mark.unit


def test_spatial_exclusion_and_predecessors() -> None:
    source = fq.Circuit(6).cx(0, 5).cx(1, 4).cx(2, 3).t(2).t(1).cx(5, 3)
    plan = _compile(source)
    result = layout._layout(plan)
    rows = result["operations"]
    index = {s["index"]: s for s in rows}
    assert any(row["space_wait"] > 0 for row in rows)
    for left, right in combinations(rows, 2):
        if left["end"] > right["start"]:
            assert set(left["cells"]).isdisjoint(right["cells"])
    for op in plan["steps"]:
        row = index[op["index"]]
        assert row["start"] >= op["start"]
        assert all(index[i]["end"] <= row["start"] for i in op["predecessors"])
        for a, b in zip(row["path"], row["path"][1:], strict=False):
            assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
        if row["path"]:
            assert not set(row["path"][1:]).intersection(result["homes"])
            assert row["auxiliary"] not in row["path"]


def test_independent_lanes_can_run_together() -> None:
    rows = layout._layout(_compile(fq.Circuit(4).cx(0, 1).cx(2, 3)))["operations"]
    assert [r["start"] for r in rows] == [0, 0]
    assert set(rows[0]["cells"]).isdisjoint(rows[1]["cells"])


def test_reroute_or_refuse_when_blocked() -> None:
    plan = _compile(fq.Circuit(2).cx(1, 0))
    blocked = frozenset({(3, 0)})
    row = layout._layout(plan, blocked=blocked)["operations"][0]
    assert row["auxiliary"] == (3, 2)
    assert blocked.isdisjoint(row["cells"])
    with pytest.raises(CapabilityError, match="no route"):
        layout._layout(plan, blocked=blocked | {(3, 2)})
    with pytest.raises(CapabilityError, match="placement"):
        layout._layout(plan, blocked=frozenset({(3, 1)}))
    with pytest.raises(CapabilityError, match="no route"):
        layout._layout(_compile(fq.Circuit(1).t(0)), blocked=frozenset({(0, 1)}))


def test_factory_port_and_inventory_retimed() -> None:
    machine = replace(_machine(3), factory_period=2, initial_inventory=1)
    rows = layout._layout(_compile(fq.Circuit(3).t(0).t(1).t(2), machine))["operations"]
    assert rows[0]["start"] == 0
    assert all(row["inventory"]["after"] == 0 for row in rows)
    assert all(a["end"] <= b["start"] for a, b in zip(rows, rows[1:], strict=False))
    assert rows[-1]["inventory"]["discarded"] > 0


def test_storage_distance_and_capacity() -> None:
    source = fq.Circuit(2).cx(0, 1)
    result = layout._layout(_compile(source), physical_error=0.001, budget=1e-4)
    assert result["selected"]["distance"] > 3
    assert result["selected"]["modeled_union_bound"] <= 1e-4
    assert all(c["modeled_union_bound"] > 1e-4 for c in result["candidates"][:-1])
    with pytest.raises(CapabilityError, match="distance-three"):
        tiles._emit(result)
    with pytest.raises(CapabilityError, match="footprint"):
        layout._layout(
            _compile(source, replace(_machine(2), physical_qubit_budget=900))
        )
    with pytest.raises(ValueError, match="subthreshold"):
        layout._layout(_compile(source), physical_error=0.01)


@pytest.mark.parametrize("a,b", [(0, 2), (2, 0)])
def test_routed_bell_moves_target_back(a: int, b: int) -> None:
    pytest.importorskip("stim", minversion="1.16")
    source = fq.Circuit(3).h(a).cx(a, b)
    bundle = tiles._emit(layout._layout(_compile(source), physical_error=0))
    sim = tiles._run(bundle, (), seed=42)
    assert sim is not None
    for word in ("XIX", "ZIZ", "IZI"):
        assert (
            sim.peek_observable_expectation(tiles._observable(bundle["homes"], word))
            == 1
        )


def test_signed_t_preserves_phase() -> None:
    pytest.importorskip("stim", minversion="1.16")
    source = fq.Circuit(2).h(0).t(0).cx(0, 1)
    bundle = tiles._emit(layout._layout(_compile(source), physical_error=0))
    for word, expected in (("XX", 1 / sqrt(2)), ("YX", 1 / sqrt(2)), ("ZZ", 1.0)):
        result = tiles._sample(bundle, word, 1)
        assert result["trajectories"] == 6
        assert result["signed_accepted_mass"] == pytest.approx(1)
        assert result["signed_joint_expectation"] == pytest.approx(expected)


def test_noiseless_mixed_source_and_noisy_export() -> None:
    pytest.importorskip("stim", minversion="1.16")
    source = fq.Circuit(2).h(0).x(1).cx(0, 1).t(1).s(0).tdg(0).cx(1, 0)
    plan = _compile(source)
    clean = tiles._emit(layout._layout(plan, physical_error=0))
    assert tiles._sample(clean, "ZX", 1)["signed_joint_expectation"] == pytest.approx(
        -1
    )
    noisy = tiles._emit(layout._layout(plan))
    assert any("DEPOLARIZE2(0.0001)" in step["body"] for step in noisy["steps"])
    assert tiles._sample(noisy, "ZX", 1)["trajectories"] == 36


def test_noise_between_swaps_sharing_a_wire() -> None:
    stim = pytest.importorskip("stim", minversion="1.16")
    source = stim.Circuit("SWAP 0 1 0 2")
    result = tiles._remap(source, {0: 4, 1: 5, 2: 6}, 0.001)
    assert result == stim.Circuit(
        "SWAP 4 5\nDEPOLARIZE2(0.001) 4 5\nSWAP 4 6\nDEPOLARIZE2(0.001) 4 6"
    )
