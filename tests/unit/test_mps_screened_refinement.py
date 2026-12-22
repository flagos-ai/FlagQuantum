"""Only publish a successful, checked refinement without changing graph policy."""

from types import SimpleNamespace

import pytest
import torch

from benchmarks.mps_mutable_audit import direct_comparison, verify_native
from flagquantum.simulation.mps import native_prefix as native
from flagquantum.simulation.mps.forward_planner import ForwardPlanner

pytestmark = pytest.mark.unit


def test_refinement_requires_preview_and_native_solver():
    with pytest.raises(ValueError, match="requires preview"):
        native.NativePrefixGraph(None, 7, library=None, refine_screened=True)
    with pytest.raises(ValueError, match="native library"):
        ForwardPlanner(refine_screened=True)
    with pytest.raises(TypeError, match="boolean"):
        ForwardPlanner(refine_screened=1)


@pytest.mark.parametrize("outcome", ["hit", "miss", "error", "disagree", "nan"])
def test_refine_preserves_decision_and_route(monkeypatch, outcome):
    graph = object.__new__(native.NativePrefixGraph)
    graph._refine_screened = True
    graph._cap, graph._device = 7, "cpu"
    graph._proposal, graph._hint = (26, "left"), None
    state = SimpleNamespace(tensors=[torch.ones(1, 1, 2, 1)])
    other = SimpleNamespace(tensors=[torch.ones(1, 1, 2, 1)])
    r = native.GraphReport("accepted", 0, 1e-9, 1e-6, 1)
    monkeypatch.setattr(native.DualGraph, "__call__", lambda *args: (state, r))
    monkeypatch.setattr(native, "_inputs", lambda *args: (2, [((0,), torch.eye(2))]))

    def solve(host, *, hint):
        assert hint == graph._proposal
        graph.native_report = (*hint, 0.0, 0.0)
        if outcome == "error":
            raise ArithmeticError
        return None if outcome == "miss" else other

    diff = {"nan": float("nan"), "disagree": 1e-3}.get(outcome, 0.0)
    monkeypatch.setattr(graph, "_attempt", solve)
    monkeypatch.setattr(native, "_probe", lambda *args: (diff, 0.0))
    actual, report = graph(None)
    assert report is r and graph._hint is None
    assert actual is (other if outcome == "hit" else state)
    assert graph.refinement_report is (outcome == "hit")
    assert (graph.native_report is not None) == (outcome == "hit")
    for reason, count in (("accepted", 0), ("accepted", 1), ("invalid", 1)):
        quiet = native.GraphReport(reason, 0, 1e-8, 1e-7, count)
        monkeypatch.setattr(native.DualGraph, "__call__", lambda *args: (state, quiet))
        assert graph(None)[0] is state
        assert graph.refinement_report is graph.native_report is None


def test_native_audit_refinement_requires_report_and_correct_cut():
    row = dict(
        reason="accepted",
        screened=1,
        infidelity=2e-8,
        norm_delta=1e-7,
        native=(26, "left", 0.0, 0.0),
        preview=None,
        prefix_errors=None,
        refined=True,
    )

    def check(**updates):
        verify_native(
            [(0, 0, "graph", 1.0, dict(row, **updates), None)],
            True,
            preview=True,
            proposal=(26, "left"),
            refine_screened=True,
        )

    check()
    check(refined=False, native=None)
    check(refined=None, native=None, screened=0)
    for changes in (
        dict(screened=0),
        dict(refined=False),
        dict(refined=None, native=None),
        dict(native=(26, "center", 0.0, 0.0)),
    ):
        with pytest.raises(ValueError):
            check(**changes)


def test_anchor_exposes_common_error_without_changing_driver():
    graph = dict(reference=0.25, norm2=1.0, anchor_delta=2e-5)
    other = dict(graph, vs_graph=1.0)
    checks = [dict(graph=graph, gesvd=other, gesvdj=other)]
    row = dict(independent=list(checks[0]), checks=checks, anchor_fidelity=0.25002)
    result = direct_comparison([row], dict(graph=1.0, gesvd=3.0, gesvdj=4.0))
    assert result["best"] == "gesvd" and result["aligned"]
    assert not result["anchored"] and result["speedup"] == 3.0


def test_frozen_updates_keep_topology_and_separate_calibration():
    from benchmarks.mps_forward_parity import gate_digest
    from benchmarks.mps_frozen_inputs import update_cases

    digests = set()
    for calibration, start, size in [(True, 48100, 24), (False, 52100, 32)]:
        rows = list(update_cases(calibration=calibration))
        assert [s for s, _, _ in rows] == [
            s for i in range(2) for s in range(start + i, start + size, 2)
        ]
        assert [c.wires for _, c, _ in rows] == (
            [9] * (size // 2) + [10] * (size // 2)
        )
        for _, case, gates in rows:
            assert case.depth == 8 and case.cap == 7
            digests.add(gate_digest(gates))
    assert len(digests) == 56


@pytest.mark.parametrize(
    "profile,size", [("training", 3), ("direct", 7), ("probe", 4), ("retention", 2)]
)
def test_update_schedule_balances_each_timed_position(profile, size):
    from benchmarks.mps_update_forward import schedule, visit_count

    for i in range(16):
        orders = [schedule(profile, i, j) for j in range(1, visit_count(profile))]
        assert len(orders) % size == 0
        assert len(set(orders[0])) == size
        for position in zip(*orders, strict=True):
            for k in orders[0]:
                assert position.count(k) == len(orders) // size


def test_update_audit_rejects_skipped_solve_and_mutated_output():
    from benchmarks.mps_update_audit import _verify_modes

    report = dict(reason="accepted", screened=1, infidelity=1e-7, norm_delta=0.0)
    sites = [torch.tensor([1.0])]
    out = {
        k: (1.0, sites, dict(report, refined=False if k == "after" else None), None, [])
        for k in ("before", "after", "select")
    }
    _verify_modes(out, (26, "left"))
    out["after"][2]["refined"] = None
    with pytest.raises(ValueError, match="threshold"):
        _verify_modes(out, (26, "left"))
    out["after"][2]["refined"] = False
    out["select"] = (1.0, [torch.tensor([0.0])], *out["select"][2:])
    with pytest.raises(ValueError, match="unchanged"):
        _verify_modes(out, (26, "left"))


def test_update_summary_never_extrapolates_from_selected_inputs():
    from benchmarks.mps_update_audit import summarize

    rows = [
        dict(
            seed=i,
            passed={"before": True},
            times={"before": 1.0},
            reports=[{"before": {"refined": None}}],
            max_error={"before": 0.0},
            direct={"before": d},
        )
        for i, d in enumerate(
            [
                dict(best="gesvd", anchored=True, speedup=2.0),
                dict(best="gesvdj", anchored=False, speedup=4.0),
                dict(best=None, speedup=None),
            ]
        )
    ]
    summary = summarize(rows)["before"]
    assert summary["aligned_count"] == 1 and summary["aligned_speedup"] == 2.0
    assert summary["suite_speedup"] is None
    assert summary["no_driver"] == [2] and summary["unaligned"] == [1]


def test_new_input_52110_still_triggers_standard_refinement(monkeypatch):
    from benchmarks.mps_update_forward import _SelectiveGraph

    # Recorded probe from the 9-wire plan after the initial backoff ended.
    decision = native.GraphReport(
        "accepted", 0, 1.9888762048392294e-7, 4.055416739645601e-7, 1
    )
    state = object()
    monkeypatch.setattr(native.DualGraph, "__call__", lambda *args: (state, decision))
    monkeypatch.setattr(native, "_inputs", lambda *args: (2, [((0,), torch.eye(2))]))
    for cls, expected in [(native.NativePrefixGraph, True), (_SelectiveGraph, False)]:
        graph = object.__new__(cls)
        graph._cap, graph._proposal, graph._refine_screened = 7, (26, "left"), True
        calls = []
        monkeypatch.setattr(graph, "_attempt", lambda *a, **kw: calls.append(kw))
        assert graph(None) == (state, decision)
        assert bool(calls) == expected
