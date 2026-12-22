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
