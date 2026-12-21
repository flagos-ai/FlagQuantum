"""Planning uses topology and budgets only, without running either plan."""

import math

import pytest
import torch

from benchmarks.mps_mutable_forward import CAP16_PAIRS, WIDE_PAIRS, variants
from flagquantum.simulation.mps import forward_planner as fp


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, True, "1"])
def test_costs_reject_invalid(value):
    with pytest.raises(ValueError):
        fp.ForwardCosts(value, 1)
    with pytest.raises(ValueError):
        fp.ForwardCosts(1, value)


def test_no_break_even():
    with pytest.raises(ValueError):
        fp.ForwardCosts(-1, 1)
    for saving in (-1, 0):
        assert not fp.ForwardCosts(0, saving).use_graph(100)
    costs = fp.ForwardCosts(9, 3)
    assert not costs.use_graph(2)
    assert costs.use_graph(3)


@pytest.mark.parametrize("calls", [0, -1, True, None, 1.5])
def test_bad_budget_before_input_or_compile(calls):
    with pytest.raises(ValueError):
        fp.ForwardPlanner().plan(None, 8, calls=calls)


@pytest.mark.parametrize("pair", CAP16_PAIRS + WIDE_PAIRS)
def test_regular_layers(pair):
    s, c = pair
    gates = variants(s, prefix=c)[0]
    wires = tuple(w for w, _ in gates)
    shape = fp._brickwork(c.wires, wires)
    assert shape == (c.depth, sum(len(w) == 2 for w in wires))
    assert fp._brickwork(c.wires, wires[:-1]) is None
    assert fp._brickwork(c.wires, wires[::-1]) is None
    cold = fp._a800_costs(c.wires, c.cap, shape, False)
    if c.wires == 512:
        assert cold is None
    else:
        assert not cold.use_graph(16)
        assert cold.use_graph(256)
        assert fp._a800_costs(c.wires, c.cap, shape, True).use_graph(16)


def test_planner_scope_and_override(monkeypatch):
    s, c = CAP16_PAIRS[0]
    g = variants(s, prefix=c)[0]
    monkeypatch.setattr(fp, "_inputs", lambda x, cap: (c.wires, x))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A800")
    trace = []

    def make(backend):
        def build(*args, **kwargs):
            trace.append(backend)
            return backend

        return build

    monkeypatch.setattr(fp, "DualGraph", make("graph"))
    monkeypatch.setattr(fp, "NativePrefixGraph", make("native"))
    monkeypatch.setattr(fp, "ShortForward", make("short"))
    a = fp.ForwardPlanner()
    b = fp.ForwardPlanner(library="unused")
    assert a.plan(g, 16, calls=16) == "short"
    assert a.plan(g, 16, calls=160) == "graph"
    assert a.plan(g, 16, calls=16) == "graph"
    assert a.plan(g, 8, calls=16) == "short"
    assert b.plan(g, 16, calls=16) == "short"
    assert b.plan(g[::-1], 16, calls=16) == "native"
    assert trace == ["short", "graph", "graph", "short", "short", "native"]
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "other")
    assert b.plan(g, 16, calls=1) == "native"
    assert b.plan(g, 16, calls=1, costs=fp.ForwardCosts(8, 2)) == "short"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
@pytest.mark.parametrize("pair", [WIDE_PAIRS[1], CAP16_PAIRS[-1]])
def test_cuda_refresh_and_parity(pair):
    import flagquantum as fq

    source, c = pair
    circuits = []
    for g in variants(source, prefix=c):
        x = fq.Circuit(c.wires, device=torch.device("cuda:0"), dtype=torch.complex128)
        for w, m in g:
            x.any(*w, matrix=m.cdouble().cuda(), name="prebuilt")
        circuits.append(x)
    planner = fp.ForwardPlanner()
    plans = [
        planner.plan(circuits[0], c.cap, calls=n, costs=fp.ForwardCosts(4, 1))
        for n in (1, 16)
    ]
    assert isinstance(plans[0], fp.ShortForward)
    assert isinstance(plans[1], fp.DualGraph)
    from benchmarks.mps_forward_parity import fidelity, inner

    for x in circuits:
        sites = []
        for plan in plans:
            state, report = plan(x)
            assert report.reason == "accepted"
            sites.append([a[0].cpu() for a in state.tensors])
        a, b = sites
        assert abs(1 - fidelity(a, b)) <= 1e-5
        assert abs(inner(a, a).real - inner(b, b).real) <= 1e-4


def test_budgets_include_setup_and_late_stall():
    from benchmarks.mps_forward_budget import evaluate_budgets

    result = evaluate_budgets(
        fp.ForwardCosts(2, 1),
        short_setup=1,
        short_samples=[3, 3, 3, 3],
        graph_setup=4,
        graph_samples=[1, 1, 5, 1],
    )
    assert result["switch"] == 2
    assert result["crossover"] == 4
    assert result["regret"] == [1, 1, 1.1, 1]
    assert result["over_five_percent"] == [3]


@pytest.mark.parametrize("samples", [[], [0], [math.nan], [math.inf], [1, 2]])
def test_invalid_samples(samples):
    from benchmarks.mps_forward_budget import evaluate_budgets

    with pytest.raises(ValueError):
        evaluate_budgets(
            fp.ForwardCosts(2, 1),
            short_setup=1,
            short_samples=[3],
            graph_setup=4,
            graph_samples=samples,
        )


def test_disk_hint_and_compiled_geometry(monkeypatch):
    def gates(pair):
        source, case = pair
        return case.wires, variants(source, prefix=case)[0]

    a, b = gates(CAP16_PAIRS[0]), gates(CAP16_PAIRS[-1])
    monkeypatch.setattr(fp, "_inputs", lambda c, cap: c)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A800")
    monkeypatch.setattr(fp, "DualGraph", lambda *a, **kw: "graph")
    monkeypatch.setattr(fp, "ShortForward", lambda *a, **kw: "short")
    planner = fp.ForwardPlanner()
    with pytest.raises(TypeError, match="disk cache"):
        planner.plan(a, 16, calls=60, disk_cached=1)
    assert planner.plan(a, 16, calls=60) == "short"
    assert planner.plan(a, 16, calls=16, disk_cached=True) == "short"
    assert planner.plan(a, 16, calls=60, disk_cached=True) == "graph"
    assert planner.plan(b, 16, calls=16) == "graph"
    assert planner.plan(a, 8, calls=16) == "short"
    assert planner.plan(b, 8, calls=16) == "graph"  # Depth 9 is outside the cap-8 model.
    override = fp.ForwardCosts(1, 0)
    assert planner.plan(b, 16, calls=16, costs=override, disk_cached=True) == "short"
    assert fp.ForwardPlanner().plan(b, 16, calls=16) == "short"


def test_failed_build_does_not_warm(monkeypatch):
    s, c = CAP16_PAIRS[0]
    g = variants(s, prefix=c)[0]

    def fail(*args, **kwargs):
        raise RuntimeError("compile failed")

    monkeypatch.setattr(fp, "_inputs", lambda x, cap: (c.wires, x))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "A800")
    monkeypatch.setattr(fp, "DualGraph", fail)
    monkeypatch.setattr(fp, "ShortForward", lambda *a, **kw: "short")
    planner = fp.ForwardPlanner()
    with pytest.raises(RuntimeError, match="compile failed"):
        planner.plan(g, 16, calls=200)
    assert planner.plan(g, 16, calls=16) == "short"


@pytest.mark.parametrize("depth,pairs,threshold", [(5, 78, 143), (8, 92, 110)])
def test_cap_eight_endpoints(depth, pairs, threshold):
    n = 32 if depth == 5 else 24
    costs = fp._a800_costs(n, 8, (depth, pairs), False)
    assert not costs.use_graph(threshold - 1)
    assert costs.use_graph(threshold)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("fuse_layout", [False, True])
def test_planner_passes_graph_policies_to_graph_only(monkeypatch, native, fuse_layout):
    with pytest.raises(TypeError, match="sweep policy"):
        fp.ForwardPlanner(sweep_peak=1)
    monkeypatch.setattr(fp, "_inputs", lambda circuit, cap: (2, [((0,), torch.eye(2))]))
    monkeypatch.setattr(fp, "DualGraph", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(fp, "NativePrefixGraph", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(fp, "ShortForward", lambda *args, **kwargs: kwargs)
    for flag in (True, False):
        planner = fp.ForwardPlanner(
            library="unused" if native else None, sweep_peak=flag, fuse_layout=fuse_layout
        )
        costs = fp.ForwardCosts(2, 1)
        assert planner.plan(None, 8, calls=1, costs=costs) == {}
        options = planner.plan(None, 8, calls=3, costs=costs)
        assert options["shared_jacobi"] and options["sweep_peak"] is flag
        assert options["fuse_layout"] is fuse_layout
