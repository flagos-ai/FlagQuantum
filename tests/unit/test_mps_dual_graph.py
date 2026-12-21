"""Forward-only replay checks, including routing without CUDA."""

import pytest
import torch

import flagquantum as fq
from benchmarks.mps_dual_graph import _graph_report
from benchmarks.mps_forward_parity import Case, dense, flatten, gates_for
from benchmarks.mps_small_bonds import REPEATS
from flagquantum.simulation.mps.dual_graph import (
    DualGraph,
    _decision,
    _metrics,
    _trajectory,
)

pytestmark = pytest.mark.unit


def solve(x, rank, *, device_report):
    assert device_report == "routing"
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    roots = s[:, :rank].sqrt()
    info = torch.tensor(
        [[1.0, 0.0, s[:, rank:].square().sum().item()]], dtype=torch.float64
    )
    return u[:, :, :rank] * roots[:, None, :], v[:, :rank, :] * roots[:, :, None], info


@pytest.mark.parametrize("product", [True, False])
@pytest.mark.parametrize("n", [4, 5, 6])
def test_routes(product, n):
    rng = torch.Generator().manual_seed(41 + n)
    gates = []
    for w in [(2,), (n - 1, 0), (1,), (2, 0), (3, 1), (2, 3), (0, n - 1)]:
        m = torch.randn((2 ** len(w),) * 2, generator=rng, dtype=torch.complex128)
        gates.append((w, torch.linalg.qr(m).Q))
    sites, info, splits = _trajectory(
        n,
        gates,
        2 ** (n // 2),
        torch.tensor([1, 0], dtype=torch.complex128).view(1, 2, 1),
        solve,
        product,
    )
    torch.testing.assert_close(flatten(sites), dense(n, gates), atol=1e-12, rtol=1e-12)
    assert len(info) == len(splits)
    assert sum(a[3] for a in splits) == sum(
        2 * (abs(w[0] - w[1]) - 1) for w, _ in gates if len(w) == 2
    )


def test_cycle():
    n = 8
    gates = [(w, m.cdouble()) for w, m in gates_for(Case("qaoa", n, 1, 8, 214))]
    sites, _, splits = _trajectory(
        n,
        gates,
        8,
        torch.tensor([1, 0], dtype=torch.complex128).view(1, 2, 1),
        solve,
        True,
        2 * n - 1,
    )
    assert any(cycle and rank == 4 and full > 4 for _, full, rank, _, cycle in splits)
    torch.testing.assert_close(flatten(sites), dense(n, gates), atol=1e-11, rtol=1e-11)


def test_overlap_and_invalid():
    zero = torch.tensor([1, 0], dtype=torch.complex128).view(1, 2, 1)
    one = torch.ones(1, 1, dtype=zero.dtype)
    for y, reason in [
        (zero * 1j, "accepted"),
        (zero * 1.001, "disagreement"),
        (zero.flip(1), "disagreement"),
        (zero * 0, "invalid"),
    ]:
        values = _metrics([zero], [y], one).tolist()
        assert _decision(values, 0).reason == reason
        assert _decision(values, 1).reason == "invalid"
    assert _decision([1.0, 1.0, float("nan")], 0).reason == "invalid"
    assert _decision([1.0, 1.0, 2.0], 0).reason == "invalid"


def test_route_audit():
    r = vars(_decision([1.0, 1.0, 1.0], 0))
    reports = [r] * (REPEATS + 2)
    assert _graph_report(reports) == "accepted"
    for change in [
        dict(invalid=1),
        dict(infidelity=1e-2),
        dict(reason="invalid", invalid=1),
        dict(norm_delta=float("nan")),
    ]:
        with pytest.raises(ValueError):
            _graph_report(reports[:-1] + [dict(r, **change)])
    with pytest.raises(ValueError):
        _graph_report(reports[:-1])


def circuit(gates, n, device):
    c = fq.Circuit(n, dtype=torch.complex128, device=torch.device(device))
    for w, m in gates:
        c.any(*w, matrix=m.cdouble().to(device), name="prebuilt")
    return c


def test_constraints():
    c = circuit([((0, 1), torch.eye(4))], 2, "cpu")
    with pytest.raises(ValueError, match="no_grad"):
        DualGraph(c, 2)
    with torch.no_grad():
        with pytest.raises(ValueError, match="CUDA"):
            DualGraph(c, 2)
        with pytest.raises(ValueError, match="no_grad"):
            DualGraph(c, 9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("overlap", [False, True])
@torch.no_grad()
def test_replay_updates_and_ownership(
    overlap,
):
    n = 5
    gates = gates_for(Case("random", n, 3, 4, 215))
    original = circuit(gates, n, "cuda:0")
    g = DualGraph(original, 4, overlap_probe=overlap)
    a, _ = g(original)
    before = [x.clone() for x in a.tensors]
    identity = [(w, torch.eye(m.shape[0])) for w, m in gates]
    b, report = g(circuit(identity, n, "cuda:0"))
    assert report.reason == "accepted"
    torch.testing.assert_close(
        flatten([x[0].cpu() for x in b.tensors]), dense(n, identity)
    )
    assert all(torch.equal(x, y) for x, y in zip(a.tensors, before, strict=True))
    c, _ = g(original)
    torch.testing.assert_close(
        flatten([x[0].cpu() for x in c.tensors]),
        dense(n, gates),
        atol=1e-10,
        rtol=1e-10,
    )
    with pytest.raises(ValueError, match="topology"):
        g(circuit(gates[:-1], n, "cuda:0"))
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        pytest.raises(ValueError, match="stream"),
    ):
        g(original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
def test_rejection_refresh(monkeypatch):
    import flagquantum.simulation.mps.dual_graph as dg

    gates = [((0, 1), torch.eye(4))]
    c = circuit(gates, 2, "cuda:0")
    graph = DualGraph(c, 2, skip_rejected=True)
    with monkeypatch.context() as patch:
        patch.setattr(
            dg, "_decision", lambda *args: dg.GraphReport("invalid", 1, 0.0, 0.0)
        )
        a, r = graph(c)
        assert r.reason == "invalid"
    b, r = graph(c)
    assert r.reason == "prior_rejection"
    assert a.tensors[0].data_ptr() != b.tensors[0].data_ptr()
    swapped = [((0, 1), torch.eye(4).flip(0))]
    x, r = graph(circuit(swapped, 2, "cuda:0"))
    assert r.reason == "accepted"
    torch.testing.assert_close(
        flatten([t[0].cpu() for t in x.tensors]), dense(2, swapped)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
def test_cycle_recheck():
    n = 6
    gates = gates_for(Case("qaoa", n, 1, 8, 22))
    graph = DualGraph(circuit(gates, n, "cuda:0"), 8)
    gates[n] = ((0, 1), torch.eye(4, dtype=torch.complex64).flip(0))
    x, r = graph(circuit(gates, n, "cuda:0"))
    assert r.reason == "structure"
    torch.testing.assert_close(
        flatten([t[0].cpu() for t in x.tensors]),
        dense(n, gates),
        atol=1e-10,
        rtol=1e-10,
    )


def test_bypass_requires_first_rejection():
    first = vars(_decision([1.0, 1.0, 0.0], 0))
    bypass = dict(reason="prior_rejection", invalid=0, infidelity=None, norm_delta=None)
    reports = [first] + [bypass] * (REPEATS + 1)
    assert _graph_report(reports, skip_rejected=True) == "disagreement"
    with pytest.raises(ValueError):
        _graph_report(reports)
    reports[0] = vars(_decision([1.0, 1.0, 1.0], 0))
    with pytest.raises(ValueError):
        _graph_report(reports, skip_rejected=True)


@pytest.mark.parametrize("interval", [0, -1, True, 1.5])
def test_invalid_retry_interval(interval):
    with pytest.raises(ValueError, match="retry_interval"):
        DualGraph(None, 2, retry_interval=interval)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
def test_backoff_recomputes_and_resets(monkeypatch):
    import flagquantum.simulation.mps.dual_graph as dg

    a = [((0, 1), torch.eye(4))]
    b = [((0, 1), torch.eye(4).flip(0))]
    graph = DualGraph(circuit(a, 2, "cuda:0"), 2, retry_interval=3)
    decide = dg._decision
    bad = iter([True, True, False, True, False])

    def probe(*args):
        return dg.GraphReport("invalid", 1, 0.0, 0.0) if next(bad) else decide(*args)

    monkeypatch.setattr(dg, "_decision", probe)
    expected = [
        "invalid",
        "invalid",
        "backoff",
        "backoff",
        "accepted",
        "invalid",
        "accepted",
    ]
    for i, reason in enumerate(expected):
        gates = b if i % 2 else a
        state, r = graph(circuit(gates, 2, "cuda:0"))
        assert r.reason == reason
        torch.testing.assert_close(
            flatten([t[0].cpu() for t in state.tensors]), dense(2, gates)
        )
        if i == 1:
            with pytest.raises(ValueError, match="topology"):
                graph(circuit(a + b, 2, "cuda:0"))


def test_prefix_and_suffix_preserve_product_labels_and_cycle():
    from flagquantum.simulation.mps.dual_graph import _checkpoint, _invalid

    wires = ((0, 1),) * 63 + ((0,), (3, 1)) + ((0, 1),) * 63
    assert _checkpoint(wires) == 65
    assert _checkpoint(wires[:65]) == 0
    assert _checkpoint(((0, 65),)) == 0
    n = 8
    gates = [(w, m.cdouble()) for w, m in gates_for(Case("qaoa", n, 1, 8, 214))]
    z = torch.tensor([1, 0], dtype=torch.complex128).reshape(1, 2, 1)
    end = n + 2
    untouched = set(range(n))
    initial, a, prefix = _trajectory(
        n, gates[:end], 8, z, solve, True, 2 * n - 1, untouched=untouched
    )
    assert untouched == set(range(3, n))
    old = [x.clone() for x in initial]
    sites, b, suffix = _trajectory(
        n,
        gates[end:],
        8,
        z,
        solve,
        True,
        2 * n - 1,
        initial=initial,
        untouched=untouched.copy(),
        start=end,
    )
    expected, r, splits = _trajectory(n, gates, 8, z, solve, True, 2 * n - 1)
    assert prefix + suffix == splits
    assert torch.equal(torch.cat([a, b]), r)
    assert all(torch.equal(x, y) for x, y in zip(initial, old, strict=True))
    assert all(torch.equal(x, y) for x, y in zip(sites, expected, strict=True))
    assert (
        _invalid(
            torch.tensor([[1, 0, 0], [0, 0, 0], [1, float("nan"), 0], [1, 0, -1]])
        ).item()
        == 3
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("overlap", [False, True])
@torch.no_grad()
def test_lazy_suffix_after_bad_prefix(
    overlap,
):
    from benchmarks.mps_frozen_inputs import trial_gates
    from benchmarks.mps_roundoff import PAIRS

    source, case = next((s, c) for s, c in PAIRS if c.name == "random-9-8-3-933")
    gates = trial_gates(source)
    base = circuit(gates, case.wires, "cuda:0")
    plan = DualGraph(base, case.cap, overlap_probe=overlap, early_check=True)
    assert plan._stop and plan._graph is None
    _, rejection = plan(base)
    assert rejection.invalid and plan._graph is None
    identity = [(w, torch.eye(m.size(0))) for w, m in gates]
    other = circuit(identity, case.wires, "cuda:0")
    out, r = plan(other)
    assert r.reason == "accepted" and plan._graph is not None
    torch.testing.assert_close(
        flatten([x[0].cpu() for x in out.tensors]), dense(case.wires, identity)
    )
    _, r = plan(base)
    assert r == rejection
    out2, r = plan(other)
    assert r.reason == "accepted"
    assert out.truncation_records == out2.truncation_records
    assert all(
        torch.equal(x, y) for x, y in zip(out.tensors, out2.tensors, strict=True)
    )


@pytest.mark.parametrize("family", ["random", "qaoa", "tfim"])
def test_phase_probe_tracks_packed_updates_without_mutating_inputs(family):
    from flagquantum.simulation.mps.dual_graph import _phase_probe

    n = 5
    gates = [(w, m.cdouble()) for w, m in gates_for(Case(family, n, 3, 4, 218))]
    packed = torch.cat([m.flatten() for _, m in gates])
    views = [
        (w, x.view_as(m))
        for (w, m), x in zip(
            gates, packed.split([m.numel() for _, m in gates]), strict=True
        )
    ]
    for conjugate in (False, True):
        if conjugate:
            packed.conj_physical_()
        before = packed.clone()
        probe = _phase_probe(packed, views)
        assert torch.equal(before, packed)
        assert [w for w, _ in probe] == [w for w, _ in gates]
        assert not torch.equal(probe[0][1], views[0][1])
        torch.testing.assert_close(
            dense(n, probe),
            dense(n, views) * (0.6 + 0.8j) ** len(gates),
            atol=1e-12,
            rtol=1e-12,
        )
        probe[-1][1].zero_()
        assert torch.equal(before, packed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("seed", [28125, 28144, 28147])
@pytest.mark.parametrize("overlap", [False, True])
@torch.no_grad()
def test_phase_probe_sensitive_qaoa(overlap, seed, monkeypatch):
    pytest.importorskip("mpmath")
    from benchmarks.mps_forward_parity import fidelity, inner
    from benchmarks.mps_layer_parity import reference

    monkeypatch.setenv("FQ_MPS_PRODUCT_SWAP_RANK", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "1")
    case = Case("qaoa", 9 + seed % 2, 6, 3, seed)
    gates = gates_for(case)
    ref, _ = reference(case, gates)
    assert ref is not None
    base = circuit(gates, case.wires, "cuda:0")
    plan = DualGraph(
        base,
        case.cap,
        overlap_probe=overlap,
        early_check=True,
        routed=True,
        retry_interval=11,
    )
    conjugate = circuit(
        [(w, m.conj_physical()) for w, m in gates], case.wires, "cuda:0"
    )
    for current, expected in (
        (base, ref),
        (conjugate, [x.conj_physical() for x in ref]),
    ):
        state, _ = plan(current)
        actual = [x[0].cpu() for x in state.tensors]
        assert abs(1 - fidelity(actual, expected)) <= 1e-5
        assert abs(inner(actual, actual).real - inner(expected, expected).real) <= 1e-4


@pytest.mark.parametrize("stride", [1, 2])
def test_physical_contraction_handles_unequal_bonds(stride):
    rng = torch.Generator().manual_seed(594)

    def chain(widths):
        return [
            torch.randn(
                (left, 2, right * stride), generator=rng, dtype=torch.complex128
            )[:, :, ::stride]
            for left, right in zip(widths[:-1], widths[1:], strict=True)
        ]

    x = chain([1, 2, 3, 1, 2, 1])
    y = chain([1, 1, 2, 4, 2, 1])
    a, b = flatten(x), flatten(y)
    expected = torch.stack((a.vdot(a).real, b.vdot(b).real, a.vdot(b).abs()))
    one = torch.ones(1, 1, dtype=a.dtype)
    torch.testing.assert_close(
        _metrics(x, y, one, fused_physical=True), expected, atol=1e-12, rtol=1e-12
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@torch.no_grad()
def test_overlap_on_nondefault_stream():
    with torch.cuda.stream(torch.cuda.Stream()):
        n = 5
        gates = gates_for(Case("random", n, 3, 4, 765))
        changed = [(w, m.conj_physical()) for w, m in gates]
        inputs = [circuit(g, n, "cuda:0") for g in (gates, changed)]
        baseline = DualGraph(inputs[0], 4)
        concurrent = DualGraph(inputs[0], 4, overlap_probe=True)
        for j in range(10):
            current = inputs[j % 2]
            a, r = baseline(current)
            b, s = concurrent(current)
            assert r.reason == s.reason
            assert a.truncation_records == b.truncation_records
            assert all(
                torch.equal(u, v) for u, v in zip(a.tensors, b.tensors, strict=True)
            )


def test_capture_probe_stream_reuses_workspace(monkeypatch):
    from types import SimpleNamespace

    from flagquantum.simulation.mps import wide_projection as wp

    main = SimpleNamespace(device="cuda:0")
    other = SimpleNamespace(device="cuda:1")
    side = object()
    second = object()
    streams = iter([main, side, second])
    monkeypatch.setattr(wp._cache, "probes", {})
    monkeypatch.setattr(torch.cuda, "Stream", lambda *, device: next(streams))
    assert wp._capture_probe_stream(main) is side
    assert wp._capture_probe_stream(other) is second
    assert wp._capture_probe_stream(main) is side
