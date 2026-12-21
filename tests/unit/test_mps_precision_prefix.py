"""Independent checks for the experimental host-precision retry."""

import pytest
import torch

from benchmarks.mps_forward_parity import dense, flatten
from flagquantum.simulation.mps import precision_prefix as p

pytestmark = pytest.mark.unit
pytest.importorskip("mpmath")


@pytest.mark.parametrize("n", [4, 5, 6])
@torch.no_grad()
def test_reverse_and_rectangular(n):
    rng = torch.Generator().manual_seed(2 * n)
    gates = []
    for i in range(4):
        for w in ((i % n,), (n - 1, 0), (1, n - 2)):
            m = torch.randn((2 ** len(w),) * 2, dtype=torch.complex128, generator=rng)
            gates.append((w, torch.linalg.qr(m).Q))
    state, end, d = p.run_precision_prefix(n, gates, 2 ** (n // 2))
    assert end == 6 and d == 96
    assert state.local_swap_count == 4 * 2 * ((n - 2) + (n - 4))
    torch.testing.assert_close(
        flatten([a[0] for a in state.tensors]), dense(n, gates), atol=1e-11, rtol=1e-11
    )


@torch.no_grad()
def test_tiny_and_cutoff(monkeypatch):
    gate = torch.eye(4, dtype=torch.complex128)
    gate[3, 0] = 1e-20
    gates = [((0, 3), gate)]
    state, _, _ = p.run_precision_prefix(4, gates, 3)
    assert flatten([t[0] for t in state.tensors])[9].item() == pytest.approx(
        1e-20, abs=0, rel=1e-12
    )
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "roundoff")
    with pytest.raises(ValueError, match="numerical floor"):
        p.run_precision_prefix(4, gates, 3)


@torch.no_grad()
def test_retries_do_not_mix_prefixes(monkeypatch):
    gates = [
        ((0, 1), torch.eye(4, dtype=torch.complex128)),
        ((1,), torch.eye(2, dtype=torch.complex128)),
    ] * 4
    seen = []

    def compare(a, b):
        seen.append((a, b))
        return len(seen) == 2

    monkeypatch.setattr(p, "_run", lambda n, g, cap, end, d, target: (end, d))
    monkeypatch.setattr(p, "_agree", compare)
    assert p.run_precision_prefix(3, gates, 2)[1:] == (5, 96)
    assert seen == [((3, 48), (3, 96)), ((5, 48), (5, 96))]
    monkeypatch.setattr(p, "_agree", lambda a, b: False)
    with pytest.raises(RuntimeError, match="converge"):
        p.run_precision_prefix(3, gates, 2)


def test_invalid_gate():
    gate = torch.eye(4, dtype=torch.complex128)
    with pytest.raises(ValueError, match="no-grad"):
        p.run_precision_prefix(3, [((0, 1), gate)], 2)
    with torch.no_grad():
        for w in [(0, 0), (-1, 0), (0, 3), (0,)]:
            with pytest.raises(ValueError, match="static"):
                p.run_precision_prefix(3, [(w, gate)], 2)


@torch.no_grad()
def test_capped_prefix_preserves_records():
    from benchmarks.mps_balanced_reference import checked_sites
    from benchmarks.mps_forward_parity import fidelity, inner
    from benchmarks.mps_frozen_inputs import trial_gates
    from benchmarks.mps_precision_prefix import CASES

    source, case = CASES[0]
    gates = trial_gates(source)
    state, _, _ = p.run_precision_prefix(case.wires, gates, case.cap)
    records = state.truncation_records
    assert records and all(
        r.kept_rank == case.cap and r.original_rank > case.cap and r.cutoff == 0
        for r in records
    )
    assert state.truncation_errors == [
        r.discarded_weight for r in records if r.discarded_weight > 0
    ]
    sites = [t[0] for t in state.tensors]
    ref = checked_sites(case, gates)
    assert abs(1 - fidelity(sites, ref)) < 1e-8
    assert abs(inner(sites, sites).real - inner(ref, ref).real) < 1e-7


def test_failed_capture_cannot_pass(tmp_path, monkeypatch):
    from benchmarks import mps_precision_prefix as bench

    source, case = bench.CASES[0]
    monkeypatch.setattr(bench, "CASES", ((source, case),))
    data = dict(
        case=case.name,
        gate_sha256=bench.gate_digest(bench.trial_gates(source)),
        error="nonconvergent",
    )
    f = tmp_path / (case.name + ".pt")
    torch.save(data, f)
    assert not bench.audit(tmp_path)["passed"]
    data["gate_sha256"] = "wrong"
    torch.save(data, f)
    with pytest.raises(ValueError, match="identity"):
        bench.audit(tmp_path)


@pytest.mark.parametrize("transpose", [False, True])
def test_disconnected_spectrum(transpose):
    import mpmath

    ctx = mpmath.mp.clone()
    ctx.dps = 80
    x = ctx.zeros(6, 5)
    x[0, 2], x[2, 2], x[1, 1], x[3, 0] = 3j, 4, 7, ctx.mpf("1e-20")
    if transpose:
        x = x.H
    for cap in (2, 5):
        a, b, s = p._block_split(ctx, x, cap)
        assert ctx.almosteq(s[0], 7) and ctx.almosteq(s[1], 5)
        assert s[2] and s[3:] == [0, 0]
        assert ctx.norm(a * b - x) <= ctx.mpf("1.01e-20" if cap == 2 else "1e-70")
    a, b, s = p._block_split(ctx, ctx.zeros(4, 3), 2)
    assert not ctx.norm(a * b) and s == [0] * 3


@torch.no_grad()
def test_guard_reuses_or_recovers(monkeypatch):
    import flagquantum as fq
    from flagquantum.simulation.mps import precision_guard as guard

    circuit = fq.Circuit(4, dtype=torch.complex128)
    gate = torch.eye(4, dtype=torch.complex128)
    gate[3, 0] = 1e-20j
    gates = [
        ((3,), torch.tensor([[2, 1], [0, 1j]], dtype=torch.complex128)),
        ((3, 0), gate),
    ]
    for w, m in gates:
        circuit.any(*w, matrix=m, name="prebuilt")
    original = guard.run_mps(circuit, max_bond=3, cutoff=0.0)
    monkeypatch.setattr(guard, "run_mps", lambda *a, **kw: original)
    state, report = guard.run_guarded_mps(circuit, 3)
    assert state is original and report.prefix == 0
    monkeypatch.setattr(guard, "_probe", lambda *args: (0.0, 3e-5))
    state, report = guard.run_guarded_mps(circuit, 3)
    assert state is not original and report.prefix == 2 and report.digits == 96
    torch.testing.assert_close(
        flatten([a[0] for a in state.tensors]), dense(4, gates), atol=1e-32, rtol=1e-13
    )
    for cap in (1, 9, True):
        with pytest.raises(ValueError):
            guard.run_guarded_mps(circuit, cap)


def test_route_audit():
    from benchmarks.mps_roundoff import guard_route
    from benchmarks.mps_small_bonds import REPEATS

    gates = [((0, 1), torch.eye(4)), ((0,), torch.eye(2))] * 3
    fast = dict(infidelity=0.0, norm_delta=0.0, prefix=0, digits=0)
    retry = dict(fast, infidelity=1e-4, prefix=3, digits=96)
    reports = [retry] * (REPEATS + 2)
    assert guard_route(reports, gates) == 3
    for invalid in (
        reports[:-1],
        reports[:-1] + [fast],
        [dict(retry, prefix=1)] * len(reports),
    ):
        with pytest.raises(ValueError):
            guard_route(invalid, gates)


@pytest.mark.parametrize("family", ["random", "qaoa", "tfim"])
@torch.no_grad()
def test_double_frames_dense(family):
    from benchmarks.mps_forward_parity import Case, gates_for
    from flagquantum.simulation.mps.precision_frames import candidate, parity_gates

    n = 5
    g = [(w, m.cdouble()) for w, m in gates_for(Case(family, n, 3, 4, 542))]
    transformed = parity_gates(n, g)
    assert (transformed is None) == (family == "random")
    state = candidate(n, transformed or g, 4, schmidt=transformed is None)
    torch.testing.assert_close(
        flatten([t[0] for t in state.tensors]), dense(n, g), rtol=1e-11, atol=1e-11
    )
    assert state.local_swap_count == sum(
        2 * (abs(w[0] - w[1]) - 1) for w, _ in g if len(w) == 2
    )
    if transformed:
        g[n][1][1, 2] = 1e-20
        assert parity_gates(n, g) is None


@torch.no_grad()
def test_frame_tiny_reverse():
    from flagquantum.simulation.mps.precision_frames import candidate

    m = torch.eye(4, dtype=torch.complex128)
    m[3, 0] = 1e-20j
    gates = [((0,), torch.tensor([[2, 0], [0, 1]], dtype=m.dtype)), ((3, 0), m)]
    state = candidate(4, gates, 3, schmidt=True)
    torch.testing.assert_close(
        flatten([x[0] for x in state.tensors]), dense(4, gates), atol=1e-33, rtol=1e-12
    )


@pytest.mark.parametrize("accepted", [True, False])
@torch.no_grad()
def test_framed_retry(monkeypatch, accepted):
    import flagquantum as fq
    from benchmarks.mps_forward_parity import Case, gates_for
    from benchmarks.mps_roundoff import guard_route
    from benchmarks.mps_small_bonds import REPEATS
    from flagquantum.simulation.mps import precision_guard as guard

    gates = [(w, m.cdouble()) for w, m in gates_for(Case("qaoa", 4, 3, 3, 546))]
    circuit = fq.Circuit(4, dtype=torch.complex128)
    for w, m in gates:
        circuit.any(*w, matrix=m, name="prebuilt")
    errors = iter([(1e-4, 0.0), (0.0, 0.0 if accepted else 1e-4)])
    monkeypatch.setattr(guard, "_probe", lambda *args: next(errors))
    state, report = guard.run_guarded_mps(circuit, 3, framed=True)
    assert report.basis == "parity" and (report.prefix == 0) == accepted
    assert state.truncation_records and all(
        r.cutoff == 0 and r.kept_rank == 3 for r in state.truncation_records
    )
    probes = [vars(report)] * (REPEATS + 2)
    assert guard_route(probes, gates, framed=True) == report.prefix
    for change in [
        dict(candidate_infidelity=None),
        dict(basis="schmidt"),
        dict(candidate_norm_delta=1e-4 if accepted else 0.0),
    ]:
        with pytest.raises(ValueError):
            guard_route(probes[:-1] + [dict(probes[0], **change)], gates, framed=True)


@torch.no_grad()
def test_parity_disagreement_avoids_shared_suffix(monkeypatch):
    import flagquantum as fq
    from benchmarks.mps_forward_parity import Case, fidelity, gates_for, inner
    from benchmarks.mps_layer_parity import reference
    from flagquantum.simulation.mps import precision_guard as guard

    case = Case("qaoa", 9, 6, 3, 28144)
    gates = gates_for(case)
    circuit = fq.Circuit(case.wires, dtype=torch.complex128)
    for w, m in gates:
        circuit.any(*w, matrix=m.cdouble(), name="prebuilt")
    # BLAS implementations can disagree on the need for a retry.
    monkeypatch.setattr(guard, "_probe", lambda *args: (1e-3, 0.0))
    state, report = guard.run_guarded_mps(circuit, case.cap, framed=True)
    assert report.basis == "parity" and report.prefix == len(gates)
    ref, _ = reference(case, gates)
    actual = [x[0] for x in state.tensors]
    assert ref is not None
    assert abs(1 - fidelity(actual, ref)) <= 1e-8
    assert abs(inner(actual, actual).real - inner(ref, ref).real) <= 1e-7


@pytest.mark.parametrize("agree,err", [(True, 0.0), (False, 0.0), (True, 1e-3)])
@torch.no_grad()
def test_checkpoint_reuses_shadow_and_requires_both_checks(monkeypatch, agree, err):
    import flagquantum as fq
    from benchmarks.mps_roundoff import guard_route
    from benchmarks.mps_small_bonds import REPEATS
    from flagquantum.simulation.mps import precision_guard as guard

    circuit = fq.Circuit(4, dtype=torch.complex128)
    gates = []
    for w in [(1, 0), (2,), (3, 0), (1, 2), (0,), (0, 1)]:
        m = torch.eye(2 ** len(w), dtype=torch.complex128)
        gates.append((w, m))
        circuit.any(*w, matrix=m, name="prebuilt")
    seen = []
    errors = iter([1e-4, 1e-4, err])

    def check(g, state, cap, shadow):
        seen.append(shadow)
        return next(errors), 0.0

    monkeypatch.setattr(guard, "_probe", check)
    monkeypatch.setattr(guard, "_agree", lambda *args: agree)
    state, report = guard.run_guarded_mps(circuit, 3, framed=True)
    assert len(seen) == 3 and seen[0] is seen[1] is seen[2]
    expected = 3 if agree and err == 0 else 4
    assert report.checkpoint == 3 and report.prefix == expected
    torch.testing.assert_close(flatten([a[0] for a in state.tensors]), dense(4, gates))
    probes = [vars(report)] * (REPEATS + 2)
    assert guard_route(probes, gates, framed=True, wires=4) == expected
    for change in [
        dict(checkpoint=2),
        dict(checkpoint_infidelity=float("nan")),
        dict(prefix=7 - expected),
    ]:
        with pytest.raises(ValueError):
            guard_route(
                [dict(probes[0], **change)] * len(probes), gates, framed=True, wires=4
            )


@pytest.mark.parametrize("transpose", [True, False])
def test_rank_one_factor(transpose):
    import mpmath

    ctx = mpmath.mp.clone()
    ctx.dps = 60
    for x in [ctx.matrix([[1j], [ctx.mpf("1e-30")], [3]]), ctx.zeros(3, 1)]:
        if transpose:
            x = x.H
        a, b, s = p._split(ctx, x, 1)
        assert len(s) == 1 and ctx.almosteq(s[0], ctx.norm(x))
        assert ctx.norm(a * b - x) < ctx.mpf("1e-57")


def test_host_gates_materialize_views():
    from flagquantum.simulation.mps.precision_guard import _host_gates

    m = torch.randn(4, 4, dtype=torch.complex64)
    host = _host_gates([((1, 0), m.H), ((0,), m[:2, :2].conj())])
    assert not host[0][1].is_conj() and not host[1][1].is_conj()
    torch.testing.assert_close(host[0][1], m.H.cdouble())
    torch.testing.assert_close(host[1][1], m[:2, :2].conj().cdouble())


@pytest.mark.parametrize("cut", ["left", "center"])
@pytest.mark.parametrize("n,reverse", [(4, True), (5, False), (6, True), (6, False)])
@torch.no_grad()
def test_route_cut_frames_and_restoration(cut, n, reverse):
    rng = torch.Generator().manual_seed(420 + n)
    wires = (n - 1, 0) if reverse else (0, n - 1)
    gates = []
    for w in [*((i,) for i in range(n)), (1, 2), wires, (1,), (n - 1, 2)]:
        size = 2 ** len(w)
        m = torch.randn((size, size), dtype=torch.complex128, generator=rng)
        gates.append((w, torch.linalg.qr(m).Q))
    args = (n, gates, 2 ** (n // 2), n + 2, 60, torch.device("cpu"))
    state = p._run(*args, route_cut=cut)
    full = p._run(*args)
    torch.testing.assert_close(
        flatten([t[0] for t in state.tensors]), dense(n, gates), atol=1e-11, rtol=1e-11
    )
    assert state.local_swap_count == full.local_swap_count
    assert state.eager_two_site_regions == full.eager_two_site_regions
    assert state.orthogonality_center == full.orthogonality_center
    assert [(x.bond, x.kept_rank) for x in state.truncation_records] == [
        (x.bond, x.kept_rank) for x in full.truncation_records
    ]


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("accept,agree", [(True, True), (False, True), (True, False)])
@torch.no_grad()
def test_route_cut_checks_before_return(monkeypatch, terminal, accept, agree):
    import flagquantum as fq
    from benchmarks.mps_roundoff import guard_route
    from benchmarks.mps_small_bonds import REPEATS
    from flagquantum.simulation.mps import precision_guard as guard

    c = fq.Circuit(5, dtype=torch.complex128)
    gates = []
    for w in [(0, 1), (2,), (4, 0)] + ([] if terminal else [(1, 2)]) + [(3,), (0, 1)]:
        op = torch.eye(2 ** len(w), dtype=torch.complex128)
        gates.append((w, op))
        c.any(*w, matrix=op, name="prebuilt")
    calls = iter([1e-3, 1e-3, 0.0 if accept else 1e-3, 0.0])
    monkeypatch.setattr(guard, "_probe", lambda *args: (next(calls), 0.0))
    agreements = iter([agree, True])
    monkeypatch.setattr(guard, "_agree", lambda *args: next(agreements))
    _, r = guard.run_guarded_mps(c, 3, framed=True, routed=True)
    expected = "center" if terminal else "left"
    assert r.route_cut == (expected if accept and agree else "")
    records = [vars(r)] * (REPEATS + 2)
    assert guard_route(records, gates, framed=True, wires=5, routed=True) == r.prefix
    if r.route_cut:
        with pytest.raises(ValueError):
            guard_route(records, gates, framed=True, wires=5)
        for change in [
            dict(checkpoint_agreed=False),
            dict(route_cut="left" if terminal else "center"),
            dict(checkpoint_norm_delta=1.0),
        ]:
            with pytest.raises(ValueError):
                guard_route(
                    [dict(vars(r), **change)] * len(records),
                    gates,
                    framed=True,
                    wires=5,
                    routed=True,
                )


def test_frame_support_reuses_structure_only():
    import numpy as np

    from flagquantum.simulation.mps.precision_frames import _components, _split

    _components.cache_clear()
    x = np.zeros((4, 6), dtype=np.complex128)
    x[0, 2], x[3, 5] = 2j, 1
    a, b, s = _split(x, 1)
    np.testing.assert_array_equal(s, [2, 1, 0, 0])
    assert (a @ b)[0, 2] == pytest.approx(2j)
    x[3, 5] = -5
    a, b, s = _split(np.asfortranarray(x), 1)
    assert _components.cache_info().hits == 1
    np.testing.assert_array_equal(s, [5, 2, 0, 0])
    assert (a @ b)[3, 5] == pytest.approx(-5)
    assert (a @ b)[0, 2] == 0
    x[0, 5] = 1e-25
    _split(x, 2)
    assert _components.cache_info().misses == 2
    parts = _components(x.shape, (x != 0).tobytes())
    assert len(parts) == 1
    for mask in parts[0]:
        with pytest.raises(ValueError):
            mask[0] = False


def test_frame_components_rectangles_and_eviction():
    import numpy as np

    from flagquantum.simulation.mps.precision_frames import _components, _split

    _components.cache_clear()
    rng = np.random.default_rng(130)
    for _ in range(150):
        x = rng.standard_normal(32) + 1j * rng.standard_normal(32)
        x[rng.random(32) < 0.75] = 0
        for shape in ((4, 8), (8, 4)):
            m = x.reshape(shape)
            parts = _components(shape, (m != 0).tobytes())
            assert all(
                r.shape == (shape[0],) and c.shape == (shape[1],) for r, c in parts
            )
            a, b, _ = _split(m, 4)
            np.testing.assert_allclose(a @ b, m, atol=1e-12, rtol=1e-12)
    cache = _components.cache_info()
    assert cache.misses > cache.currsize == cache.maxsize == 256


def _parity_example():
    h = torch.tensor([[1, 1], [1, -1]], dtype=torch.complex128) / 2**0.5
    zz = torch.diag(torch.tensor([1, 1j, 1j, 1], dtype=h.dtype))
    return [((i,), h.clone()) for i in (2, 1, 0, 3)] + [
        ((2, 0), zz.clone()),
        ((1, 3), zz.clone()),
    ]


@pytest.mark.parametrize("change", ["prep", "repeat", "offdiag", "zz", "rotation"])
def test_exact_parity_recognition(change):
    g = _parity_example()
    assert p._parity_eligible(4, g)
    if change == "prep":
        g[0][1][1, 0] += 1e-30j
    elif change == "repeat":
        g[0] = g[1]
    elif change == "offdiag":
        g[-1][1][2, 1] = 1e-30
    elif change == "zz":
        g[-1][1][3, 3] += 1e-30j
    else:
        g.append(
            ((1,), torch.diag(torch.tensor([1, 1 + 1e-30j], dtype=torch.complex128)))
        )
    assert not p._parity_eligible(4, g)


@torch.no_grad()
def test_full_parity_degenerate_cut_restarts(monkeypatch):
    gates = _parity_example()
    calls = []
    run = p._run

    def trace(*args, **kwargs):
        calls.append((args[4], kwargs.get("parity", False)))
        return run(*args, **kwargs)

    monkeypatch.setattr(p, "_run", trace)
    # A tie can remain unresolved even in the original basis. Force
    # disagreement there so the terminal behavior is platform independent.
    monkeypatch.setattr(p, "_agree", lambda a, b: False)
    with pytest.raises(RuntimeError, match="did not converge"):
        p.run_precision_prefix(4, gates, 2, full=True)
    assert calls == [(48, True)] + [
        (digits, False) for digits in (48, 96, 192, 384, 768, 1536)
    ]


@torch.no_grad()
def test_parity_precision_full_restoration(monkeypatch):
    gates = _parity_example()
    gates.append(
        ((2,), torch.tensor([[0.8, 0.6j], [0.6j, 0.8]], dtype=torch.complex128))
    )
    run = p._run

    def only_parity(*args, **kwargs):
        assert kwargs["parity"]
        return run(*args, **kwargs)

    monkeypatch.setattr(p, "_run", only_parity)
    value, end, digits = p.run_precision_prefix(4, gates, 4, full=True)
    assert end == len(gates) and digits == 96
    torch.testing.assert_close(
        flatten([x[0] for x in value.tensors]), dense(4, gates), atol=1e-13, rtol=1e-13
    )
    with pytest.raises(ValueError, match="full circuit"):
        run(4, gates, 4, end - 1, 48, torch.device("cpu"), parity=True)


@torch.no_grad()
def test_parity_precision_disagreement_restarts(monkeypatch):
    decisions = iter((False, True))
    monkeypatch.setattr(p, "_agree", lambda a, b: next(decisions))
    gates = _parity_example()
    value, end, digits = p.run_precision_prefix(4, gates, 4, full=True)
    expected = p._run(4, gates, 4, end, digits, torch.device("cpu"))
    assert all(
        torch.equal(x, y) for x, y in zip(value.tensors, expected.tensors, strict=True)
    )
