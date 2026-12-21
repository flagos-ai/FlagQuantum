"""Opt-in native prefix tests, including independent dense output checks."""

import os
from types import SimpleNamespace

import pytest
import torch

from benchmarks.mps_forward_parity import dense, flatten
from benchmarks.mps_mutable_audit import verify_native
from flagquantum.simulation.mps import native_prefix as native

pytestmark = pytest.mark.unit


def test_only_verified_prior_routes_are_reused():
    first = dict(reason="invalid", native=None)
    warm = dict(prefix=7, route_cut="left")
    hit = dict(reason="backoff", native=(7, "left", 0.0, 0.0))
    records = [
        (0, 0, "graph", 1.0, first, None),
        (0, 0, "guard", 1.0, warm, None),
        (0, 1, "graph", 1.0, hit, None),
    ]
    verify_native(records, True)
    with pytest.raises(ValueError, match="native evidence"):
        verify_native(records, False)
    with pytest.raises(ValueError, match="unlearned"):
        verify_native(records[::-1], True)
    hit["native"] = (7, "left", float("nan"), 0.0)
    with pytest.raises(ValueError, match="agreement"):
        verify_native(records, True)


def test_retry_failure_discards_hint(monkeypatch):
    graph = object.__new__(native.NativePrefixGraph)
    graph._hint = (3, "center")
    graph._cap = 4
    monkeypatch.setattr(native, "_inputs", lambda *args: (3, [((0,), torch.eye(2))]))
    monkeypatch.setattr(graph, "_attempt", lambda host, *, hint: None)
    monkeypatch.setattr(
        native.DualGraph, "_guard", lambda *args: (1, SimpleNamespace(route_cut=""))
    )
    assert graph._guard(None)[0] == 1
    assert graph._hint is None


def test_bad_route_does_not_reach_native_code():
    with pytest.raises(ValueError, match="Invalid native"):
        native._run_native(None, 4, [], 3, 0, 48, route_cut="left")


@pytest.mark.parametrize("cut", ["left", "center"])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("digits", [48, 96])
def test_routed_dense_equivalence(cut, reverse, digits):
    library = os.getenv("FQ_TEST_NATIVE_PREFIX")
    if not library:
        pytest.skip("Set FQ_TEST_NATIVE_PREFIX to a trusted native build")
    rng = torch.Generator().manual_seed(293)

    def gate(w):
        n = 2 ** len(w)
        op = torch.randn(n, n, dtype=torch.complex128, generator=rng)
        return w, torch.linalg.qr(op).Q

    gates = [gate((j,)) for j in range(5)]
    gates.extend([gate((1, 3)), gate((0, 4))])
    gates.extend(gate((j,)) for j in range(5))
    gates.extend([gate((4, 0) if reverse else (0, 4)), gate((2, 1)), gate((3,))])
    result = native._run_native(
        native._load(library), 5, native.schmidt(5, gates), 8, 13, digits, route_cut=cut
    )
    torch.testing.assert_close(
        flatten([x[0] for x in result.tensors]), dense(5, gates), atol=1e-12, rtol=1e-12
    )
    assert result.local_swap_count == 14
    assert result.eager_two_site_regions == 18


@pytest.mark.parametrize(
    "wrong",
    [
        dict(suffix_pending=False),
        dict(prefix_errors=(0.0, 0.0)),
        dict(prefix_errors=None),
        dict(invalid=1),
        dict(native=None),
        dict(native=(7, "center", 0.0, 0.0)),
        dict(preview=(0.0, 0.0, True), infidelity=0.0),
        dict(preview=(1e-3, 0.0, False)),
        dict(preview=(float("nan"), 0.0, True)),
    ],
)
def test_preview_cannot_authorize_unverified_retries(wrong):
    report = dict(
        reason="disagreement",
        invalid=0,
        screened=0,
        infidelity=1e-3,
        norm_delta=0.0,
        suffix_pending=True,
        native=(7, "left", 0.0, 0.0),
        preview=(1e-3, 0.0, True),
        prefix_errors=(2e-8, 0.0),
    )

    def verify(r):
        verify_native(
            [(0, 0, "graph", 1.0, r, None)], True, preview=True, proposal=(7, "left")
        )

    verify(report)
    with pytest.raises(ValueError):
        verify({**report, **wrong})


def test_preview_declines_without_verification(monkeypatch):
    graph = object.__new__(native.NativePrefixGraph)
    graph._n = 4
    graph._cap = 3
    graph._stop = 1
    graph._proposal = (7, "center")
    graph._prefix = (
        [torch.ones(1, 2, 1, dtype=torch.complex128)] * 4,
        torch.tensor([[2.0, 1e-10, 0.0]]),
    )
    graph._hint = None
    monkeypatch.setattr(native, "_shadow", lambda *args: [])
    monkeypatch.setattr(native, "_probe", lambda *args: (2e-8, 0.0))
    monkeypatch.setattr(native, "_host_gates", lambda gates: gates)
    monkeypatch.setattr(native, "_preview_errors", lambda *args: (1e-3, 0.0))
    monkeypatch.setattr(graph, "_attempt", lambda *args, **kw: None)
    assert graph._preview([]) is None
    assert graph._hint is None
    assert graph.preview_report == (1e-3, 0.0, False)
    monkeypatch.setattr(
        graph, "_attempt", lambda *args, **kw: pytest.fail("unexpected native attempt")
    )
    monkeypatch.setattr(native, "_preview_errors", lambda *args: (0.0, 0.0))
    assert graph._preview([]) is None


def test_host_suffix_advances_without_altering_prefix():
    from benchmarks.mps_forward_parity import Case, gates_for

    gates = [(w, x.cdouble()) for w, x in gates_for(Case("random", 4, 3, 8, 127))]
    prefix = [m[:, 0].reshape(1, 2, 1) for _, m in gates[:4]]
    saved = [x.clone() for x in prefix]
    f, norm = native._preview_errors(prefix, gates, 4, 8, native._shadow(gates, 4, 8))
    assert f < 1e-12 and norm < 1e-12
    assert all(torch.equal(a, b) for a, b in zip(saved, prefix, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("parallel", [False, True])
@torch.no_grad()
def test_preview_changes_inputs_before_capture(monkeypatch, parallel):
    import flagquantum as fq
    from benchmarks.mps_forward_parity import fidelity, inner
    from benchmarks.mps_mutable_forward import control_cases, variants
    from flagquantum.simulation.mps.precision_guard import run_guarded_mps

    library = os.getenv("FQ_TEST_NATIVE_PREFIX")
    if not library:
        pytest.skip("Set FQ_TEST_NATIVE_PREFIX to a trusted native build")
    monkeypatch.setenv("FQ_MPS_PRODUCT_SWAP_RANK", "1")
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI_DOUBLE", "1")
    source, case = control_cases()[0]
    a, b = variants(source)

    def make(gates):
        c = fq.Circuit(
            case.wires, device=torch.device("cuda:0"), dtype=torch.complex128
        )
        for w, x in gates:
            c.any(*w, matrix=x.cdouble().cuda(), name="prebuilt")
        return c

    base = make(a)
    plan = native.NativePrefixGraph(
        base,
        case.cap,
        library=library,
        parallel_retry=parallel,
        overlap_probe=parallel,
        preview_suffix=True,
        screen_tails=True,
        early_check=True,
        routed=True,
        retry_interval=3,
    )
    x, _ = plan(base)
    assert (
        plan.native_report is not None
        and plan.preview_report[2]
        and plan._graph is None
    )
    saved = [t.clone() for t in x.tensors]
    y, _ = plan(make(b))
    assert plan._graph is None
    assert all(torch.equal(t, s) for t, s in zip(x.tensors, saved, strict=True))
    ref, _ = run_guarded_mps(base, case.cap, framed=True, routed=True)
    for actual in (
        [t[0].cpu() for t in x.tensors],
        [t[0].conj_physical().cpu() for t in y.tensors],
    ):
        expected = [t[0].cpu() for t in ref.tensors]
        assert abs(1 - fidelity(actual, expected)) <= 1e-5
        assert abs(inner(actual, actual).real - inner(expected, expected).real) <= 1e-4
    identity = make([(w, torch.eye(m.shape[0])) for w, m in a])
    for _ in range(3):
        state, r = plan(identity)
        z = flatten([t[0].cpu() for t in state.tensors])
        assert abs(z[0] - 1) < 1e-10 and z[1:].norm() < 1e-10
    assert r.reason == "accepted" and plan._graph is not None


@pytest.mark.parametrize("precomputed", [False, True])
@pytest.mark.parametrize("index", [0, 1])
def test_parallel_retry_matches_serial(index, precomputed):
    from benchmarks.mps_mutable_forward import control_cases, variants

    library = os.getenv("FQ_TEST_NATIVE_PREFIX")
    if not library:
        pytest.skip("Set FQ_TEST_NATIVE_PREFIX to a trusted native build")
    source, case = control_cases()[index]
    graph = object.__new__(native.NativePrefixGraph)
    graph._n, graph._cap = case.wires, case.cap
    graph._solve = native._load(library)
    for gates in variants(source):
        host = native._host_gates(gates)
        graph._hint = native.route_hint(case.wires, host)
        shadow = native._shadow(host, case.wires, case.cap) if precomputed else None
        graph._parallel_retry = False
        expected = graph._attempt(host, shadow=shadow)
        report = graph.native_report
        graph._parallel_retry = True
        actual = graph._attempt(host, shadow=shadow)
        assert (
            actual is not None
            and expected is not None
            and report == graph.native_report
        )
        assert actual.truncation_records == expected.truncation_records
        assert all(
            torch.equal(a, b)
            for a, b in zip(actual.tensors, expected.tensors, strict=True)
        )


def test_parallel_retry_joins_failed_probe(monkeypatch):
    import threading

    plan = object.__new__(native.NativePrefixGraph)
    plan._hint = (2, "left")
    plan._n = 4
    plan._cap = 3
    plan._parallel_retry = True
    plan._solve = None
    arrived = threading.Barrier(3, timeout=10)
    finished = set()

    def solve(*args, **kwargs):
        assert not torch.is_grad_enabled()
        arrived.wait()
        finished.add(args[5])

    def fail(*args):
        arrived.wait()
        raise ArithmeticError("failed probe")

    monkeypatch.setattr(native, "_run_native", solve)
    monkeypatch.setattr(native, "_shadow", fail)
    monkeypatch.setattr(native, "schmidt", lambda n, g: g)
    with pytest.raises(ArithmeticError, match="failed probe"):
        plan._attempt([])
    assert finished == {48, 96}


@pytest.mark.parametrize("cut", ["left", "center"])
@pytest.mark.parametrize("digits", [48, 96])
def test_native_truncated_complex_rotations(cut, digits):
    """Exercise repeated rotations, rectangular splits and nonzero discarded tails."""
    from benchmarks.mps_balanced_reference import capped_sites
    from benchmarks.mps_forward_parity import Case, fidelity, inner

    library = os.getenv("FQ_TEST_NATIVE_PREFIX")
    if not library:
        pytest.skip("Set FQ_TEST_NATIVE_PREFIX to a trusted native build")
    rng = torch.Generator().manual_seed(406)
    case = Case("random", 5, 2, 3, 406)
    gates = []
    for wires in [(0, 1), (2, 3), (1, 2), (3, 4), (4, 1), (0, 4)]:
        x = torch.randn(4, 4, dtype=torch.complex128, generator=rng)
        gates.append((wires, torch.linalg.qr(x).Q))
    expected = capped_sites(case, gates, digits=70)
    state = native._run_native(
        native._load(library), 5, gates, 3, len(gates), digits, route_cut=cut
    )
    actual = [t[0] for t in state.tensors]
    assert any(t.discarded_weight > 1e-6 for t in state.truncation_records)
    assert abs(1 - fidelity(actual, expected)) < 1e-10
    assert abs(inner(actual, actual).real - inner(expected, expected).real) < 1e-10


def test_invalid_retry_requires_preview():
    with pytest.raises(ValueError, match="requires preview"):
        native.NativePrefixGraph(None, 7, library=None, retry_invalid=True)


@pytest.mark.parametrize("failure", ["none", "error", "success"])
def test_invalid_proposal_is_verified_before_learning(monkeypatch, failure):
    graph = object.__new__(native.NativePrefixGraph)
    graph._cap, graph._device = 7, "cpu"
    graph._hint, graph._proposal = None, (26, "left")
    graph._retry_invalid = True
    graph._failures = 0
    decision = native.GraphReport("invalid", 1, None, None)
    state = SimpleNamespace(tensors=[torch.ones(1)])
    monkeypatch.setattr(native, "_inputs", lambda *args: (3, [((0,), torch.eye(2))]))

    def attempt(host, *, hint):
        assert hint == graph._proposal and graph._hint is None
        if failure == "error":
            raise ArithmeticError
        return state if failure == "success" else None

    monkeypatch.setattr(graph, "_attempt", attempt)
    monkeypatch.setattr(
        native.DualGraph, "_guard", lambda *args: (1, SimpleNamespace(route_cut=""))
    )
    result, report = graph._reject(None, decision)
    assert graph._failures == 1 and report is decision
    if failure == "success":
        assert result is state and graph._hint == graph._proposal
    else:
        assert result == 1 and graph._hint is None


def test_audit_invalid_retry_only_allows_proposed_cut():
    report = dict(
        reason="invalid",
        invalid=1,
        native=(26, "left", 0.0, 0.0),
        prefix_errors=None,
        preview=None,
    )
    records = [(0, 0, "graph", 1.0, report, None)]
    opts = dict(preview=True, proposal=(26, "left"))
    verify_native(records, True, retry_invalid=True, **opts)
    with pytest.raises(ValueError, match="unlearned"):
        verify_native(records, True, **opts)
    for change in (
        dict(reason="backoff"),
        dict(invalid=0),
        dict(native=(26, "center", 0.0, 0.0)),
    ):
        with pytest.raises(ValueError, match="unlearned"):
            verify_native(
                [(0, 0, "graph", 1.0, {**report, **change}, None)],
                True,
                retry_invalid=True,
                **opts,
            )
