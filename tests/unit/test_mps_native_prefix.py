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
    monkeypatch.setattr(graph, "_attempt", lambda host: None)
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
