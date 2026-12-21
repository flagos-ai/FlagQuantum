"""Provisional near-null splits require an independent full trajectory."""

import pytest
import torch

from benchmarks.mps_mutable_audit import verify_screening
from flagquantum.simulation.mps.dual_graph import _decision, _invalid

pytestmark = pytest.mark.unit


def test_only_positive_gap_is_provisional():
    r = torch.tensor(
        [
            [1, 0, 0],
            [2, 1e-10, 1e-18],
            [2, 0, 0],
            [2, -1, 0],
            [2, 1, -1],
            [2, 1, float("nan")],
            [0, 1, 0],
            [3, 1, 0],
        ],
        dtype=torch.float64,
    )
    assert _invalid(r).item() == 7
    assert _invalid(r, screen=True).item() == 6
    assert _decision([1.0, 1.0, 0.5], 0).reason == "disagreement"
    assert _decision([1.0, 1.0, 1.0], 1).reason == "invalid"


def test_screened_evidence_requires_full_comparison():
    report = dict(
        reason="accepted", screened=1, invalid=0, infidelity=0.0, norm_delta=0.0
    )
    records = [(0, 0, "graph", 1.0, report, None)]
    inputs = [((1, 0), None)]
    verify_screening(records, inputs, True)
    with pytest.raises(ValueError):
        verify_screening(records, inputs, False)
    for change in [
        dict(screened=True),
        dict(screened=2),
        dict(suffix_pending=True),
        dict(reason="backoff"),
        dict(infidelity=None),
        dict(invalid=1),
    ]:
        r = [(0, 0, "graph", 1.0, {**report, **change}, None)]
        with pytest.raises(ValueError):
            verify_screening(r, inputs, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton")
@pytest.mark.parametrize(
    "last,first,expected",
    [(2e-9, 1e-9, 2), (2e-9, 2e-9, 0), (0.5, 0.5 - 1e-10, 0), (0.7, 0.1, 1)],
)
def test_screened_triton_preserves_factors_and_tail(last, first, expected):
    from flagquantum.simulation.kernels.triton.mps.jacobi import balanced_jacobi

    x = torch.diag(
        torch.tensor([1, last, first, 0.0], dtype=torch.complex128, device="cuda")
    ).unsqueeze(0)
    a, b, original = balanced_jacobi(x, 2, device_report="routing")
    left, right, info = balanced_jacobi(x, 2, device_report="screened")
    assert info[0, 0].item() == expected
    assert original[0, 0].item() == int(expected == 1)
    assert torch.equal(a, left) and torch.equal(b, right)
    assert torch.equal(original[:, 1:], info[:, 1:])
    assert balanced_jacobi(x, 2, device_report="screened", roundoff=True) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph")
@pytest.mark.parametrize("bad_shadow", [False, True])
@torch.no_grad()
def test_provisional_probe_still_requires_valid_shadow(monkeypatch, bad_shadow):
    import flagquantum as fq
    from flagquantum.simulation.mps import dual_graph as dg

    # Inject a provisional report to exercise the decision independently
    # of the kernel's numerical boundary and the device's rounding.
    original = dg._jacobi_launcher

    def launcher(dtype, *, roundoff=False):
        kernel = original(dtype, roundoff=roundoff)

        def solve(x, rank, *, device_report):
            assert device_report == ("routing" if roundoff else "screened")
            left, right, report = kernel(x, rank, device_report=device_report)
            if not roundoff:
                report[:, 0].fill_(2)
                report[:, 1].fill_(1e-10)
            elif bad_shadow:
                report[:, 0].zero_()
            return left, right, report

        return solve

    monkeypatch.setattr(dg, "_jacobi_launcher", launcher)
    circuit = fq.Circuit(2, dtype=torch.complex128, device=torch.device("cuda:0"))
    circuit.any(
        0,
        1,
        matrix=torch.eye(4, dtype=torch.complex128, device="cuda:0"),
        name="prebuilt",
    )
    graph = dg.DualGraph(circuit, 2, screen_tails=True)
    sentinel = object()
    monkeypatch.setattr(graph, "_guard", lambda c: (sentinel, None))
    state, report = graph(circuit)
    assert report.screened == 1
    assert (state is sentinel) == bad_shadow
    assert report.reason == ("invalid" if bad_shadow else "accepted")
