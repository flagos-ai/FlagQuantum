"""Check sharing across factorization shapes and dual-graph trajectories."""

import pytest
import torch

from flagquantum.simulation.mps import dual_graph as dg

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("shared,peak", [(False, False), (True, False), (True, True)])
def test_solver_policy_does_not_leak(monkeypatch, shared, peak):
    calls = []

    def launcher(dtype, *, roundoff):
        assert dtype == "complex128"

        def solve(x, rank, **options):
            calls.append((roundoff, options))

        return solve

    monkeypatch.setattr(dg, "_jacobi_launcher", launcher)
    plan = object.__new__(dg.DualGraph)
    plan._shared_jacobi = shared
    plan._sweep_peak = peak
    plan._solver()(None, 2, device_report="screened")
    plan._solver(roundoff=True)(None, 2, device_report="routing")
    options = {"shared_jacobi": True} if shared else {}
    if peak:
        options["sweep_peak"] = True
    assert calls == [
        (False, dict(options, device_report="screened")),
        (True, dict(options, device_report="routing")),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Jacobi")
@pytest.mark.parametrize("probe,screen", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("peak", [False, True])
@torch.no_grad()
def test_shared_orientation_and_status(probe, screen, peak):
    solve = dg._jacobi_launcher("complex128", roundoff=probe)
    g = torch.Generator().manual_seed(928)
    for m, n, k in [
        (8, 32, 8),
        (32, 8, 8),
        (16, 32, 16),
        (32, 16, 16),
        (32, 32, 16),
        (14, 14, 7),
        (4, 4, 2),
    ]:
        x = torch.randn((4, m, n), dtype=torch.complex128, generator=g)
        x[1].zero_()
        x[2].copy_(torch.eye(m, n, dtype=x.dtype))
        x[3].zero_()
        x[3].diagonal().fill_(1)
        x[3].diagonal()[k - 1 :] = 2e-9
        x[3].diagonal()[k:] = 1e-10
        gpu = x.cuda()
        report = "screened" if screen else "routing"
        args = dict(device_report=report, independent_bonds=True)
        expected = solve(gpu, k, **args)
        actual = solve(gpu, k, shared_jacobi=True, sweep_peak=peak, **args)
        for a, b in zip(expected, actual, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        assert torch.equal(expected[2][:, 0], actual[2][:, 0])
        assert solve(gpu[:1], k, shared_jacobi=True) is None
        assert solve(gpu[:1], k, shared_jacobi=True, device_report=True) is None


def test_sweep_peak_requires_shared_jacobi(tmp_path):
    from benchmarks.mps_mutable_audit import audit
    from benchmarks.mps_mutable_forward import capture

    with pytest.raises(ValueError, match="requires shared"):
        dg.DualGraph(None, 7, sweep_peak=True)
    with pytest.raises(ValueError, match="requires shared"):
        capture(tmp_path, sweep_peak=True)
    with pytest.raises(ValueError, match="sweep peak policy"):
        audit(tmp_path, sweep_peak=True)
