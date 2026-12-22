"""Concurrent MPS SVD preserves the strict solver and its retry policy."""

from __future__ import annotations

import pytest
import torch

from flagquantum.simulation.mps import factorization, svd_streams

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_cpu_uses_serial_svd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "1")
    before = svd_streams._workers.cache_info()
    x = torch.ones(8, 1, 64, 64, dtype=torch.complex64)
    assert svd_streams._streamed_svd(x, "gesvd") is None
    assert before == svd_streams._workers.cache_info()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("width", [64, 128, 256])
def test_streamed_svd(monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    with torch.cuda.stream(torch.cuda.Stream()):
        a = torch.randn(
            9, 1, width, width, device="cuda", dtype=torch.complex64, requires_grad=True
        )
        monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "0")
        ref = factorization._cuda_svd(a, driver="gesvd")
        monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "1")
        before = svd_streams._workers.cache_info()
        assert svd_streams._streamed_svd(a, "gesvd") is None
        actual = factorization._cuda_svd(a.detach(), driver="gesvd")
        assert before != svd_streams._workers.cache_info()
        for x, y in zip(actual, ref, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        with_grad = factorization._cuda_svd(a, driver="gesvd")
        torch.testing.assert_close(
            torch.autograd.grad(with_grad[1].sum(), a)[0],
            torch.autograd.grad(ref[1].sum(), a)[0],
        )
        a = a.detach()
        assert svd_streams._streamed_svd(a[:7], "gesvd") is None
        assert svd_streams._streamed_svd(a, "gesvdj") is None
        assert svd_streams._streamed_svd(a[..., :32], "gesvd") is None


@cuda
@pytest.mark.gpu
def test_worker_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "1")
    x = torch.randn(8, 1, 64, 64, device="cuda", dtype=torch.complex64)

    def fail(*args: object) -> None:
        raise RuntimeError("worker failed")

    monkeypatch.setattr(svd_streams, "_solve", fail)
    factorization.reset_mps_svd_fallback_stats()
    try:
        u, s, vh = factorization._cuda_svd(x, driver="gesvd")
        torch.testing.assert_close((u * s.unsqueeze(-2)) @ vh, x, atol=2e-5, rtol=1e-5)
        stats = factorization.mps_svd_fallback_stats()
        assert stats["isolated_gesvd_matrices"] == 8
    finally:
        factorization.reset_mps_svd_fallback_stats()


@cuda
@pytest.mark.gpu
def test_repeated_projected_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps.models import MPSConfig

    cfg = MPSConfig(max_bond=32, truncated_gradient="projected_stop_subspace")
    x = torch.randn(
        19, 1, 64, 64, device="cuda", dtype=torch.complex64, requires_grad=True
    )
    monkeypatch.setenv("FQ_MPS_SVD_PROJECTION", "torch")
    for step in range(5):
        monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "0" if step == 0 else "1")
        before = svd_streams._workers.cache_info()
        split = factorization._split_pair_matrix_bucket(
            x, left_dim=32, right_dim=32, config=cfg
        )
        assert (before != svd_streams._workers.cache_info()) == (step > 0)
        loss = torch.stack([right.abs().square().mean() for _, right, _ in split]).sum()
        grad = torch.autograd.grad(loss, x)[0]
        if step == 0:
            expected = grad
        else:
            torch.testing.assert_close(grad, expected, atol=0, rtol=0)


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("width", [64, 128])
def test_double_forward_streams(monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "1")
    monkeypatch.delenv("FQ_MPS_DOUBLE_SVD_STREAMS", raising=False)
    solve = svd_streams._streamed_svd
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(13, 1, width, width, dtype=torch.complex128, device="cuda")
        with torch.no_grad():
            assert solve(x, "gesvd") is None
        monkeypatch.setenv("FQ_MPS_DOUBLE_SVD_STREAMS", "1")
        assert solve(x, "gesvd") is None
        with torch.no_grad():
            assert solve(x.detach().requires_grad_(), "gesvd") is None
            with torch.inference_mode():
                assert solve(x, "gesvd") is None
            wide = x.new_empty((8, 1, 256, 256))
            assert solve(wide, "gesvd") is None
            assert solve(x[:7], "gesvd") is None
            assert solve(x[..., :32, :32], "gesvd") is None
            assert solve(x, "gesvdj") is None
            expected = torch.linalg.svd(x, full_matrices=False, driver="gesvd")
            actual = solve(x, "gesvd")
            assert actual is not None
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "0")
            assert solve(x, "gesvd") is None
