"""Concurrent MPS SVD preserves the strict solver and its retry policy."""

from __future__ import annotations

from typing import Any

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
@pytest.mark.parametrize(("bonds", "width"), [(12, 32), (13, 32), (11, 64), (25, 128)])
def test_forward_stream_buckets(
    monkeypatch: pytest.MonkeyPatch, bonds: int, width: int
) -> None:
    monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "1")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(bonds, 1, width, width, device="cuda", dtype=torch.complex64)
        if width == 32:
            assert svd_streams._streamed_svd(x, "gesvd") is None
        with torch.no_grad():
            if width == 32:
                assert svd_streams._streamed_svd(x[:11], "gesvd") is None
            ref = torch.linalg.svd(x, full_matrices=False, driver="gesvd")
            factors = svd_streams._streamed_svd(x, "gesvd")
            assert factors is not None
            for actual, expected in zip(factors, ref, strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "0")
            assert svd_streams._streamed_svd(x, "gesvd") is None


@cuda
@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize(
    "width,count", [(64, 2), (64, 3), (128, 2), (128, 4), (128, 5)]
)
def test_sharded_stream_threshold(
    monkeypatch: pytest.MonkeyPatch, width: int, count: int
) -> None:
    monkeypatch.setenv("FQ_MPS_SVD_STREAMS", "0")
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    x = torch.randn(count, 1, width, width, device="cuda", dtype=torch.complex64)
    assert svd_streams._streamed_svd(x, "gesvd") is None
    assert svd_streams._streamed_svd(x[:1], "gesvd", shard_streams=True) is None
    assert svd_streams._streamed_svd(x, "gesvdj", shard_streams=True) is None
    with torch.enable_grad():
        assert svd_streams._streamed_svd(x, "gesvd", shard_streams=True) is None
    with torch.cuda.stream(torch.cuda.Stream()):
        # Use an input produced on the caller stream.
        y = torch.randn_like(x)
        actual = svd_streams._streamed_svd(y, "gesvd", shard_streams=True)
        assert actual is not None
        ref = torch.linalg.svd(y, full_matrices=False, driver="gesvd")
        for left, right in zip(actual, ref, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "0")
    assert svd_streams._streamed_svd(x, "gesvd", shard_streams=True) is None


@cuda
@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("failure", ["caller", "worker"])
def test_shard_solver_failure_drains_and_retries(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    import threading

    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    x = torch.randn(2, 1, 64, 64, device="cuda", dtype=torch.complex64)
    solver = torch.linalg.svd
    caller = threading.get_ident()
    producer = torch.cuda.current_stream()
    completed = threading.Event()
    attempts: list[str] = []

    def solve(part: torch.Tensor, **kwargs: Any) -> object:
        if "out" not in kwargs:
            assert completed.is_set()
            return solver(part, **kwargs)
        role = "caller" if threading.get_ident() == caller else "worker"
        assert torch.cuda.current_stream() != producer
        attempts.append(role)
        try:
            if role == failure:
                raise RuntimeError("injected strict solver failure")
            return solver(part, **kwargs)
        finally:
            if role == "worker":
                completed.set()

    monkeypatch.setattr(torch.linalg, "svd", solve)
    factorization.reset_mps_svd_fallback_stats()
    try:
        actual = factorization._cuda_svd(x, driver="gesvd", shard_streams=True)
        expected = solver(x, full_matrices=False, driver="gesvd")
        assert sorted(attempts) == ["caller", "worker"]
        assert factorization.mps_svd_fallback_stats()["isolated_gesvd_matrices"] == 2
        for value, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, reference, atol=0, rtol=0)
    finally:
        factorization.reset_mps_svd_fallback_stats()


@cuda
@pytest.mark.gpu
@pytest.mark.parametrize("width", [64, 128])
def test_double_forward_streams(monkeypatch, width):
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
            assert solve(x, "gesvd", shard_streams=True) is None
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
