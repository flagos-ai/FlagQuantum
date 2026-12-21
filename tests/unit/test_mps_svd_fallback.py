import pytest
import torch

from flagquantum.simulation.mps import factorization as mps_factorization

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf")])
@pytest.mark.parametrize("factor_index", [0, 1, 2])
def test_nonfinite_factors_preserve_torch_exception_and_counters(
    monkeypatch: pytest.MonkeyPatch, nonfinite: float, factor_index: int
) -> None:
    def nonfinite_svd(
        matrix: torch.Tensor, *, full_matrices: bool, driver: str | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        factors = (torch.eye(2), torch.ones(2), torch.eye(2))
        factors[factor_index].reshape(-1)[0] = nonfinite
        return factors

    monkeypatch.setattr(torch.linalg, "svd", nonfinite_svd)
    mps_factorization.reset_mps_svd_fallback_stats()
    with pytest.raises(
        RuntimeError, match="MPS SVD returned non-finite factors"
    ) as error:
        mps_factorization._cuda_svd(torch.eye(2), driver=None)
    assert type(error.value) is getattr(torch.linalg, "LinAlgError")
    stats = mps_factorization.mps_svd_fallback_stats()
    assert stats["nonfinite_svd_outputs"] == 1
    assert stats["requested_driver_failures"] == 1


def test_batched_gesvd_failure_retries_isolated_matrices(monkeypatch):
    calls = []

    def fake_svd(matrix, *, full_matrices, driver):
        calls.append((tuple(matrix.shape), full_matrices, driver))
        if matrix.ndim > 2:
            raise torch.linalg.LinAlgError("batched failure")
        size = matrix.shape[-1]
        return (
            torch.eye(size).to(matrix).reshape(size, size),
            torch.ones(size, dtype=matrix.real.dtype),
            torch.eye(size).to(matrix).reshape(size, size),
        )

    monkeypatch.setattr(mps_factorization.torch.linalg, "svd", fake_svd)
    monkeypatch.setattr(mps_factorization, "_is_cuda_tensor", lambda _matrix: True)
    mps_factorization.reset_mps_svd_fallback_stats()

    u, singular, vh = mps_factorization._cuda_svd(
        torch.ones(2, 1, 3, 3),
        driver="gesvd",
    )

    assert u.shape == (2, 1, 3, 3)
    assert singular.shape == (2, 1, 3)
    assert vh.shape == (2, 1, 3, 3)
    assert calls == [
        ((2, 1, 3, 3), False, "gesvd"),
        ((3, 3), False, "gesvd"),
        ((3, 3), False, "gesvd"),
    ]
    assert mps_factorization.mps_svd_fallback_stats() == {
        "requested_driver_failures": 1,
        "gesvd_driver_fallbacks": 0,
        "isolated_gesvd_retries": 1,
        "isolated_gesvd_matrices": 2,
        "nonfinite_svd_outputs": 0,
        "cpu_reconstruction_retries": 0,
    }


def test_isolated_cuda_failure_fails_closed_without_cpu_retry(monkeypatch):
    calls = []

    def fake_svd(matrix, *, full_matrices, driver=None):
        calls.append((str(matrix.device), tuple(matrix.shape), driver))
        if driver == "gesvd":
            raise torch.linalg.LinAlgError("cuda failure")
        raise AssertionError("CPU LAPACK must not be attempted")

    monkeypatch.setattr(mps_factorization.torch.linalg, "svd", fake_svd)
    monkeypatch.setattr(mps_factorization, "_is_cuda_tensor", lambda _matrix: True)
    mps_factorization.reset_mps_svd_fallback_stats()

    with pytest.raises(
        RuntimeError,
        match="MPS strict SVD failed for batched and isolated CUDA gesvd",
    ) as error:
        mps_factorization._cuda_svd(
            torch.ones(2, 1, 3, 3),
            driver="gesvd",
        )

    assert isinstance(error.value.__cause__, torch.linalg.LinAlgError)
    assert calls == [
        ("cpu", (2, 1, 3, 3), "gesvd"),
        ("cpu", (3, 3), "gesvd"),
    ]
    assert mps_factorization.mps_svd_fallback_stats() == {
        "requested_driver_failures": 1,
        "gesvd_driver_fallbacks": 0,
        "isolated_gesvd_retries": 0,
        "isolated_gesvd_matrices": 0,
        "nonfinite_svd_outputs": 0,
        "cpu_reconstruction_retries": 0,
    }


@pytest.mark.parametrize("shape", [(64, 16), (2, 1, 16, 64), (3, 64, 64)])
@torch.no_grad()
def test_finite_corruption_retries_only_bad_entries(monkeypatch, shape):
    original = torch.linalg.svd
    calls = []

    def corrupt(matrix, **kw):
        calls.append((matrix.dtype, matrix.shape))
        u, s, v = original(matrix, **kw)
        if matrix.dtype == torch.complex64:
            u.view(-1, *u.shape[-2:])[0].neg_()
        return u, s, v

    monkeypatch.setattr(torch.linalg, "svd", corrupt)
    matrix = torch.randn(*shape, dtype=torch.complex64)
    mps_factorization.reset_mps_svd_fallback_stats()
    u, s, v = mps_factorization._cuda_svd(matrix, driver=None)
    assert calls == [(torch.complex64, shape), (torch.complex128, (1, *shape[-2:]))]
    assert mps_factorization.mps_svd_fallback_stats()["cpu_reconstruction_retries"] == 1
    torch.testing.assert_close((u * s.unsqueeze(-2)) @ v, matrix, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_failed_reconstruction_after_retry_is_an_error(monkeypatch):
    original = torch.linalg.svd

    def wrong(matrix, **kw):
        u, s, v = original(matrix, **kw)
        return u, s + 1, v

    monkeypatch.setattr(torch.linalg, "svd", wrong)
    with pytest.raises(RuntimeError, match="reconstruction failed"):
        mps_factorization._cuda_svd(
            torch.zeros(1, 64, 8, dtype=torch.complex64), driver=None
        )


@pytest.mark.parametrize("enabled,grad", [(True, True), (True, False), (False, False)])
def test_cpu_double_svd_preserves_storage(monkeypatch, enabled, grad):
    monkeypatch.setenv("FQ_MPS_CPU_DOUBLE_SVD", str(int(enabled)))
    svd = torch.linalg.svd
    seen = []

    def trace(source, **kwargs):
        seen.append(source.dtype)
        return svd(source, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", trace)
    x = torch.eye(4, dtype=torch.complex64)
    with torch.set_grad_enabled(grad):
        u, s, vh = mps_factorization._checked_svd(x, driver=None)
    assert seen == [torch.complex128 if enabled and not grad else x.dtype]
    assert u.dtype == vh.dtype == x.dtype and s.dtype == x.real.dtype
    torch.testing.assert_close((u * s) @ vh, x)
