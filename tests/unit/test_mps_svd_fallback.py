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
    }


@pytest.mark.parametrize(
    "dtype", [torch.complex64, torch.complex128, torch.float32, torch.float64]
)
@pytest.mark.parametrize("shape", [(8, 12), (16, 8), (34, 34)])
def test_capped_statistics_match_separate_reductions(
    dtype: torch.dtype, shape: tuple[int, int]
) -> None:
    matrix = torch.randn(1, *shape, dtype=dtype)
    config = mps_factorization.MPSConfig(max_bond=5)
    stats: list[tuple[int, float | None, float]] = []
    validator = mps_factorization._single_split_validator(matrix, config, stats)
    assert validator is not None
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    assert validator(u, s, vh.conj())
    ranks, gaps, errors = mps_factorization._bucket_truncation(s.unsqueeze(0), config)
    assert stats == list(zip(ranks, gaps, errors, strict=True))
    stats.clear()
    for value in (u, s, vh):
        original = value.clone()
        value[(0,) * value.ndim] = (
            complex(0, float("nan")) if value.is_complex() else float("inf")
        )
        assert not validator(u, s, vh.conj())
        assert not stats
        value.copy_(original)


def test_capped_statistics_exclude_adaptive_or_batched_rank() -> None:
    x = torch.randn(1, 8, 8)
    for batch, cap, cutoff in [(1, 8, 0.0), (2, 4, 0.0), (1, 4, 0.1)]:
        config = mps_factorization.MPSConfig(max_bond=cap, cutoff=cutoff)
        assert (
            mps_factorization._single_split_validator(
                x.expand(batch, -1, -1), config, []
            )
            is None
        )


@pytest.mark.parametrize("rows,columns", [(5, 3), (3, 5)])
def test_cpu_adjoint_retry_restores_thin_factors(monkeypatch, rows, columns):
    matrix = torch.randn(2, rows, columns, dtype=torch.complex128)
    original = torch.linalg.svd
    calls = []

    def fail_first(value, **kwargs):
        calls.append(value)
        if len(calls) == 1:
            raise torch.linalg.LinAlgError("failed to converge")
        return original(value, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", fail_first)
    u, s, vh = mps_factorization._checked_svd(matrix, driver=None)
    assert len(calls) == 2
    torch.testing.assert_close(calls[1], matrix.mH)
    torch.testing.assert_close((u * s.unsqueeze(-2)) @ vh, matrix)


@pytest.mark.parametrize("finite,limit", [(False, 1), (True, 2)])
def test_cpu_adjoint_retry_is_bounded(monkeypatch, finite, limit):
    matrix = torch.eye(3)
    if not finite:
        matrix[0, 0] = float("nan")
    calls = []

    def fail(value, **kwargs):
        calls.append(value)
        raise torch.linalg.LinAlgError("failed to converge")

    monkeypatch.setattr(torch.linalg, "svd", fail)
    with pytest.raises(torch.linalg.LinAlgError, match="failed to converge"):
        mps_factorization._checked_svd(matrix, driver=None)
    assert len(calls) == limit


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cpu_svd_recovers_only_corrupt_finite_spectrum(monkeypatch, dtype):
    matrix = torch.randn(
        2, 136, 128, dtype=dtype, generator=torch.Generator().manual_seed(407)
    ).mH
    original = torch.linalg.svd
    calls = []
    healthy = []

    def corrupt(value, **kwargs):
        calls.append((value.dtype, value.shape))
        factors = original(value, **kwargs)
        if len(calls) == 1:
            healthy.extend(part[0].clone() for part in factors)
            factors.S[1, 0] *= 10
        return factors

    monkeypatch.setattr(torch.linalg, "svd", corrupt)
    u, s, vh = mps_factorization._checked_svd(matrix, driver=None)
    assert calls == [
        (dtype, (2, 128, 136)),
        (
            torch.complex128,
            (1, 128, 136) if dtype == torch.complex64 else (1, 136, 128),
        ),
    ]
    for part, reference in zip((u, s, vh), healthy, strict=True):
        assert torch.equal(part[0], reference)
    tol = 1e-5 if dtype == torch.complex64 else 1e-10
    torch.testing.assert_close((u * s.unsqueeze(-2)) @ vh, matrix, atol=tol, rtol=tol)


@torch.no_grad()
def test_cpu_svd_rejects_corrupt_wide_retry(monkeypatch):
    matrix = torch.eye(128, dtype=torch.complex64)
    original = torch.linalg.svd
    calls = []

    def corrupt(value, **kwargs):
        calls.append(value.dtype)
        factors = original(value, **kwargs)
        factors.S.zero_()
        return factors

    monkeypatch.setattr(torch.linalg, "svd", corrupt)
    with pytest.raises(RuntimeError, match="failed reconstruction"):
        mps_factorization._checked_svd(matrix, driver=None)
    assert calls == [torch.complex64, torch.complex128]
