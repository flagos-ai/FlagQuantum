"""Numerical and routing checks for short-bond forward splits."""

import pytest
import torch

from flagquantum.simulation.mps import factorization, svd_dispatch
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@torch.no_grad()
def test_jacobi_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    x = torch.randn(1, 4, 4, dtype=torch.complex64)
    config = MPSConfig(max_bond=2)
    assert svd_dispatch._try_jacobi(x, config) is None
    if torch.cuda.is_available():
        x = x.cuda()
        for invalid in (
            x.expand(2, -1, -1),
            x.cdouble(),
            x.repeat(1, 5, 1),
            x.detach().requires_grad_(),
        ):
            assert svd_dispatch._try_jacobi(invalid, config) is None
        for unsuitable in (
            MPSConfig(),
            MPSConfig(max_bond=9),
            MPSConfig(max_bond=2, svd_driver="gesvdj"),
            MPSConfig(max_bond=2, cutoff=1e-6),
        ):
            assert svd_dispatch._try_jacobi(x, unsuitable) is None
        with torch.enable_grad():
            assert svd_dispatch._try_jacobi(x, config) is None
        monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "0")
        assert svd_dispatch._try_jacobi(x, config) is None


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@pytest.mark.parametrize(
    "rows,cols,rank", [(2, 2, 2), (8, 16, 8), (16, 8, 5), (7, 13, 3), (16, 16, 8)]
)
def test_balanced_jacobi(rows: int, cols: int, rank: int) -> None:
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(1, cols, rows, generator=rng, dtype=torch.complex64).cuda().mH
    result = svd_dispatch._jacobi_launcher()(x, rank)
    assert result is not None
    left, right, gap, weight = result
    u, s, vh = torch.linalg.svd(x.cdouble(), full_matrices=False, driver="gesvd")
    target = (u[:, :, :rank] * s[:, None, :rank]) @ vh[:, :rank]
    diag = torch.diag_embed(s[:, :rank]).cdouble()
    for actual, expected in (
        (left.cdouble() @ right.cdouble(), target),
        (left.cdouble().mH @ left.cdouble(), diag),
        (right.cdouble() @ right.cdouble().mH, diag),
    ):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert weight == pytest.approx(float(s[:, rank:].square().sum()), rel=1e-9)
    if rank < min(rows, cols):
        assert gap == pytest.approx(float(s[0, rank - 1] - s[0, rank]), rel=1e-9)


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
def test_jacobi_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")
    config = MPSConfig(max_bond=2)
    x = torch.eye(4, device="cuda", dtype=torch.complex64)[None]
    solve = svd_dispatch._jacobi_launcher()
    assert solve(x, 2) is None
    for value in (float("nan"), float("inf")):
        assert solve(x * value, 2) is None
    for singular in ([0, 0, 0, 0], [4, 0, 0, 0], [4, 3, 2, 1], [1, 1, 1, 1]):
        matrix = x * torch.tensor(singular, device=x.device)
        assert (solve(matrix, 2) is None) == (singular == [1, 1, 1, 1])
        left, right, info = factorization._split_pair_matrix(
            matrix, left_dim=2, right_dim=2, config=config, balanced=True
        )
        assert info["rank"] == 2 and info["original_rank"] == 4
        assert info["singular_value_gap"] == pytest.approx(singular[1] - singular[2])
        tail = sum(v * v for v in singular[2:])
        assert info["discarded_weight"] == pytest.approx(tail)
        error = left.reshape(1, 4, 2) @ right.reshape(1, 2, 4) - matrix
        assert float(error.abs().square().sum()) == pytest.approx(tail, abs=1e-6)


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@torch.no_grad()
def test_jacobi_bypasses_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_JACOBI", "1")

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("well-separated spectrum should use the fused split")

    monkeypatch.setattr(factorization, "_cuda_svd", unexpected)
    x = torch.diag(torch.arange(4, device="cuda")).cfloat()[None]
    _, _, info = factorization._split_pair_matrix(
        x, left_dim=2, right_dim=2, config=MPSConfig(max_bond=2), balanced=True
    )
    assert info["discarded_weight"] == pytest.approx(1.0)
