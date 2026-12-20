"""Fixed-subspace batched projection and explicit gradient policy tests."""

import pytest
import torch

from flagquantum.errors import CapabilityError
from flagquantum.simulation.mps.factorization import _split_pair_matrix_bucket
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.svd_dispatch import (
    _bucket_projection,
    _projection_launcher,
)

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.gpu
@pytest.mark.triton
@cuda
@pytest.mark.parametrize("rows,cols,rank", [(6, 10, 3), (16, 16, 8), (32, 32, 16)])
def test_projection(rows: int, cols: int, rank: int) -> None:
    u = torch.randn(3, 2, rank, rows, dtype=torch.complex64, device="cuda").mH
    a = torch.randn(
        3, 2, rows, cols, dtype=u.dtype, device=u.device, requires_grad=True
    )
    g = torch.randn(
        3, 2, cols, rank, dtype=u.dtype, device=u.device, requires_grad=True
    ).mH
    launch = _projection_launcher()
    actual = launch(u, a)
    torch.testing.assert_close(actual, u.mH @ a)
    for higher in (False, True):
        grad = torch.autograd.grad(
            actual, a, g, create_graph=higher, retain_graph=True
        )[0]
        torch.testing.assert_close(grad, u @ g, atol=1e-5, rtol=1e-5)
        if higher:
            assert torch.autograd.grad(grad.real.sum(), g)[0].isfinite().all()
    with pytest.raises(ValueError):
        launch(u.detach().requires_grad_(), a)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=[cuda, pytest.mark.gpu, pytest.mark.triton])],
)
def test_bucket_gradient(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    torch.manual_seed(7)
    a = torch.randn(
        5, 2, 8, 8, device=device, dtype=torch.complex64, requires_grad=True
    )
    config = MPSConfig(max_bond=4, truncated_gradient="projected_stop_subspace")
    before = _projection_launcher.cache_info()
    for mode in ("off", "torch", "triton"):
        monkeypatch.setenv("FQ_MPS_SVD_PROJECTION", mode)
        split = _split_pair_matrix_bucket(a, left_dim=4, right_dim=4, config=config)
        # Only a subset of bonds contributes to the loss.
        loss = sum(right.abs().square().mean() for _, right, _ in split[::2])
        grad = torch.autograd.grad(loss, a)[0]
        if mode == "off":
            reference = grad
            info = [item[2] for item in split]
        else:
            torch.testing.assert_close(grad, reference, atol=1e-5, rtol=1e-5)
            assert [item[2] for item in split] == info
    assert (_projection_launcher.cache_info() != before) == (device == "cuda")


def test_projection_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_SVD_PROJECTION", "triton")
    a = torch.randn(2, 1, 4, 4, dtype=torch.complex64, requires_grad=True)
    cfg = MPSConfig(max_bond=2)
    split = _split_pair_matrix_bucket(a, left_dim=2, right_dim=2, config=cfg)
    with pytest.raises(CapabilityError, match="truncated MPS"):
        split[0][1].real.sum().backward()
    cfg = MPSConfig(cutoff=0.1, truncated_gradient="projected_stop_subspace")
    assert _bucket_projection(a, a, cfg, [(2, None, 0.0), (3, None, 0.0)]) is None
