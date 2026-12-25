"""Small forward QR must preserve phase-independent MPS observables."""

import pytest
import torch

from flagquantum.simulation.mps import qr_dispatch
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


def test_qr_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FQ_TRITON_MPS_QR", raising=False)
    monkeypatch.delenv("FQ_TRITON_MPS_QR_RECOVERY", raising=False)
    assert not qr_dispatch._allow_pair_qr(MPSConfig(), 12)
    assert not qr_dispatch._allow_pair_qr_recovery()
    monkeypatch.setenv("FQ_TRITON_MPS_QR", "1")
    assert qr_dispatch._allow_pair_qr(MPSConfig(max_bond=64), 12)
    assert not qr_dispatch._allow_pair_qr_recovery()
    assert not qr_dispatch._allow_pair_qr(MPSConfig(max_bond=63), 12)
    assert not qr_dispatch._allow_pair_qr(MPSConfig(cutoff=1e-8), 12)
    assert qr_dispatch._try_pair_qr(torch.eye(4).unsqueeze(0)) is None
    monkeypatch.setenv("FQ_TRITON_MPS_QR_RECOVERY", "1")
    assert qr_dispatch._allow_pair_qr_recovery()
    monkeypatch.setenv("FQ_TRITON_MPS_QR", "0")
    assert not qr_dispatch._allow_pair_qr(MPSConfig(max_bond=64), 12)
    assert qr_dispatch._allow_pair_qr_recovery()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "m,n", [(2, 2), (4, 4), (8, 8), (16, 16), (32, 32), (64, 64), (17, 29), (32, 16)]
)
def test_householder_reconstruction(m: int, n: int) -> None:
    x = torch.randn(4, 1, n, m, device="cuda", dtype=torch.complex64).mH
    x[1, ..., n // 2 :] = 0
    x[2] = 0
    x[3, ..., 0, 0] = 0
    factors = qr_dispatch._try_pair_qr(x)
    assert factors is not None
    q, r = factors
    torch.testing.assert_close(q @ r, x, atol=1e-5, rtol=1e-5)
    identity = torch.eye(min(m, n), device=x.device, dtype=x.dtype)
    torch.testing.assert_close(
        q.mH @ q, identity.expand_as(q.mH @ q), atol=5e-6, rtol=5e-6
    )
    assert not r.tril(-1).count_nonzero()


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_exact_circuit_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import flagquantum as fq
    from flagquantum.simulation.mps import run_mps

    monkeypatch.setenv("FQ_TRITON_MPS_QR", "1")
    launcher = qr_dispatch._qr_launcher()
    shapes = []

    def record(matrix):
        shapes.append(matrix.shape)
        return launcher(matrix)

    monkeypatch.setattr(qr_dispatch, "_qr_launcher", lambda: record)
    c = fq.Circuit(6, device="cuda")
    for layer in range(4):
        for i in range(6):
            c.ry(i, theta=0.23 + i)
        for i in range(layer % 2, 5, 2):
            c.cx(i, i + 1)
    state = run_mps(c, device="cuda", max_bond=8)
    assert shapes
    torch.testing.assert_close(
        state.to_statevector().flatten(), c.state().flatten(), atol=1e-5, rtol=1e-5
    )
    shapes.clear()
    run_mps(c, device="cuda", max_bond=4)
    assert not shapes


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qr_rejects_nonfinite_and_unsupported_inputs() -> None:
    matrix = torch.eye(8, device="cuda", dtype=torch.complex64).repeat(2, 1, 1)
    matrix[1, 2, 3] = complex(float("nan"))
    assert qr_dispatch._try_pair_qr(matrix) is None
    assert qr_dispatch._try_pair_qr(matrix.to(torch.complex128)) is None
    assert qr_dispatch._try_pair_qr(matrix.requires_grad_()) is None
    assert qr_dispatch._try_pair_qr(matrix.new_empty((2, 65, 8))) is None
