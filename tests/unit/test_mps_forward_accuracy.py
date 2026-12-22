"""Balanced two-site splits preserve the symmetric local SVD convention."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.factorization import (
    _balanced_forward,
    _split_pair_matrix_bucket,
)
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("cap", [2, 4])
def test_symmetric_singular_values(cap: int) -> None:
    torch.manual_seed(48)
    matrices = torch.randn(3, 2, 4, 6, dtype=torch.complex128)
    splits = _split_pair_matrix_bucket(
        matrices, left_dim=2, right_dim=3, config=MPSConfig(max_bond=cap), balanced=True
    )
    for matrix, (left, right, info) in zip(matrices, splits, strict=True):
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        a = left.flatten(1, 2)
        b = right.flatten(2)
        expected = torch.diag_embed(s[:, :cap]).to(matrix.dtype)
        torch.testing.assert_close(a.mH @ a, expected)
        torch.testing.assert_close(b @ b.mH, expected)
        torch.testing.assert_close(a @ b, u[:, :, :cap] @ expected @ vh[:, :cap])
        assert info["discarded_weight"] == pytest.approx(
            s[:, cap:].square().sum(-1).max().item()
        )


def test_forward_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    cfg = MPSConfig(max_bond=4)
    assert not _balanced_forward(cfg)
    with torch.no_grad():
        assert _balanced_forward(cfg)
        assert not _balanced_forward(MPSConfig())
        assert not _balanced_forward(MPSConfig(max_bond=4, cutoff=1e-7))
        monkeypatch.setenv("FQ_MPS_FIXED_RANK_QR", "1")
        assert not _balanced_forward(cfg)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA required"
                ),
            ],
        ),
    ],
)
@torch.no_grad()
def test_forward_balanced_chain(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    torch.manual_seed(302)
    c = fq.Circuit(8, device=device, dtype=torch.complex128)
    for layer in range(8):
        for i in range(8):
            y, z = torch.randn(2).tolist()
            c.ry(i, theta=y).rz(i, theta=z)
        for i in range(layer % 2, 7, 2):
            c.cx(i, i + 1)
    state = run_mps(c, device=device, max_bond=16)
    assert not state.truncation_records
    torch.testing.assert_close(
        state.to_statevector().flatten(), c.state().flatten(), atol=1e-6, rtol=1e-6
    )
    limited = run_mps(c, device=device, max_bond=4)
    assert limited.truncation_records and not limited._canonical_center_valid
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "0")
    serial = run_mps(c, device=device, max_bond=4)
    torch.testing.assert_close(
        limited.to_statevector(), serial.to_statevector(), atol=1e-6, rtol=1e-6
    )


@torch.no_grad()
def test_balanced_single_pair_respects_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    circuit = fq.Circuit(2, dtype=torch.complex128)
    circuit.ry(0, theta=0.7).cx(0, 1)
    monkeypatch.delenv("FQ_MPS_BALANCED_SVD", raising=False)
    original = run_mps(circuit, max_bond=2)
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    balanced = run_mps(circuit, max_bond=2)
    assert not balanced.truncation_records
    assert not balanced._canonical_center_valid
    left, right = (site[0].reshape(2, 2) for site in balanced.tensors)
    torch.testing.assert_close(left.mH @ left, right @ right.mH)
    assert not torch.allclose(left.mH @ left, torch.eye(2, dtype=left.dtype))
    torch.testing.assert_close(balanced.to_statevector(), original.to_statevector())
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "0")
    disabled = run_mps(circuit, max_bond=2)
    for a, b in zip(disabled.tensors, original.tensors, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
