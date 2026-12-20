"""Balanced two-site splits preserve the symmetric local SVD convention."""

import pytest
import torch

import flagquantum as fq
from flagquantum.simulation.mps import run_mps
from flagquantum.simulation.mps.factorization import _split_pair_matrix_bucket
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.state import _balanced_forward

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
    state = run_mps(c, max_bond=16)
    assert not state.truncation_records
    torch.testing.assert_close(
        state.to_statevector().flatten(), c.state().flatten(), atol=1e-6, rtol=1e-6
    )
    limited = run_mps(c, max_bond=4)
    assert limited.truncation_records and not limited._canonical_center_valid
    monkeypatch.setenv("FQ_MPS_SPATIAL_BUCKET", "0")
    serial = run_mps(c, max_bond=4)
    torch.testing.assert_close(
        limited.to_statevector(), serial.to_statevector(), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("bucket", [False, True])
@torch.no_grad()
def test_small_balanced_solver_keeps_storage_dtype(
    monkeypatch: pytest.MonkeyPatch, bucket: bool
) -> None:
    from flagquantum.simulation.mps import factorization

    seen = []
    original = torch.linalg.svd

    def observe(source: torch.Tensor, **options):
        seen.append(source.dtype)
        return original(source, **options)

    monkeypatch.setattr(torch.linalg, "svd", observe)
    matrices = torch.randn(3, 1, 8, 12, dtype=torch.complex64)
    params = dict(left_dim=4, right_dim=6, config=MPSConfig(max_bond=4), balanced=True)
    if bucket:
        pairs = factorization._split_pair_matrix_bucket(matrices, **params)
    else:
        pairs = (factorization._split_pair_matrix(matrices[0], **params),)
    assert seen == [torch.complex128]
    for i, (left, right, info) in enumerate(pairs):
        assert left.dtype == right.dtype == torch.complex64
        u, s, vh = original(matrices[i].to(torch.complex128), full_matrices=False)
        expected = (u[..., :4] * s[..., :4].unsqueeze(-2)) @ vh[..., :4, :]
        torch.testing.assert_close(
            left.flatten(1, 2) @ right.flatten(2), expected.to(torch.complex64)
        )
        assert info["rank"] == 4
    factorization._split_pair_matrix(
        matrices[0], left_dim=4, right_dim=6, config=MPSConfig(max_bond=4)
    )
    assert seen[-1] == torch.complex64


def test_precision_policy_is_limited_to_small_forward_splits() -> None:
    from flagquantum.simulation.mps.factorization import _promote_balanced_svd

    matrix = torch.eye(16, dtype=torch.complex64)
    cfg = MPSConfig(max_bond=8)
    assert not _promote_balanced_svd(matrix, cfg, True)
    with torch.no_grad():
        assert _promote_balanced_svd(matrix, cfg, True)
        assert not _promote_balanced_svd(matrix, cfg, False)
        assert not _promote_balanced_svd(matrix, MPSConfig(max_bond=16), True)
        assert not _promote_balanced_svd(matrix.to(torch.complex128), cfg, True)
        assert not _promote_balanced_svd(
            torch.eye(32, dtype=torch.complex64), cfg, True
        )


@pytest.mark.parametrize("site", [0, 2, 4])
@torch.no_grad()
def test_balanced_swap_skips_dense_gate(
    monkeypatch: pytest.MonkeyPatch, site: int
) -> None:
    from flagquantum.simulation.mps.state import MPSState

    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "1")
    rng = torch.Generator().manual_seed(774)
    widths = [1, 2, 4, 4, 4, 2, 1]
    sites = [
        torch.randn(
            2, widths[i], 2, widths[i + 1], dtype=torch.complex64, generator=rng
        )
        for i in range(6)
    ]
    expected = MPSState(sites, config=MPSConfig(max_bond=4))
    actual = MPSState(sites, config=MPSConfig(max_bond=4))
    expected.apply_two(torch.eye(4, dtype=torch.complex64)[[0, 2, 1, 3]], site)
    monkeypatch.setattr(
        actual, "apply_two", lambda *_: pytest.fail("unexpected dense gate")
    )
    actual.apply_swap(site)
    assert actual.local_swap_count == 1 and actual.eager_two_site_regions == 1
    assert actual.truncation_records == expected.truncation_records
    torch.testing.assert_close(actual.to_statevector(), expected.to_statevector())
