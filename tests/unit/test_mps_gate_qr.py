"""Numerical and routing tests for fused gate application and splitting."""

import pytest
import torch

from flagquantum.simulation.mps import qr_dispatch
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


def test_gate_qr_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TRITON_MPS_GATE_QR", "1")
    x = torch.randn(2, 4, 2, 4, dtype=torch.complex64)
    assert qr_dispatch._try_gate_qr(x, torch.eye(4), x, MPSConfig(), 6) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "outer,bond", [(1, 1), (2, 3), (4, 4), (8, 5), (16, 16), (16, 32)]
)
@pytest.mark.parametrize("batched", [False, True])
def test_gate_qr_reconstructs_pair(outer: int, bond: int, batched: bool) -> None:
    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.complex64)

    left = sample(3, outer, 2, bond) / bond**0.5
    left[1] = 0
    right = sample(3, bond, 2, outer).conj()
    gate = sample(3, 4, 4) if batched else sample(4, 4)
    pair = qr_dispatch._gate_qr_launcher()(left, gate, right)
    assert pair is not None
    q, r = pair
    theta = torch.einsum("blsm,bmtr->blstr", left, right).flatten(2, 3)
    ref = torch.einsum("bij,bljr->blir" if batched else "ij,bljr->blir", gate, theta)
    actual = q.flatten(1, 2) @ r.flatten(2)
    torch.testing.assert_close(actual.reshape_as(ref), ref, atol=2e-5, rtol=2e-5)
    eye = torch.eye(2 * outer, device="cuda", dtype=q.dtype).expand_as(actual)
    torch.testing.assert_close(
        q.flatten(1, 2).mH @ q.flatten(1, 2), eye, atol=1e-5, rtol=1e-5
    )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_brickwork(monkeypatch: pytest.MonkeyPatch) -> None:
    import flagquantum as fq
    from flagquantum.simulation.mps import run_mps

    for flag in (
        "FQ_TRITON_MPS_QR",
        "FQ_TRITON_MPS_TWO_SITE",
        "FQ_TRITON_MPS_GATE_QR",
        "FQ_MPS_PACK_ROTATIONS",
    ):
        monkeypatch.setenv(flag, "1")
    c = fq.Circuit(8, device="cuda")
    for layer in range(6):
        for i in range(8):
            c.ry(i, theta=0.21 + i).rz(i, theta=0.37 - layer)
        for i in range(layer % 2, 7, 2):
            c.cx(i, i + 1)
    launcher = qr_dispatch._gate_qr_launcher()
    hits = []

    def record(left, gate, right):
        hits.append(left.shape[0])
        return launcher(left, gate, right)

    monkeypatch.setattr(qr_dispatch, "_gate_qr_launcher", lambda: record)
    s = run_mps(c, device="cuda", max_bond=16)
    assert hits and max(hits) > 1
    torch.testing.assert_close(
        s.to_statevector().flatten(), c.state().flatten(), atol=1e-5, rtol=1e-5
    )
    hits.clear()
    run_mps(c, device="cuda", max_bond=4)
    assert not hits


def test_svd_window(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps.svd_dispatch import _svd_validator

    monkeypatch.setenv("FQ_MPS_SVD_STATS", "1")
    assert _svd_validator(torch.ones(1, 4, 4), MPSConfig(), []) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "m,n",
    [(2, 4), (7, 5), (16, 16), (32, 64), (64, 64), (128, 63), (87, 128), (128, 128)],
)
def test_svd_statistics(m: int, n: int) -> None:
    from flagquantum.simulation.mps.svd_dispatch import _stats_launcher

    matrix = torch.randn(3, 1, m, n, dtype=torch.complex64, device="cuda")
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False, driver="gesvd")
    launch = _stats_launcher()
    cap = min(m, n) - 1
    s[1].zero_()
    cutoff = float(s[0, 0, 1])
    values = launch(u, s, vh, cap, cutoff)
    for row, (rank, gap, weight) in zip(s[:, 0], values, strict=True):
        k = min(cap, max(1, int((row > cutoff).sum())))
        assert rank == k
        assert gap == pytest.approx(float(row[k - 1] - row[k]), abs=1e-6)
        assert weight == pytest.approx(float(row[k:].square().sum()), rel=2e-6)
    u[0, 0, -1, -1] = float("inf")
    s[1, 0, 0] = float("nan")
    vh[2, 0, -1, -1] = complex(0, float("nan"))
    assert all(row[0] == 0 for row in launch(u, s, vh, cap, 0.0))


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_svd_split(monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.simulation.mps.factorization import _split_pair_matrix_bucket
    from flagquantum.simulation.mps.svd_dispatch import _stats_launcher

    x = torch.randn(3, 1, 8, 12, device="cuda", dtype=torch.complex64)
    config = MPSConfig(cutoff=0.01, max_bond=4)
    monkeypatch.setenv("FQ_MPS_SVD_STATS", "0")
    expected = _split_pair_matrix_bucket(x, left_dim=4, right_dim=6, config=config)
    monkeypatch.setenv("FQ_MPS_SVD_STATS", "1")
    before = _stats_launcher.cache_info()
    result = _split_pair_matrix_bucket(x, left_dim=4, right_dim=6, config=config)
    assert before != _stats_launcher.cache_info()
    for (q, r, info), (left, right, ref) in zip(result, expected, strict=True):
        torch.testing.assert_close(q, left)
        torch.testing.assert_close(r, right)
        assert info["rank"] == ref["rank"]
        assert info["discarded_weight"] == pytest.approx(
            ref["discarded_weight"], rel=2e-6
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_packed_rotations_read_live_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    import flagquantum as fq
    from flagquantum.simulation.mps import run_mps

    theta = torch.tensor(0.23, device="cuda")
    trainable = torch.tensor(0.41, device="cuda", requires_grad=True)
    c = fq.Circuit(3, device="cuda")
    for i, t in enumerate([theta, theta, trainable]):
        c.ry(i, theta=t).rz(i, theta=theta)
    for value in (0.12, 0.72):
        theta.fill_(value)
        monkeypatch.setenv("FQ_MPS_PACK_ROTATIONS", "0")
        ref = run_mps(c, device="cuda").to_statevector()
        monkeypatch.setenv("FQ_MPS_PACK_ROTATIONS", "1")
        out = run_mps(c, device="cuda").to_statevector()
        torch.testing.assert_close(out, ref)
        torch.testing.assert_close(
            torch.autograd.grad(out.real.sum(), trainable),
            torch.autograd.grad(ref.real.sum(), trainable),
        )


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_wide_svd_statistics_require_shard_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.mps.svd_dispatch import (
        _svd_validator,
        shard_svd_diagnostics,
    )

    matrix = torch.randn(1, 128, 128, device="cuda", dtype=torch.complex64)
    config = MPSConfig(max_bond=64, cutoff=0)
    monkeypatch.setenv("FQ_MPS_SVD_STATS", "1")
    monkeypatch.delenv("FQ_MPS_SHARD_SVD_STATS", raising=False)
    assert _svd_validator(matrix, config, [], sharded=True) is None
    monkeypatch.setenv("FQ_MPS_SHARD_SVD_STATS", "1")
    assert _svd_validator(matrix, config, []) is None
    assert (
        _svd_validator(matrix, MPSConfig(max_bond=64, cutoff=1e-5), [], sharded=True)
        is None
    )
    assert (
        _svd_validator(matrix.new_empty(1, 129, 64), config, [], sharded=True) is None
    )
    records: list[tuple[int, float | None, float]] = []
    check = _svd_validator(matrix, config, records, sharded=True)
    before = shard_svd_diagnostics()
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False, driver="gesvd")
    assert check is not None and check(u, s, vh)
    assert records[0][0] == 64 and records[0][2] == pytest.approx(
        float(s[0, 64:].square().sum()), rel=2e-6
    )
    assert shard_svd_diagnostics()["wide_spectra"] == before["wide_spectra"] + 1
    vh[0, -1, -1] = complex(0, float("inf"))
    assert not check(u, s, vh)
    assert (
        len(records) == 1
        and shard_svd_diagnostics()["wide_spectra"] == before["wide_spectra"] + 1
    )
