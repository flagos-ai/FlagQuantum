"""Singleton SVD diagnostics must leave the strict split and fallback policy intact."""

import json
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.runners.tn import benchmark_mps_svd
from flagquantum.simulation.mps import factorization
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.svd_dispatch import (
    _single_svd_statistics,
    _svd_validator,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(
    "limit,cutoff", [(4, 0.0), (1, 0.0), (4, 0.25), (4, 2.0), (3, 0.1)]
)
def test_rank_gap_and_discarded_weight(
    dtype: torch.dtype, limit: int, cutoff: float
) -> None:
    u = torch.eye(6, dtype=dtype)[None, :, :4]
    vh = torch.eye(4, dtype=dtype)[None].mH
    s = torch.tensor([[1.0, 0.5, 0.25, 0.125]], dtype=u.real.dtype)
    config = MPSConfig(max_bond=limit, cutoff=cutoff)
    ranks, gaps, errors = factorization._bucket_truncation(s.unsqueeze(0), config)
    assert _single_svd_statistics(u, s, vh, limit, cutoff) == (
        ranks[0],
        gaps[0],
        errors[0],
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("factor", ["real", "imag", "s", "vh"])
def test_component_validation_including_discarded_columns(
    bad: float, factor: str
) -> None:
    u = torch.eye(4, dtype=torch.complex128)[None]
    s = torch.ones((1, 4), dtype=torch.float64)
    vh = u.clone().mH
    if factor == "s":
        s[0, -1] = bad
    elif factor == "vh":
        vh[0, -1, -1] = u.new_tensor(complex(1.0, bad))
    else:
        getattr(u, factor)[0, 1, -1] = bad
    assert _single_svd_statistics(u, s, vh, 2, 0.1) is None


def test_component_validation_does_not_overflow_magnitude() -> None:
    u = torch.eye(4, dtype=torch.complex64)[None]
    u[0, 0, 0] = u.new_tensor(complex(3e38, 3e38))
    assert _single_svd_statistics(u, torch.ones(1, 4), u.mH, 4, 0) == (4, None, 0.0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_single_cuda_split_matches_generic_path(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.delenv("FQ_MPS_SVD_STATS", raising=False)
    matrix = torch.randn(1, 32, 16, dtype=dtype, device="cuda")
    config = MPSConfig(max_bond=7, cutoff=1e-6)
    assert _svd_validator(matrix, config, []) is not None
    assert _svd_validator(matrix.expand(2, -1, -1), config, []) is None
    assert _svd_validator(matrix.unsqueeze(0), config, []) is None
    assert _svd_validator(matrix.detach().requires_grad_(), config, []) is None
    actual = factorization._split_pair_matrix(
        matrix, left_dim=16, right_dim=8, config=config
    )
    monkeypatch.setattr(factorization, "_svd_validator", lambda *args: None)
    expected = factorization._split_pair_matrix(
        matrix, left_dim=16, right_dim=8, config=config
    )
    for a, b in zip(actual[:2], expected[:2], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert actual[2]["rank"] == expected[2]["rank"]
    assert actual[2]["discarded_weight"] == pytest.approx(
        expected[2]["discarded_weight"]
    )


def test_cpu_benchmark_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "split.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_mps_svd",
            "--bonds",
            "4",
            "--repeats",
            "1",
            "--output",
            str(output),
        ],
    )
    benchmark_mps_svd.main()
    payload = json.loads(output.read_text())
    assert not payload["scalability_claim_allowed"]
    (row,) = payload["rows"]
    assert row["rank"] == 4 and row["method"] == "svd"
    assert row["squared_error"] == pytest.approx(row["discarded_weight"], abs=1e-12)
    assert row["orthogonality_error"] < 1e-12


def test_failed_validation_does_not_publish_a_stale_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.mps import svd_dispatch

    matrix = torch.eye(4, dtype=torch.complex128)[None]
    config = MPSConfig(max_bond=3, cutoff=0.1)
    stats: list[tuple[int, float | None, float]] = []
    # Exercise the same callback with CPU factors on hosts without CUDA.
    monkeypatch.setattr(svd_dispatch, "cuda_stream_is_capturing", lambda device: False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    check = _svd_validator(matrix, config, stats)
    assert check is not None
    s = torch.tensor([[1.0, 0.5, 0.05, 0.01]], dtype=torch.float64)
    assert not check(matrix, s, matrix * float("nan"))
    assert not stats
    assert check(matrix, s, matrix)
    assert len(stats) == 1
    assert stats[0] == pytest.approx((2, 0.45, 0.0026))
