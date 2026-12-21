"""Regression tests for independent outputs and exact edge replay."""

from dataclasses import replace

import pytest
import torch

from flagquantum.simulation.mps import edge_graph, rank_local, svd_dispatch
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_cpu_does_not_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    site = torch.ones((1, 2, 2, 2), dtype=torch.complex64)
    with torch.no_grad():
        assert (
            edge_graph.try_edge_graph(
                site,
                site,
                torch.eye(4, dtype=site.dtype),
                MPSConfig(max_bond=4),
                rank_local._contract_shard_pair,
            )
            is None
        )


@cuda
@pytest.mark.parametrize(
    "rows,cols",
    [
        (2, 8),
        (4, 16),
        (8, 2),
        (16, 4),
        (8, 32),
        (32, 8),
        (16, 64),
        (64, 16),
        (32, 64),
        (64, 32),
        (16, 16),
        (32, 32),
    ],
)
@torch.no_grad()
def test_edge_refresh(rows: int, cols: int, monkeypatch: pytest.MonkeyPatch) -> None:
    for flag in (
        "FQ_MPS_SHARD_STREAMS",
        "FQ_MPS_NARROW_JACOBI",
        "FQ_MPS_EDGE_GRAPHS",
        "FQ_TRITON_MPS_SHARDED",
    ):
        monkeypatch.setenv(flag, "1")
    monkeypatch.setattr(edge_graph._cache, "entries", {})
    config = MPSConfig(max_bond=64, allow_wide_projection=True)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.complex64, device="cuda")

    def solve(a: torch.Tensor, b: torch.Tensor, g: torch.Tensor):
        return edge_graph.try_edge_graph(
            a, b, g, config, rank_local._contract_shard_pair
        )

    saved = []
    for n in range(3):
        a = rand(1, rows // 2, 2, 4)
        b = rand(1, 4, 2, cols // 2)
        gate = rand(4, 4).T
        if n == 1:
            gate = gate.unsqueeze(0)
        ref = rank_local._contract_shard_pair(a, b, gate).reshape(rows, cols)
        result = solve(a, b, gate)
        assert result is not None
        x, y, info = result
        assert info["rank"] == min(rows, cols) and info["discarded_weight"] == 0
        saved.append((x, y, ref))
    assert len(edge_graph._cache.entries) == 1
    assert solve(a, b, torch.full_like(gate, float("nan"))) is None
    for x, y, ref in saved:
        torch.testing.assert_close(
            x.reshape(rows, -1) @ y.reshape(-1, cols), ref, atol=2e-4, rtol=3e-5
        )
    assert solve(a, b, gate) is not None
    assert solve(a.requires_grad_(), b, gate) is None
    a.requires_grad_(False)
    with torch.cuda.stream(torch.cuda.Stream()):
        assert solve(a, b, gate) is None
    for bad in (replace(config, max_bond=1), replace(config, cutoff=1e-4)):
        assert (
            edge_graph.try_edge_graph(a, b, gate, bad, rank_local._contract_shard_pair)
            is None
        )
    assert (
        svd_dispatch._jacobi_launcher()(ref.unsqueeze(0), 1, device_report=True) is None
    )
    x, y, metadata = rank_local.apply_two_mps_tensors_with_info(
        a, b, gate, config, balanced=True
    )
    assert metadata["method"] == "svd"
    torch.testing.assert_close(
        x.reshape(rows, -1) @ y.reshape(-1, cols), ref, atol=2e-4, rtol=3e-5
    )


@cuda
@pytest.mark.parametrize("seed", [1, 42, 43, 50, 58, 62, 77, 83])
@torch.no_grad()
@pytest.mark.parametrize("rows,cols", [(32, 32), (32, 64), (64, 32)])
def test_rank_deficient_replay(
    rows: int, cols: int, seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small middle bond can delay Jacobi convergence in the null space."""
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setenv("FQ_MPS_NARROW_JACOBI", "1")
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.complex64, generator=rng).cuda()

    a, b, g = rand(1, rows // 2, 2, 4), rand(1, 4, 2, cols // 2), rand(4, 4).T
    ref = rank_local._contract_shard_pair(a, b, g).reshape(rows, cols)
    result = edge_graph.try_edge_graph(
        a,
        b,
        g,
        MPSConfig(max_bond=64, allow_wide_projection=True),
        rank_local._contract_shard_pair,
    )
    assert result is not None
    x, y, info = result
    assert info["rank"] == 32
    torch.testing.assert_close(
        x.reshape(rows, 32) @ y.reshape(32, cols), ref, rtol=3e-5, atol=2e-4
    )
