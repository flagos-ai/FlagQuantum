"""Captured Jacobi buckets must retain the eager validation and output lifetime."""

from dataclasses import replace

import pytest
import torch

from flagquantum.simulation.mps import bucket_graph as bg
from flagquantum.simulation.mps import rank_local as rl
from flagquantum.simulation.mps.models import MPSConfig
from flagquantum.simulation.mps.svd_dispatch import _try_bucket_jacobi

pytestmark = pytest.mark.unit


def test_bucket_cpu() -> None:
    t = torch.ones((2, 2, 2, 2), dtype=torch.complex64)
    assert (
        bg.replay_bucket(
            t, t, torch.eye(4), MPSConfig(max_bond=4), rl._contract_shard_pair
        )
        is None
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "count,rows,cols,cap",
    [
        (2, 1, 1, 2),
        (3, 4, 4, 4),
        (5, 8, 4, 8),
        (4, 4, 8, 5),
        (3, 16, 16, 16),
        (6, 4, 4, 4),
        (7, 8, 4, 6),
        (8, 8, 8, 16),
        (9, 4, 8, 4),
        (10, 16, 16, 16),
    ],
)
@torch.no_grad()
def test_checked_replay(
    count: int, rows: int, cols: int, cap: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_MPS_SHARD_STREAMS", "1")
    monkeypatch.setattr(bg._cache, "entries", {})
    config = MPSConfig(max_bond=cap)
    rank = min(cap, 2 * rows, 2 * cols)
    rng = torch.Generator(device="cuda").manual_seed(711)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.complex64, generator=rng)

    saved = []
    for n in (1, count, 1, count):
        a, b, g = rand(count, rows, 2, 4), rand(count, 4, 2, cols), rand(n, 4, 4).mT
        result = bg.replay_bucket(a, b, g, config, rl._contract_shard_pair)
        ref = rl._contract_shard_pair(a, b, g).reshape(count, 1, 2 * rows, 2 * cols)
        baseline = _try_bucket_jacobi(ref, config, "gesvd", sharded=True)
        assert result is not None and baseline is not None
        x, y, d = baseline
        for i, (u, v, info) in enumerate(result):
            assert info["rank"] == rank and info["original_rank"] == min(
                2 * rows, 2 * cols
            )
            assert info["discarded_weight"] == d[i][1]
            if rank < min(2 * rows, 2 * cols):
                assert info["singular_value_gap"] == d[i][0]
            else:
                assert "singular_value_gap" not in info
            saved.extend(((u, x[i]), (v, y[i])))
    assert len(bg._cache.entries) == 2
    a[-1].fill_(float("nan"))
    assert bg.replay_bucket(a, b, g, config, rl._contract_shard_pair) is None
    for u, x in saved:
        torch.testing.assert_close(u.reshape_as(x), x, atol=0, rtol=0)
    a.zero_()
    assert (
        bg.replay_bucket(a, b, g, replace(config, cutoff=1e-6), rl._contract_shard_pair)
        is None
    )
    assert (
        bg.replay_bucket(a.requires_grad_(), b, g, config, rl._contract_shard_pair)
        is None
    )
