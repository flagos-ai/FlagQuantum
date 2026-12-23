"""Check eligibility and rank-local amplitudes for split CX chains."""

import pytest
import torch

pytestmark = pytest.mark.unit


def _stages(m=2048, n=8192):
    a, b = m // 2 - 1, n // 2 - 1
    return ((2, 0, 0, 1, -256), (2, a, b, 0, 0), (4, a, b, -511, 256), (4, a, b, 0, 0))


@pytest.mark.parametrize(
    "m,n,world,allowed",
    [
        (2048, 8192, 8, True),
        (2048, 8192, 16, True),
        (65536, 65536, 16, True),
        (1024, 8192, 8, False),
        (2048, 4096, 8, False),
        (2048, 8192, 4, False),
        (2049, 8192, 8, False),
        (2048, 16383, 16, False),
        (131072, 8192, 8, False),
    ],
)
@pytest.mark.triton
def test_boundary_geometry(m, n, world, allowed):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_boundary import (
        eligible,
    )

    assert eligible(_stages(m, n), 4, m, n, world) is allowed


@pytest.mark.parametrize(
    "stage,field,value",
    [
        (0, 0, 1),
        (0, 1, 1),
        (1, 1, 0),
        (2, 2, -2),
        (3, 4, -4),
        (2, 3, 1),
        (2, 4, 3),
        (0, 4, 0),
        (0, 4, -8192),
    ],
)
@pytest.mark.triton
def test_reject_unmatched_chains(stage, field, value):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_boundary import (
        eligible,
    )

    stages = [list(s) for s in _stages()]
    stages[stage][field] = value
    assert not eligible(tuple(map(tuple, stages)), 4, 2048, 8192, 8)


@pytest.mark.parametrize("rank,world", [(0, 8), (15, 16)])
@pytest.mark.gpu
@pytest.mark.triton
def test_chain_boundary_matches_original_factors(rank, world, monkeypatch):
    import os

    pytest.importorskip("triton")
    if os.getenv("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Requires Triton interpreter or CUDA")
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        chain_boundary,
        layer_pair,
    )

    z = torch.linspace(-0.73, 1.14, 96, device=device)
    matrices = torch.stack((z.cos(), -z.sin(), z.sin(), z.cos()), 1)
    runs = (((0, 11, 1023, "init", 0), 1), ((1, 13, 4095, "init", 11), 1))

    def run(wide):
        return layer_pair.factors(
            runs, _stages(), matrices, 4, 2048, 8192, shard=(rank, world), wide=wide
        )

    reference = run(False)
    calls = []
    original = chain_boundary.eligible

    def checked(*args):
        result = original(*args)
        calls.append(result)
        return result

    monkeypatch.setattr(chain_boundary, "eligible", checked)
    actual = run(True)
    assert calls == [True]
    assert actual.numel() == 4 * (2048 + 8192 // world)
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=2e-6)
    assert (actual - reference).norm() < 1e-5 * reference.norm()
