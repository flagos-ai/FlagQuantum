"""Jacobi load layouts for routed swaps and independent two-site gates."""

import pytest
import torch

from flagquantum.simulation.mps import dual_graph as dg
from flagquantum.simulation.mps.forward_planner import ForwardPlanner

pytestmark = pytest.mark.unit


def test_layout_policy_requires_shared_jacobi(tmp_path):
    from benchmarks.mps_mutable_audit import audit
    from benchmarks.mps_mutable_forward import capture

    with pytest.raises(TypeError, match="layout policy"):
        ForwardPlanner(fuse_layout=1)
    with pytest.raises(ValueError, match="requires shared"):
        dg.DualGraph(None, 7, fuse_layout=True)
    with pytest.raises(ValueError, match="requires shared"):
        capture(tmp_path, fuse_layout=True)
    with pytest.raises(ValueError, match="layout policy"):
        audit(tmp_path, fuse_layout=True)


@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("product", [False, True])
def test_pair_layout_matches_materialized_splits(group, product):
    rng = torch.Generator().manual_seed(150)

    def gate(w):
        n = 1 << len(w)
        u = torch.randn(n, n, dtype=torch.complex128, generator=rng)
        return w, torch.linalg.qr(u).Q

    gates = [gate((i,)) for i in range(6)]
    gates += [gate(w) for w in ((0, 1), (2, 3), (4, 5), (5, 0), (1, 4), (3, 2))]
    zero = torch.tensor([1, 0], dtype=torch.complex128).view(1, 2, 1)
    seen = set()

    def solve(x, rank, *, pair_layout=None, independent_bonds=False, **kwargs):
        b, rows, cols = x.shape
        ldim, rdim = rows // 2, cols // 2
        assert pair_layout is None or x.is_contiguous()
        if pair_layout is not None:
            seen.add((pair_layout, independent_bonds))
            if pair_layout == "swap":
                z = x.view(b, ldim, 2, 2, rdim).transpose(2, 3)
            else:
                assert pair_layout == "physical"
                z = x.view(b, 4, ldim, rdim).transpose(1, 2)
            x = z.reshape(b, rows, cols)
        u, s, v = torch.linalg.svd(x, full_matrices=False)
        scale = s[:, :rank].sqrt()
        return u[:, :, :rank] * scale[:, None], v[:, :rank] * scale[:, :, None], s[:, :1]

    def run(fuse):
        return dg._trajectory(
            6, gates, 5, zero, solve, product, group_bonds=group, fuse_layout=fuse
        )

    a, t, orders = run(False)
    assert not seen
    b, u, other = run(True)
    assert ("physical", group) in seen and ("swap", False) in seen
    assert orders == other and torch.equal(t, u)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Jacobi")
@pytest.mark.parametrize("probe", [True, False])
@pytest.mark.parametrize("peak", [True, False])
def test_gpu_layout_and_transposed_tiles(probe, peak):
    solve = dg._jacobi_launcher("complex128", roundoff=probe)
    g = torch.Generator().manual_seed(150)
    options = dict(
        shared_jacobi=True,
        sweep_peak=peak,
        independent_bonds=True,
        device_report="routing" if probe else "screened",
    )
    for m, n in [(2, 4), (14, 4), (4, 14), (14, 14), (8, 32), (32, 16), (32, 32)]:
        x = torch.randn(3, m, n, dtype=torch.complex128, generator=g).cuda()
        x[1].zero_()
        x[2].copy_(torch.eye(m, n, dtype=x.dtype))
        rank = min(7, m, n)
        original = solve(x, rank, **options)
        pair = x.view(3, m // 2, 2, 2, n // 2)
        for layout, raw in (
            ("swap", pair.transpose(2, 3)),
            ("physical", pair.permute(0, 2, 3, 1, 4)),
        ):
            packed = raw.contiguous().view_as(x)
            actual = solve(packed, rank, pair_layout=layout, **options)
            for a, b in zip(original, actual, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert solve(x, rank, pair_layout="unknown", **options) is None
    assert solve(x[:, :3], 2, pair_layout="swap", **options) is None
    assert solve(x.transpose(1, 2), rank, pair_layout="swap", **options) is None
