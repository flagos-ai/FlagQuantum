"""Compare optimized circuits with their unmodified source across fixed seeds."""

import pytest
import torch

import flagquantum as fq
from flagquantum.algorithms.transforms import optimize_gates, transform

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("seed", range(32))
def test_random_shared_rotations(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(3, generator=g, dtype=torch.float64, requires_grad=True)
    n = 2 + seed % 3
    c = fq.Circuit(n, dtype="complex128").h(0).h(0).ry(0, x[0]).ry(0, x[1])
    for op, q, k in torch.randint(0, 12, (18, 3), generator=g).tolist():
        q %= n
        if op % 4 == 3:
            c.cx(q, (q + 1) % n)
        else:
            (c.rx, c.ry, c.rz)[op % 4](q, x[k % 3])
    reduced = transform(c, optimize_gates).circuits[0]
    assert len(reduced) < len(c)
    a, b = (fq.run(t).to_statevector().flatten() for t in (c, reduced))
    torch.testing.assert_close(
        torch.vdot(a, b).abs(), a.real.new_tensor(1.0), atol=1e-10, rtol=0
    )
    observable = fq.Z(0) + 0.3 * (fq.X(0) @ fq.Y(1))
    u, v = (
        fq.run(t, outputs=fq.expectation(observable)).expectation().sum()
        for t in (c, reduced)
    )
    torch.testing.assert_close(u, v)
    torch.testing.assert_close(
        torch.autograd.grad(u, x)[0], torch.autograd.grad(v, x)[0]
    )


def test_stage_snapshots_are_opt_in_and_structurally_independent():
    c = fq.Circuit(2).h(0).h(0).cx(0, 1)
    assert transform(c, optimize_gates).snapshots == ()

    def split(t):
        return (t, t.copy().x(0)), torch.stack

    batch = transform(c, split, optimize_gates, capture=True)
    batch.circuits[0].x(1)
    c.h(0)
    assert (
        tuple(tuple(map(len, stage)) for stage in batch.snapshots)
        == batch.stage_counts
        == ((3,), (3, 4), (1, 2))
    )


def test_measurement_boundary_rejected_before_optimizer():
    c = fq.Circuit(1).h(0).measure(0).h(0)
    with pytest.raises(TypeError, match="static"):
        transform(c, optimize_gates, capture=True)
