import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
    fuse_steps,
    product_prefix,
    select,
)

pytestmark = pytest.mark.unit


def make_plan(n, flip):
    circuit = fq.Circuit(n)
    cut = n // 2 - 1
    for layer in range(4):
        for w in range(n):
            circuit.ry(w, (w - layer) * 0.17)
        for w in range(n - 1):
            if w != cut - 1:
                circuit.cx(w, w + 1)
        if layer in (0, 2, 3):
            src, dst = 2, n - 4
            if flip ^ (layer == 2):
                src, dst = dst, src
            circuit.cx(src, dst)
    plan = select(circuit.to_ir())
    assert plan.split == cut
    return (
        product_prefix(fuse_steps(plan.steps), cut, n - cut),
        plan.paths,
        1 << cut,
        1 << (n - cut),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("n", [24, 25, 28, 29, 30])
@pytest.mark.parametrize("flip", [True, False])
@pytest.mark.gpu
@pytest.mark.triton
def test_pair_layers(n, flip):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        _factors,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        schedule,
    )

    runs, paths, m, k = make_plan(n, flip)
    stages = schedule(runs, m, k, paths)
    assert stages is not None and len(stages) == 4
    assert schedule(runs[:3], m, k, paths) is None
    theta = torch.arange(4 * n, device="cuda", dtype=torch.float32) * 0.173
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    old = _factors(runs, mat, paths, m, k)
    new = _factors(runs, mat, paths, m, k, stages)
    torch.testing.assert_close(new, old, rtol=1e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("flip", [True, False])
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_pair_layers(flip):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        _factors,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        schedule,
    )

    runs, paths, m, k = make_plan(28, flip)
    stages = schedule(runs, m, k, paths)
    assert stages is not None and len(stages) == 4
    theta = torch.arange(4 * 28, device="cuda", dtype=torch.float64) * 0.173
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    old = _factors(runs, mat, paths, m, k)
    new = _factors(runs, mat, paths, m, k, stages)
    assert new.dtype == old.dtype == torch.float64
    torch.testing.assert_close(new, old, rtol=2e-12, atol=2e-14)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("flip", [True, False])
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_local_product_compact_write(world, flip):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        _local_product,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        schedule,
    )

    runs, paths, m, k = make_plan(24, flip)
    stages = schedule(runs, m, k, paths)
    assert stages is not None and len(stages) == 4
    theta = torch.arange(4 * 24, device="cuda", dtype=torch.float64) * 0.173
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    state = torch.empty(
        (1, m * (k // world)),
        device="cuda",
        dtype=torch.complex128,
    )
    rank = world - 1
    slot = torch.tensor(state.data_ptr(), device="cuda", dtype=torch.int64)
    storage = _local_product(
        runs,
        stages,
        mat,
        paths,
        m,
        k,
        rank,
        world,
        True,
        slot,
    )
    left = storage[: paths * m].view(paths, m)
    right = storage[paths * m :].view(paths, k // world)
    expected = left.transpose(0, 1) @ right
    torch.testing.assert_close(
        state.real.view_as(expected),
        expected,
        rtol=2e-12,
        atol=2e-14,
    )
    assert not state.imag.count_nonzero()


def chain_plan(n, directions):
    circuit = fq.Circuit(n)
    for layer, reverse in enumerate(directions):
        for wire in range(n):
            circuit.ry(wire, 0.017 * (wire - layer))
        order = range(n - 1, -1, -1) if reverse else range(n)
        for a, b in zip(order, order[1:], strict=False):
            circuit.cx(a, b)
    plan = select(circuit.to_ir())
    left, right = plan.split, n - plan.split
    return (
        product_prefix(fuse_steps(plan.steps), left, right),
        1 << left,
        1 << right,
        plan.paths,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("n", [24, 25, 28, 29, 30])
@pytest.mark.parametrize("directions", [(0, 1, 0, 1), (1, 0, 1, 0), (1, 1, 1), (0, 0)])
@pytest.mark.gpu
@pytest.mark.triton
def test_bidirectional(n, directions):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        _factors,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        schedule,
    )

    runs, m, k, paths = chain_plan(n, directions)
    assert schedule(runs, m, k, paths) is None
    stages = schedule(runs, m, k, paths, True)
    assert stages is not None and len(stages) == len(directions)
    assert schedule(runs[:-1], m, k, paths * 2, True) is None
    theta = (
        torch.arange(n * len(directions), device="cuda", dtype=torch.float32) * 0.173
    )
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    old = _factors(runs, mat, paths, m, k)
    new = _factors(runs, mat, paths, m, k, stages)
    torch.testing.assert_close(new, old, rtol=1e-5, atol=2e-6)


@pytest.mark.triton
def test_flip_propagation():
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        _propagate,
    )

    for width in range(2, 17):
        for start in range(width - 1):
            for end in range(start + 1, width):
                for reverse in (False, True):
                    bits = list(range(start, end + 1))
                    if not reverse:
                        bits.reverse()
                    mask = sum(1 << bit for bit in bits[1:]) * (-1 if reverse else 1)
                    for i in range(width):
                        expected = 1 << i
                        for a, b in zip(bits, bits[1:], strict=False):
                            expected ^= ((expected >> a) & 1) << b
                        assert _propagate(1 << i, mask) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("n", [24, 25, 28, 29, 30])
@pytest.mark.parametrize("kind", ["forward", "reverse", "left", "right"])
@pytest.mark.gpu
@pytest.mark.triton
def test_local_finish(n, world, kind):
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        factors,
        schedule,
    )

    if kind in ("left", "right"):
        runs, paths, m, k = make_plan(n, kind == "left")
    else:
        runs, m, k, paths = chain_plan(
            n, (0, 1, 0, 1) if kind == "reverse" else (0, 0, 0, 0)
        )
    stages = schedule(runs, m, k, paths, True)
    assert stages and len(stages) == 4
    theta = torch.arange(4 * n, device="cuda", dtype=torch.float32) * 0.173
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    ref = factors(runs, stages, mat, paths, m, k)
    for rank in (0, world // 2, world - 1):
        out = factors(runs, stages, mat, paths, m, k, shard=(rank, world))
        assert out.numel() == paths * (m + k // world)
        assert torch.equal(out[: paths * m], ref[: paths * m])
        assert torch.equal(
            out[paths * m :].view(paths, -1),
            ref[paths * m :].view(paths, k)[:, rank::world],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("kind", ["forward", "reverse", "left", "right"])
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_local_finish(world, kind):
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        factors,
        schedule,
    )

    if kind in ("left", "right"):
        runs, paths, m, k = make_plan(28, kind == "left")
    else:
        runs, m, k, paths = chain_plan(
            28, (0, 1, 0, 1) if kind == "reverse" else (0, 0, 0, 0)
        )
    stages = schedule(runs, m, k, paths, True)
    assert stages and len(stages) == 4
    theta = torch.arange(4 * 28, device="cuda", dtype=torch.float64) * 0.173
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    ref = factors(runs, stages, mat, paths, m, k)
    assert ref.dtype == torch.float64
    for rank in (0, world // 2, world - 1):
        out = factors(runs, stages, mat, paths, m, k, shard=(rank, world))
        assert out.numel() == paths * (m + k // world)
        assert out.dtype == torch.float64
        assert torch.equal(out[: paths * m], ref[: paths * m])
        assert torch.equal(
            out[paths * m :].view(paths, -1),
            ref[paths * m :].view(paths, k)[:, rank::world],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("right", range(10, 17))
@pytest.mark.gpu
@pytest.mark.triton
def test_final_chain_rank_columns(right, world):
    """Every compact right column agrees with the full, unsharded factor."""
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        factors,
    )

    left = 26 - right
    m, n = 1 << left, 1 << right
    runs = (((0, left, 0, "init", 0), 1), ((1, right, 0, "init", left), 1))
    stages = ((1, 0, 0, 0, 0), (1, m // 2 - 1, n // 2 - 1, 0, 0))
    theta = torch.arange(52, device="cuda", dtype=torch.float32) * 0.173
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    full = factors(runs, stages, mat, 1, m, n)
    for rank in range(world):
        local = factors(runs, stages, mat, 1, m, n, shard=(rank, world))
        assert torch.equal(local[:m], full[:m])
        assert torch.equal(local[m:], full[m + rank :: world])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_final_chain_rank_columns(world):
    """Native FP64 high passes preserve every rank-local final column."""
    from flagquantum.simulation.kernels.triton.statevector.sharding.layer_pair import (
        factors,
    )

    right = 15
    left = 26 - right
    m, n = 1 << left, 1 << right
    runs = (((0, left, 0, "init", 0), 1), ((1, right, 0, "init", left), 1))
    stages = ((1, 0, 0, 0, 0), (1, m // 2 - 1, n // 2 - 1, 0, 0))
    theta = torch.arange(52, device="cuda", dtype=torch.float64) * 0.173
    mat = torch.stack([theta.cos(), -theta.sin(), theta.sin(), theta.cos()], 1)
    full = factors(runs, stages, mat, 1, m, n)
    assert full.dtype == torch.float64
    for rank in range(world):
        local = factors(runs, stages, mat, 1, m, n, shard=(rank, world))
        assert local.dtype == torch.float64
        assert torch.equal(local[:m], full[:m])
        assert torch.equal(local[m:], full[m + rank :: world])
