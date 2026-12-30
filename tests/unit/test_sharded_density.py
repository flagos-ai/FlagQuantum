"""Launch under torchrun with four or eight processes and one GPU per rank."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from flagquantum.core.ir import CircuitIR, Instruction
from flagquantum.simulation.density_matrix import density_matrix_from_ir
from flagquantum.simulation.density_matrix.torch.sharded import sharded_density_from_ir

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def nccl_group():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    owns = not dist.is_initialized()
    if owns:
        dist.init_process_group(
            "nccl",
            timeout=timedelta(seconds=120),
            device_id=torch.device("cuda", local),
        )
    try:
        yield
    finally:
        if owns:
            dist.destroy_process_group()


@pytest.mark.distributed_accel
@pytest.mark.gpu
@pytest.mark.usefixtures("nccl_group")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") != "4" or not torch.cuda.is_available(),
    reason="needs four CUDA ranks",
)
def test_four_rank_density_matches_all_dense_rows() -> None:
    ops = torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex64)
    ir = CircuitIR(
        5,
        tuple(
            Instruction("ry", (i,), params={"theta": 0.5 + 0.15 * i}) for i in range(5)
        )
        + (
            Instruction("cx", (1, 3)),
            Instruction("rz", (4,), params={"theta": 0.39}),
            Instruction("cx", (3, 4)),
            Instruction("cx", (0, 4)),
            Instruction(
                "kraus", (4,), matrix=tuple(ops), metadata={"is_channel": True}
            ),
            Instruction("cx", (1, 0)),
            Instruction(
                "kraus", (2,), matrix=tuple(ops), metadata={"is_channel": True}
            ),
        ),
    )
    reference = density_matrix_from_ir(ir, dtype=torch.complex128)[0]
    for fuse in (True, False):
        state = sharded_density_from_ir(ir, fuse=fuse)
        assert state.storage.shape == (4, 36)
        assert state.exchanges == (2 if fuse else 7)
        torch.testing.assert_close(
            state.rows(0, 32).cpu().to(torch.complex128),
            reference,
            rtol=3e-5,
            atol=2e-6,
        )
        assert abs(state.trace().item() - 1) < 1e-5


@pytest.mark.distributed_cpu
@pytest.mark.parametrize("bit", [1, 2, 4, 8])
def test_mixed_sector_partition(bit: int) -> None:
    from flagquantum.simulation.density_matrix.torch.sharded import _mixed_indices

    # Every lower-triangle address must belong to one spectator pair.
    indices, upper = _mixed_indices(0, 36, bit, torch.device("cpu"))
    assert torch.equal(indices.unique(), torch.arange(136))
    # Only the two opposite orientations of a diagonal spectator block alias.
    diagonal = torch.arange(8)
    diagonal = diagonal * (diagonal + 3) // 2
    assert torch.equal(indices[1, diagonal], indices[2, diagonal])
    assert upper[1, diagonal].all() and not upper[2, diagonal].any()
    keep = torch.ones_like(upper)
    keep[1, diagonal] = False
    assert torch.equal(indices[keep].sort().values, torch.arange(136))


@pytest.mark.distributed_accel
@pytest.mark.gpu
@pytest.mark.usefixtures("nccl_group")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") not in ("4", "8") or not torch.cuda.is_available(),
    reason="requires four or eight CUDA ranks",
)
def test_arbitrary_crossing_and_collective_adjoint() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded_grad import (
        sharded_probabilities,
    )

    generator = torch.Generator().manual_seed(49)
    u, v, w = torch.linalg.qr(
        torch.randn(3, 4, 4, dtype=torch.complex128, generator=generator)
    ).Q

    def make(theta: torch.Tensor) -> CircuitIR:
        return CircuitIR(
            5,
            (
                Instruction("h", (1,)),
                Instruction("rx", (0,), params={"theta": theta[2]}),
                Instruction("ry", (4,), params={"theta": theta[1]}),
                Instruction("cx", (4, 1)),
                Instruction("unitary", (2, 3), matrix=u),
                Instruction("h", (3,)),
                Instruction("rz", (3,), params={"theta": theta[0]}),
                Instruction(
                    "kraus",
                    (4, 0),
                    matrix=(0.8 * v, 0.6 * w),
                    metadata={"is_channel": True},
                ),
                Instruction("cx", (2, 4)),
                Instruction("h", (3,)),
                Instruction("h", (2,)),
                Instruction("h", (4,)),
                Instruction("cx", (4, 3)),
            ),
        )

    angles = torch.tensor([0.39, -0.72, 0.51], dtype=torch.float64, requires_grad=True)
    ref = density_matrix_from_ir(make(angles), dtype=torch.complex128)[0]
    frozen = make(angles.detach())
    shard = sharded_density_from_ir(frozen)
    assert shard.storage.shape == (16 // dist.get_world_size(), 36)
    torch.testing.assert_close(
        shard.rows(0, 32).cpu().to(ref.dtype), ref, atol=3e-6, rtol=2e-5
    )
    x = angles.detach().float().cuda().requires_grad_()
    weights = torch.randn(32, generator=generator)
    (expected,) = torch.autograd.grad(
        (ref.diagonal().real.square() * weights).sum(), angles
    )
    for limit in (0, 1, 3):
        p = sharded_probabilities(
            frozen, x, parameter_indices=(6, 2, 1), max_checkpoints=limit
        )
        torch.testing.assert_close(
            p.double().cpu(), ref.diagonal().real, atol=2e-6, rtol=3e-5
        )
        (g,) = torch.autograd.grad((p.square() * weights.cuda()).sum(), x)
        torch.testing.assert_close(g.double().cpu(), expected, atol=2e-6, rtol=3e-5)


@pytest.mark.distributed_cpu
def test_checkpoint_capacity() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded_grad import (
        _checkpoint_budget,
    )

    dim = 1 << 16
    size = dim * (dim + 1) // 2
    available = 80 * 2**30
    assert _checkpoint_budget(available, 2, size, 3) == 0
    with pytest.raises(RuntimeError, match="insufficient memory"):
        _checkpoint_budget(available, 4, size, 3)
    dim = 1 << 14
    size = dim * (dim + 1) // 2
    assert _checkpoint_budget(available, 2, size, 3) == 3
    assert _checkpoint_budget(available, 2, size, 0) == 0
    assert _checkpoint_budget(12 * 2**30, 2, size, 3) == 1


@pytest.mark.distributed_cpu
def test_compact_snapshot_addresses() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded_grad import (
        _packed_support,
        _snapshot_plan,
    )

    for bits in ((), (0, 2), (1, 4, 6), (15,)):
        mask = sum(1 << bit for bit in bits)
        states = [i for i in range(mask + 1) if not i & ~mask]
        expected = [i * (i + 1) // 2 + j for i in states for j in states if j <= i]
        assert _packed_support(bits, torch.device("cpu")).tolist() == expected
    ops = torch.empty(0)
    steps = (((0,), ops, 0), ((17,), ops, 1))
    size = 65536 * 65537 // 2
    assert _snapshot_plan(steps, 18, 3, 80 * 2**30, 2, size) == ((1, (15,)),)
    dense = tuple(((i,), ops, None) for i in range(16)) + steps
    assert _snapshot_plan(dense, 18, 3, 80 * 2**30, 2, size) == ()


@pytest.mark.distributed_cpu
def test_principal_blocks_with_spectator_coherences() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded import _pauli
    from flagquantum.simulation.density_matrix.torch.sharded_grad import (
        _block_indices,
        _diagonal_blocks,
    )

    generator = torch.Generator().manual_seed(32)
    x = torch.randn(64, 5, dtype=torch.complex64, generator=generator)
    rho = x @ x.mH
    rho /= rho.trace().real
    basis = _pauli(rho.device)
    coeff = torch.einsum("aibj,kij->kab", rho.view(16, 4, 16, 4), basis.conj()) / 4
    r, c = torch.tril_indices(16, 16)
    for active in ((4, 5), (1, 4, 5), (0, 2, 4, 5)):
        labels = _block_indices(6, active, rho.device)
        expected = rho[labels[:, :, None], labels[:, None, :]]
        for world in (4, 8):
            blocks = sum(
                _diagonal_blocks(shard, labels, rank)
                for rank, shard in enumerate(coeff[:, r, c].chunk(world))
            )
            torch.testing.assert_close(blocks, expected, atol=1e-7, rtol=1e-5)


@pytest.mark.distributed_accel
@pytest.mark.gpu
@pytest.mark.usefixtures("nccl_group")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") not in ("4", "8") or not torch.cuda.is_available(),
    reason="requires four or eight CUDA ranks",
)
def test_block_gradient_entangled_prefix() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded_grad import (
        sharded_probabilities,
    )

    generator = torch.Generator().manual_seed(42)
    a, b = torch.linalg.qr(
        torch.randn(2, 4, 4, dtype=torch.complex128, generator=generator)
    ).Q

    def make(t: torch.Tensor) -> CircuitIR:
        return CircuitIR(
            7,
            (
                Instruction("h", (0,)),
                Instruction("cx", (0, 6)),
                Instruction("unitary", (2, 5), matrix=a),
                Instruction("cx", (2, 1)),
                Instruction("ry", (3,), params={"theta": t[1]}),
                Instruction("unitary", (6, 1), matrix=b),
                Instruction("rx", (5,), params={"theta": t[0]}),
                Instruction(
                    "kraus",
                    (3, 6),
                    matrix=(0.6 * a, 0.8 * b),
                    metadata={"is_channel": True},
                ),
                Instruction("rz", (1,), params={"theta": t[2]}),
                Instruction("h", (1,)),
            ),
        )

    t = torch.tensor([0.38, 0.91, -0.21], dtype=torch.float64, requires_grad=True)
    ref = density_matrix_from_ir(make(t), dtype=torch.complex128)[0].diagonal().real
    x = t.detach().float().cuda().requires_grad_()
    p = sharded_probabilities(make(t.detach()), x, parameter_indices=(6, 4, 8))
    torch.testing.assert_close(p.double().cpu(), ref, atol=2e-6, rtol=3e-5)
    weights = torch.randn(128, generator=generator)
    (expected,) = torch.autograd.grad((ref.square() * weights).sum(), t)
    (grad,) = torch.autograd.grad((p.square() * weights.cuda()).sum(), x)
    torch.testing.assert_close(grad.double().cpu(), expected, atol=2e-6, rtol=3e-5)


@pytest.mark.distributed_cpu
def test_frontier_density_and_gradients() -> None:
    from flagquantum.simulation.density_matrix.torch.frontier import (
        _plan,
        _probabilities,
        _restore,
    )

    generator = torch.Generator().manual_seed(44)
    a, b = torch.linalg.qr(
        torch.randn(2, 4, 4, dtype=torch.complex128, generator=generator)
    ).Q
    ref = torch.linspace(0.2, 1.1, 5, dtype=torch.float64, requires_grad=True)
    theta = ref.detach().float().requires_grad_()
    names = ("rx", "ry", "rz", "rx", "ry")
    instructions = [
        Instruction(name, (4 - i,), params={"theta": ref[i]})
        for i, name in enumerate(names)
    ]
    instructions.extend(
        [
            Instruction("unitary", (4, 1), matrix=a),
            Instruction(
                "kraus",
                (0, 3),
                matrix=(0.8 * a, 0.6 * b),
                metadata={"is_channel": True},
            ),
            Instruction("unitary", (1, 2), matrix=b),
        ]
    )
    p = (
        density_matrix_from_ir(
            CircuitIR(6, tuple(instructions)), dtype=torch.complex128
        )[0]
        .diagonal()
        .real
    )
    steps = tuple(
        [((4 - i,), torch.empty(0), i) for i in range(5)]
        + [
            ((4, 1), a[None].cfloat(), None),
            ((0, 3), torch.stack((0.8 * a, 0.6 * b)).cfloat(), None),
            ((1, 2), b[None].cfloat(), None),
        ]
    )
    weights = torch.randn(64, generator=generator)
    (expected,) = torch.autograd.grad((p * weights).sum(), ref)
    for world in (4, 8):
        plan = _plan(steps, 6, world)
        assert plan is not None
        actual = torch.cat(
            [_probabilities(theta, steps, names, plan, r, world) for r in range(world)]
        )
        actual = _restore(actual, plan)
        torch.testing.assert_close(actual.double(), p, atol=2e-6, rtol=3e-5)
        (grad,) = torch.autograd.grad((actual * weights).sum(), theta)
        torch.testing.assert_close(grad.double(), expected, atol=2e-6, rtol=3e-5)
    chain = tuple(((i, i - 1), a[None], None) for i in range(17, 0, -1))
    reverse = _plan(chain, 18, 8)
    assert reverse is not None and reverse.order[0] == 17
    assert _plan(chain + chain[::-1], 18, 8) is None


@pytest.mark.distributed_accel
@pytest.mark.gpu
@pytest.mark.usefixtures("nccl_group")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") not in ("4", "8") or not torch.cuda.is_available(),
    reason="requires four or eight CUDA ranks",
)
@pytest.mark.parametrize("batches", (1, 2))
@pytest.mark.parametrize("precision", ["complex64", "complex128"])
def test_all_wire_density_gradients(
    monkeypatch: pytest.MonkeyPatch, batches: int, precision: str
) -> None:
    from flagquantum.simulation.density_matrix.torch import sharded_grad

    original = sharded_grad._plan

    def batched(*args):
        plan = original(*args)
        assert plan is not None
        return plan._replace(batches=batches)

    monkeypatch.setattr(sharded_grad, "_plan", batched)
    from flagquantum.simulation.density_matrix.torch.sharded_grad import (
        sharded_probabilities,
    )

    def make(t: torch.Tensor) -> CircuitIR:
        channels = torch.tensor(
            [[[1.0, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=torch.complex128
        )
        return CircuitIR(
            7,
            (
                *(
                    Instruction("ry", (i,), params={"theta": t[6 - i]})
                    for i in range(7)
                ),
                *(Instruction("cx", (i + 1, i)) for i in range(6)),
                *(
                    Instruction(
                        "kraus",
                        (i,),
                        matrix=tuple(channels),
                        metadata={"is_channel": True},
                    )
                    for i in range(7)
                ),
                *(
                    Instruction("rx", (i,), params={"theta": t[7 + i]})
                    for i in range(7)
                ),
            ),
            dtype=precision,
        )

    t = torch.linspace(0.3, 1.7, 14, dtype=torch.float64, requires_grad=True)
    ref = density_matrix_from_ir(make(t), dtype=torch.complex128)[0].diagonal().real
    double = precision == "complex128"
    tol = 2e-12 if double else 2e-6
    x = (
        t.detach()
        .to(device="cuda", dtype=torch.float64 if double else torch.float32)
        .requires_grad_()
    )
    p = sharded_probabilities(
        make(t.detach()), x, parameter_indices=(*range(6, -1, -1), *range(20, 27))
    )
    torch.testing.assert_close(
        p.double().cpu(), ref, atol=tol, rtol=tol if double else 3e-5
    )
    weights = torch.linspace(-0.7, 1.1, 128).sin()
    (expected,) = torch.autograd.grad((ref * weights).sum(), t)
    (grad,) = torch.autograd.grad((p * weights.cuda()).sum(), x)
    torch.testing.assert_close(
        grad.double().cpu(), expected, atol=tol, rtol=tol if double else 3e-5
    )


@pytest.mark.distributed_cpu
def test_grid_and_layered_plans() -> None:
    from flagquantum.simulation.density_matrix.torch.frontier import _plan

    op = torch.empty(0)
    grid = [((i,), op, None) for i in range(18)]
    for c in range(6):
        for r in range(3):
            q = 6 * r + c
            if c:
                grid.append(((q - 1, q), op, None))
            if r:
                grid.append(((q - 6, q), op, None))
    grid.extend(((i,), op, None) for i in range(18) for _ in range(2))
    plan = _plan(tuple(grid), 18, 8)
    assert plan is not None and plan.order[:3] == (0, 6, 12) and plan.batches == 1
    assert sorted(e for e in plan.events if e >= 0) == list(range(len(grid)))
    for i in range(18):
        touching = [e for e in plan.events if e >= 0 and i in grid[e][0]]
        assert touching == sorted(touching)
        assert plan.events.index(touching[-1]) < plan.events.index(-i - 1)

    layered = []
    for layer in range(5):
        layered.extend(((i,), op, None) for i in range(18))
        layered.extend(((i, i + 1), op, None) for i in range(layer % 2, 17, 2))
    layered.extend(((i,), op, None) for i in range(18) for _ in range(2))
    for world in (4, 8):
        plan = _plan(tuple(layered), 18, world)
        assert plan is not None and plan.batches * world == 32


@pytest.mark.distributed_cpu
def test_large_probability_plan_bounds() -> None:
    from flagquantum.simulation.density_matrix.torch.frontier import _plan

    op = torch.empty(0)
    chain = tuple(((i, i + 1), op, None) for i in range(23))
    for world in (1, 4, 8):
        plan = _plan(chain, 24, world)
        assert plan is not None
        assert 1 <= plan.batches <= 64
        assert _plan(chain + chain[::-1], 24, world) is None
        assert _plan(chain, 25, world) is None
        assert _plan(chain * 12, 24, world) is None
    assert _plan(chain, 24, 3) is None


@pytest.mark.distributed_accel
@pytest.mark.gpu
@pytest.mark.usefixtures("nccl_group")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") not in ("4", "8") or not torch.cuda.is_available(),
    reason="requires four or eight CUDA ranks",
)
def test_large_plan_refuses_full_density_fallback() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded_grad import (
        sharded_probabilities,
    )

    chain = tuple(Instruction("cx", (i, i + 1)) for i in range(23))
    ir = CircuitIR(
        24, (Instruction("ry", (0,), params={"theta": 0.1}), *chain, *chain[::-1])
    )
    with pytest.raises(ValueError, match="full density fallback disabled"):
        sharded_probabilities(
            ir, torch.tensor([0.1], device="cuda"), parameter_indices=(0,)
        )


@pytest.mark.distributed_accel
@pytest.mark.gpu
@pytest.mark.usefixtures("nccl_group")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") not in ("2", "4", "8")
    or not torch.cuda.is_available(),
    reason="requires two, four or eight CUDA ranks",
)
def test_double_density_rows() -> None:
    g = torch.Generator().manual_seed(772)
    dtype = torch.complex128
    op = torch.linalg.qr(torch.randn(4, 4, dtype=dtype, generator=g)).Q
    noise = tuple(torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=dtype))
    ir = CircuitIR(
        5,
        (
            Instruction("unitary", (1, 0), matrix=op),
            Instruction("unitary", (3, 1), matrix=op),
            Instruction("kraus", (4,), matrix=noise, metadata={"is_channel": True}),
            Instruction("cz", (0, 4)),
            Instruction("unitary", (4, 3), matrix=op),
            Instruction("kraus", (2,), matrix=noise, metadata={"is_channel": True}),
        ),
        dtype="complex128",
    )
    reference = density_matrix_from_ir(ir, dtype=dtype)[0]
    for fuse in (True, False):
        state = sharded_density_from_ir(ir, fuse=fuse)
        assert state.storage.dtype == dtype
        assert state.storage.shape == (16 // dist.get_world_size(), 36)
        torch.testing.assert_close(
            state.rows(0, 32).cpu(), reference, atol=1e-13, rtol=1e-12
        )
        assert abs(state.trace().item() - 1) < 1e-12


def test_transfer_scheduler_preserves_crossing_boundaries() -> None:
    from flagquantum.simulation.density_matrix.torch.sharded import _schedule_transfers

    gen = torch.Generator().manual_seed(910)

    def matrix(sectors: int) -> torch.Tensor:
        return torch.randn(sectors, 16, 16, dtype=torch.complex128, generator=gen)

    a, b, c = matrix(1), matrix(4), matrix(1)
    high = ((0,), torch.eye(2).unsqueeze(0), None)
    control = ((1,), torch.eye(2).unsqueeze(0), None)
    mixed = ((), torch.eye(64), 1)
    first, conditional, last = ((), a, None), ((), b, 2), ((), c, None)
    steps = _schedule_transfers([first, high, conditional, high, last], 5)
    assert len(steps) == 3 and steps[-1][2] == 2
    torch.testing.assert_close(steps[-1][1], c @ b @ a)
    for barrier in (control, mixed, ((), matrix(4), 1)):
        steps = _schedule_transfers([conditional, barrier, conditional], 5)
        assert len(steps) == 3 and steps[1][1] is barrier[1]


@pytest.mark.distributed_accel
@pytest.mark.gpu
@pytest.mark.usefixtures("nccl_group")
@pytest.mark.skipif(
    os.environ.get("WORLD_SIZE") not in ("2", "4", "8")
    or not torch.cuda.is_available(),
    reason="requires two, four or eight CUDA ranks",
)
def test_disjoint_high_maps_share_one_exchange() -> None:
    dt = torch.complex128
    noise = tuple(torch.tensor([[[1, 0], [0, 0.8]], [[0, 0.6], [0, 0]]], dtype=dt))
    ir = CircuitIR(
        5,
        (
            Instruction("h", (3,)),
            Instruction("h", (1,)),
            Instruction("rx", (4,), params={"theta": 0.41}),
            Instruction("kraus", (1,), matrix=noise, metadata={"is_channel": True}),
            Instruction("cz", (1, 3)),
            Instruction("h", (0,)),
            Instruction("kraus", (3,), matrix=noise, metadata={"is_channel": True}),
        ),
        dtype="complex128",
    )
    expected = density_matrix_from_ir(ir, dtype=dt)[0]
    fused = sharded_density_from_ir(ir)
    separate = sharded_density_from_ir(ir, fuse=False)
    assert fused.exchanges == 1 and separate.exchanges == 4
    assert fused.exchange_bytes * 4 == separate.exchange_bytes
    for state in (fused, separate):
        torch.testing.assert_close(
            state.rows(0, 32).cpu(), expected, atol=1e-13, rtol=1e-12
        )
