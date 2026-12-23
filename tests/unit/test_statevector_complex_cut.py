"""Common-target CX parity, complex rotations, and path caps."""

from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
    fuse_steps,
)
from flagquantum.runtime.executors.statevector.sharding.execution.complex_cut import (
    _complex_plan,
    select_complex,
)

pytestmark = pytest.mark.unit


def test_parity_reduces_crossings():
    c = fq.Circuit(28)
    c.rx(1, 0.33)
    for i in range(27):
        c.cx(i, 27)
    p = select_complex(c.to_ir())
    assert p.paths == 2
    assert [s[3] for s in p.steps] == ["rotation", "parity", "split", "flip"]
    assert p.steps[2][2] == (1 << p.split) - 1
    for i in range(27):
        c.cx(i, 27)
    assert select_complex(c.to_ir()).paths == 1
    for i in range(3):
        c.cx(0, 27)
        c.rz(27, 0.3)
    assert select_complex(c.to_ir()) is None


def test_complex_rejects_dynamic_rotation():
    c = fq.Circuit(24)
    c.rx(1, torch.tensor(0.7))
    assert select_complex(c.to_ir()) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(torch.complex64, 1e-4, 1e-6), (torch.complex128, 2e-12, 2e-14)],
)
@pytest.mark.gpu
@pytest.mark.triton
def test_complex_gpu(reverse, fused, dtype, rtol, atol):
    from flagquantum.runtime.executors.statevector.sharding.execution.product_graph import (
        execute_product,
    )

    c = fq.Circuit(20, dtype=dtype)
    factor_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    for j in range(2):
        for i in range(20):
            (c.rx, c.ry, c.rz)[(i + j) % 3](i, (i - j - 4) / 7)
        target = 0 if reverse ^ bool(j) else 19
        for i in range(20):
            if i != target:
                c.cx(i, target)
    ir = c.to_ir()
    plan = _complex_plan(20, tuple(g.wires for g in ir.instructions))
    assert plan.paths == 4
    matrices = []
    for gate in ir.instructions:
        if gate.name == "cx":
            matrices.append(None)
            continue
        half = torch.tensor(gate.params["theta"] / 2, dtype=factor_dtype)
        co, si = float(half.cos()), float(half.sin())
        mat = {
            "rx": [[co, -1j * si], [-1j * si, co]],
            "ry": [[co, -si], [si, co]],
            "rz": [[co - 1j * si, 0], [0, co + 1j * si]],
        }[gate.name]
        matrices.append(torch.tensor(mat, dtype=dtype, device="cuda"))
    sweep = SimpleNamespace(
        ir=ir,
        matrices=matrices,
        product_plan=plan,
        world_size=8,
        layers=SimpleNamespace(chain_coefficients=None),
        cut_runs=fuse_steps(plan.steps, complex_runs=fused),
        shard_state=SimpleNamespace(),
    )
    shards = []
    for rank in range(8):
        sweep.rank = rank
        sweep.shard_state.amplitudes = torch.empty(
            (1, 1 << 17), device="cuda", dtype=dtype
        )
        execute_product(sweep)
        shards.append(sweep.shard_state.amplitudes)
    restored = torch.cat(shards).T.contiguous().flatten().cpu()
    torch.testing.assert_close(
        restored,
        c.state(refresh=True).flatten(),
        rtol=rtol,
        atol=atol,
    )


def test_complex_fusion_barriers():
    gates = tuple((0, 1 << (11 - i), 0, "rotation", i) for i in range(12))
    assert len(fuse_steps(gates)) == 12
    assert [width for _, width in fuse_steps(gates, complex_runs=True)] == [5, 5, 2]
    for barrier in (
        (1, 512, 0, "rotation", 2),
        (0, 512, 0, "rotation", 6),
        (0, 512, 1024, "parity", 0),
        (0, 256, 0, "rotation", 2),
    ):
        runs = fuse_steps(gates[:2] + (barrier,), complex_runs=True)
        assert [width for _, width in runs] == [2, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("world,paths", [(8, 1), (16, 2), (8, 4), (16, 4)])
@pytest.mark.gpu
@pytest.mark.triton
def test_packed_complex_words(world, paths):
    from flagquantum.simulation.kernels.triton.statevector.sharding.complex_cut import (
        write,
    )

    m, n = 64, 1024
    storage = torch.randn(paths * (m + n), 2, device="cuda")
    # Include signed zero and both signs of nonzero real and imaginary parts.
    storage[:8, 0] = -0.0
    for rank in (0, world - 1):
        ref = torch.empty(1, m * n // world, dtype=torch.complex64, device="cuda")
        write(storage, ref, rank, m, n, world, paths, None)
        for indirect in (False, True):
            state = torch.empty_like(ref)
            slot = (
                torch.tensor(state.data_ptr(), device="cuda", dtype=torch.int64)
                if indirect
                else None
            )
            write(
                storage,
                None if indirect else state,
                rank,
                m,
                n,
                world,
                paths,
                slot,
                True,
            )
            assert torch.equal(state.view(torch.int64), ref.view(torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("indirect", [False, True])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.gpu
@pytest.mark.triton
def test_fp64_complex_write(indirect, compact):
    from flagquantum.simulation.kernels.triton.statevector.sharding.complex_cut import (
        write,
    )

    m, n, world, paths, rank = 64, 1024, 8, 4, 5
    storage = torch.randn((paths * (m + n), 2), device="cuda", dtype=torch.float64)
    left = torch.view_as_complex(storage[: paths * m]).view(paths, m)
    right = torch.view_as_complex(storage[paths * m :]).view(paths, n)
    expected = torch.empty((1, m * n // world), device="cuda", dtype=torch.complex128)
    write(storage, expected, rank, m, n, world, paths, None, compact=compact)
    actual = torch.empty_like(expected)
    slot = (
        torch.tensor(actual.data_ptr(), device="cuda", dtype=torch.int64)
        if indirect
        else None
    )
    write(
        storage,
        None if indirect else actual,
        rank,
        m,
        n,
        world,
        paths,
        slot,
        compact=compact,
    )
    reference = torch.zeros((1, m * n // world), device="cuda", dtype=torch.complex128)
    for p in range(paths):
        reference += torch.outer(left[p], right[p, rank::world]).reshape(1, -1)
    torch.testing.assert_close(actual, reference, rtol=2e-12, atol=2e-14)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "paths,complex_path",
    [(1, False), (4, False), (8, False), (16, False), (2, True), (4, True)],
)
@pytest.mark.parametrize("world,rank", [(8, 7), (16, 3)])
@pytest.mark.parametrize("indirect", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.gpu
@pytest.mark.triton
def test_compact_columns(paths, complex_path, world, rank, indirect, streaming):
    from flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut import (
        write_product,
    )

    m, n = 128, 2048
    shape = (paths * (m + n),) + ((2,) if complex_path else ())
    storage = torch.randn(shape, device="cuda")
    expected = torch.empty(m * (n // world), device="cuda", dtype=torch.complex64)
    actual = torch.empty_like(expected)
    write_product(storage, expected, rank, m, n, world, paths, True, packed=True)
    slot = torch.tensor(actual.data_ptr(), device="cuda") if indirect else None
    write_product(
        storage,
        actual,
        rank,
        m,
        n,
        world,
        paths,
        True,
        slot,
        packed=True,
        compact=True,
        streaming=streaming,
    )
    assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))
