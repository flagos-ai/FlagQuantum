"""Full-amplitude checks for the initial local X-basis transform."""

import random
from dataclasses import replace

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.statevector.operations import _instruction_matrix
from flagquantum.simulation.statevector.x_basis import (
    hadamard_tiles,
    x_basis_factors,
    x_basis_program,
    x_basis_tiles,
)

pytestmark = pytest.mark.unit


def _word(n, seed):
    rng = random.Random(seed)
    gates = [
        Instruction("ry", (i,), {"theta": rng.uniform(-3, 3)})
        for i in rng.sample(range(n), n)
    ]
    for _ in range(50):
        a, b = rng.sample(range(n), 2)
        gates.append(Instruction("cx", (a, b)))
        gates.append(
            Instruction("rx", (rng.randrange(n),), {"theta": rng.uniform(-2, 2)})
        )
    return tuple(gates)


def _apply(state, wires, matrix):
    axes = (*wires, *(i for i in range(state.ndim) if i not in wires))
    permuted = state.permute(axes)
    result = matrix @ permuted.reshape(matrix.shape[0], -1)
    return result.reshape(permuted.shape).permute(
        tuple(axes.index(i) for i in range(len(axes)))
    )


@pytest.mark.parametrize("n", [3, 4, 7, 8, 9, 10])
def test_x_basis_permutation_phases_and_tiles(n):
    gates = _word(n, 104 + n)
    program = x_basis_program(gates, n)
    assert program is not None
    matrices = tuple(
        _instruction_matrix(g, device=torch.device("cpu"), dtype=torch.complex64)
        for g in gates
    )
    expected = torch.zeros((2,) * n, dtype=torch.complex64)
    expected.flatten()[0] = 1
    for g, m in zip(gates, matrices, strict=True):
        expected = _apply(expected, g.wires, m)
    left, middle, right, masks, angles = x_basis_factors(program, gates, matrices)
    assert len(masks) == 30 + len(angles) and len(angles) % 8 == 0
    actual = torch.empty(2**n, dtype=torch.complex64)
    for i in range(2**n):
        signs = [(i & m).bit_count() % 2 for m in masks.tolist()]
        src = sum(v << j for j, v in enumerate(signs[:30]))
        phase = sum(
            a if bit else -a for a, bit in zip(angles.tolist(), signs[30:], strict=True)
        )
        actual[i] = (
            left[src // len(right) ** 2]
            * middle[(src // len(right)) % len(right)]
            * right[src % len(right)]
            * torch.exp(torch.tensor(1j * phase))
        )
    actual = actual.reshape(expected.shape)
    for bits, factors in hadamard_tiles(actual, x_basis_tiles(n)):
        for j, m in enumerate(factors):
            actual = _apply(
                actual, tuple(n - 1 - i for i in bits[2 * j : 2 * j + 2]), m
            )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("width", range(24, 30))
def test_x_basis_tiles_cover_shard_once(width):
    groups = x_basis_tiles(width)
    assert all(2 <= len(group) <= 8 for group in groups)
    assert [i for group in groups for i in group] == list(range(width))


def test_x_basis_rejects_unsafe_prefixes():
    gates = _word(5, 72)
    assert x_basis_program(gates, 5)
    assert x_basis_program((gates[1], *gates[1:]), 5) is None
    assert x_basis_program(gates[:5], 5) is None
    for changes in (
        dict(name="rz"),
        dict(wires=(5,)),
        dict(matrix=torch.eye(2)),
        dict(metadata={"custom": True}),
        dict(params={"theta": torch.tensor(0.2)}),
        dict(params={"theta": 1e10}),
    ):
        assert x_basis_program((*gates[:-1], replace(gates[-1], **changes)), 5) is None
    assert x_basis_program(gates + (gates[-1],) * 200, 5) is None


@pytest.mark.parametrize("width", range(24, 30))
def test_x_basis_constants_bind_without_retaining_the_shard(width):
    import ctypes

    from flagquantum.simulation.statevector.triton.sharding import Batch

    gates = _word(width, 52)
    program = x_basis_program(gates, width)
    assert program is not None
    factors = x_basis_factors(
        program, gates, tuple(torch.eye(2, dtype=torch.complex64) for _ in range(width))
    )
    left, middle, right, masks, angles = factors
    assert len(left) * len(middle) * len(right) == 1 << width
    assert len(middle) == len(right)
    assert all(
        t.dtype == torch.float32 and t.is_contiguous()
        for t in (left, middle, right, angles)
    )
    assert masks.dtype == torch.int32
    state = torch.empty(128, dtype=torch.complex64)
    batch = Batch(zero_start=True)
    grid = batch.launch_grid("shard-x-basis", 1 << (width - 8))
    assert grid == 1 << (width - 8)
    batch.append(
        ctypes.c_void_p(1),
        "shard-x-basis",
        (state, *factors),
        (len(angles), width // 3, 0),
        grid,
    )
    assert batch.valid and len(batch.commands) == 1
    assert len(batch.constants) == 5 and all(t is not state for t in batch.constants)
    assert batch.launch_grid("shard-tile8", 128) == 128


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("width", [12, 13])
def test_x_basis_installed_writer_matches_every_amplitude(width):
    from flagquantum.simulation.kernels.triton.statevector.sharding.tile import (
        launch_tile,
    )
    from flagquantum.simulation.statevector.triton.sharding import (
        launch_x_basis,
        x_basis_available,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    groups = x_basis_tiles(width)
    cache = {}
    if not x_basis_available(device, groups, cache):
        pytest.skip("requires the offline shard bundle")
    gates = _word(width, 618)
    program = x_basis_program(gates, width)
    assert program is not None
    matrices = tuple(
        _instruction_matrix(g, device=device, dtype=torch.complex64) for g in gates
    )
    expected = torch.zeros((2,) * width, dtype=torch.complex64, device=device)
    expected.flatten()[0] = 1
    for gate, matrix in zip(gates, matrices, strict=True):
        expected = _apply(expected, gate.wires, matrix)
    state = torch.empty((1, 1 << width), device=device, dtype=torch.complex64)
    factors = x_basis_factors(program, gates, matrices)
    assert launch_x_basis(state, factors, 0, cache)
    for bits, ops in hadamard_tiles(state, groups):
        launch_tile(state, bits, ops, cache)
    torch.testing.assert_close(
        state.reshape(expected.shape), expected, atol=2e-6, rtol=2e-6
    )
    assert launch_x_basis(state, factors, 1, cache)
    assert torch.count_nonzero(state).item() == 0


@pytest.mark.parametrize("width", range(24, 30))
def test_shared_phase_groups_preserve_top_bit_and_ignore_padding(width):
    from flagquantum.simulation.statevector.x_basis import (
        XBasisProgram,
        share_x_basis_phases,
    )

    def allowed(masks):
        terms = tuple((mask, 0.2) for mask in masks)
        return share_x_basis_phases(XBasisProgram((), terms), width)

    top = 1 << (width - 1)
    assert not allowed([top] * 63)
    assert allowed([top] * 64)
    for bit in range(width - 4, width - 1):
        varied = [1 << bit] + [1] * 7
        assert allowed(varied * 4 + [top] * 32)
        assert not allowed(varied * 5 + [top] * 24)
        assert not allowed(varied * 4 + [top] * 32 + [1 << bit])
        assert allowed(varied * 4 + [top] * 33)


@pytest.mark.parametrize(
    "rank,available,shared", [(0, True, True), (0, False, False), (1, True, False)]
)
def test_shared_writer_binds_matching_grid_or_falls_back(
    monkeypatch, rank, available, shared
):
    from flagquantum.simulation.statevector.triton import sharding

    state = torch.empty(4096, dtype=torch.complex64)
    factors = (torch.ones(8),) * 5
    cache = {}
    calls = []
    monkeypatch.setattr(
        sharding, "resolve_shard_kernel", lambda *args: 1 if available else None
    )
    monkeypatch.setattr(
        sharding.shard_aot, "launch", lambda *args: calls.append(args) is None
    )
    assert sharding.launch_shared_x_basis(state, factors, rank, cache)
    (call,) = calls
    assert call[0] == ("shard-x-shared" if shared else "shard-x-basis")
    assert call[2] == (8, 3, rank)
    assert call[3] == (4 if shared else 16)


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [12, 13, 14])
@pytest.mark.gpu
@pytest.mark.triton
def test_shared_writer_overwrites_every_word(width):
    from flagquantum.simulation.statevector.triton import sharding

    device = torch.device("cuda", torch.cuda.current_device())
    cache = {}
    for kind in ("shard-x-basis", "shard-x-shared"):
        if sharding.resolve_shard_kernel(device, kind, cache) is None:
            pytest.skip("requires both offline writers")
    gates = _word(width, 618)
    program = x_basis_program(gates, width)
    assert program is not None
    terms = tuple((1, 0.125) for _ in range(32)) + program.terms
    matrices = tuple(
        _instruction_matrix(g, device=device, dtype=torch.complex64) for g in gates
    )
    factors = x_basis_factors(replace(program, terms=terms), gates, matrices)
    ref = torch.full(
        (1, 1 << width), float("nan"), device=device, dtype=torch.complex64
    )
    actual = torch.full_like(ref, float("nan"))
    assert sharding.launch_x_basis(ref, factors, 0, cache)
    assert sharding.launch_shared_x_basis(actual, factors, 0, cache)
    assert torch.isfinite(ref).all()
    assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
