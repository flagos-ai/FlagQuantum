"""Check the complete state across the first simultaneous rank permutation."""

import itertools
from types import SimpleNamespace

import pytest
import torch

from flagquantum.core.ir.circuit import Instruction
from flagquantum.runtime.executors.statevector.layout import StatevectorLayoutSwap
from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
    initial_sectors,
)
from flagquantum.simulation.statevector.operations import _instruction_matrix

pytestmark = pytest.mark.unit


def _sweep(width, order, n=12):
    gates = [Instruction("ry", (i,), {"theta": (i + 1) * 0.27}) for i in range(width)]
    for i in range(width):
        gates.extend(
            [
                Instruction("cx", (i, (i + 2) % width)),
                Instruction("rz", (i,), {"theta": -0.43}),
                Instruction("rx", (i,), {"theta": 0.7}),
            ]
        )
    stop = len(gates)
    swaps = [
        StatevectorLayoutSwap(stop, a, b, a, b) for b, a in enumerate(order, n - 3)
    ]
    return SimpleNamespace(
        ir=SimpleNamespace(
            n_wires=n, instructions=tuple(gates + [Instruction("cx", (3, 4))])
        ),
        forward_only=True,
        world_size=8,
        local_world_size=4,
        dtype=torch.complex64,
        swaps_before={stop: swaps[::-1]},
        matrices=tuple(
            _instruction_matrix(g, device=torch.device("cpu"), dtype=torch.complex64)
            for g in gates
        ),
        persistent_mapping=list(range(n)),
    )


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("width", [3, 6, 9])
def test_direct_sectors_match_full_transpose(width, order):
    sweep = _sweep(width, order)
    plan = initial_sectors(sweep)
    assert plan is not None
    n = sweep.ir.n_wires
    state = torch.zeros((2,) * n, dtype=sweep.dtype)
    state.flatten()[0] = 1
    for gate, matrix in zip(
        sweep.ir.instructions[: plan.stop], sweep.matrices, strict=True
    ):
        front = tuple(range(len(gate.wires)))
        block = state.movedim(gate.wires, front)
        state = (
            (matrix @ block.reshape(len(matrix), -1))
            .view(block.shape)
            .movedim(front, gate.wires)
        )
    for b, a in enumerate(order, n - 3):
        state = state.transpose(a, b)
    expected = state.reshape(-1, 8).T
    for rank in range(8):
        sweep.rank = rank
        dest = torch.zeros_like(expected[rank], memory_format=torch.contiguous_format)
        dest[0] = int(rank == 0)
        sweep.shard_state = SimpleNamespace(amplitudes=dest[None, :])
        plan.write(sweep)
        assert sweep.local_count == sweep.index == plan.stop
        for b, a in enumerate(order, n - 3):
            assert sweep.persistent_mapping[b] == a and sweep.persistent_mapping[a] == b
        torch.testing.assert_close(dest, expected[rank], atol=1e-6, rtol=1e-6)


def test_reject_unsafe_prefix():
    sweep = _sweep(6, range(3))
    for bad in [
        Instruction("rx", (0,), {"theta": torch.tensor(0.2)}),
        Instruction("ry", (0,), {"theta": 9.0}),
        Instruction("x", (0,)),
        Instruction("cx", (0, 11)),
    ]:
        sweep.ir.instructions = (bad, *sweep.ir.instructions[1:])
        assert initial_sectors(sweep) is None
    assert initial_sectors(_sweep(13, range(3), 20)) is None
    assert initial_sectors(_sweep(6, [0, 0, 1])) is None


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_cache_miss_enters_suffix_without_exchange(monkeypatch, rank):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        graph,
        replay,
    )

    sweep = _sweep(6, [1, 2, 0])
    expected = initial_sectors(sweep)
    assert expected is not None
    sweep.auto_layout = True
    sweep.borrowed_graph = False
    sweep.index = sweep.local_count = 0
    sweep.layers = SimpleNamespace(replay=None)
    sweep.rank = rank
    dest = torch.zeros(1, 512, dtype=sweep.dtype)
    dest[0, 0] = int(rank == 0)
    sweep.shard_state = SimpleNamespace(amplitudes=dest)

    def suffix(index):
        assert index == expected.stop == sweep.local_count
        assert not sweep.swaps_before
        assert tuple(sweep.persistent_mapping) == expected.mapping
        torch.testing.assert_close(dest.view(64, -1)[:8, 0], expected.values[rank])
        return index + 1

    sweep.step = suffix
    monkeypatch.setattr(replay, "_key", lambda s: None)
    monkeypatch.setattr(graph, "try_graph", lambda s, p: False)
    replay.run_steps(sweep)
    assert sweep.index == len(sweep.ir.instructions)


def test_retain_all_checkpoints(monkeypatch):
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "all")
    assert initial_sectors(_sweep(6, range(3))) is None
