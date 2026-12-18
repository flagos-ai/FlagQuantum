"""Two-rank shortest paths, placement invariants and the receive kernel."""

from functools import cache
from random import Random

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.planning.residency import (
    _paired,
    _path,
    contiguous,
    partition,
)
from flagquantum.simulation.kernels.triton.statevector.sharding import aot as shard_aot

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("seed", range(24))
def test_residency_matches_exhaustive_search(seed):
    r = Random(seed)
    n = 5
    c = fq.Circuit(n)
    for w in range(n):
        c.ry(w, w * 0.25)
    for _ in range(9):
        c.cx(*r.sample(range(n), 2))
    ir = c.to_ir()
    gates = ir.instructions
    operands = [set(g.wires) for g in gates]
    deps = [
        sum(1 << j for j in range(i) if operands[j] & w) for i, w in enumerate(operands)
    ]

    @cache
    def optimum(todo, rank):
        if not todo:
            return 0
        return min(
            (rank != next_rank) + optimum(todo ^ (1 << i), next_rank)
            for i, wires in enumerate(operands)
            if todo & (1 << i) and not deps[i] & todo
            for next_rank in range(n)
            if next_rank not in wires
        )

    best = min(optimum((1 << len(gates)) - 1, w) for w in range(n))
    assert len(_path(ir)) - 1 == best
    assert partition(ir, best) is None
    out, order, plan = contiguous(*partition(ir, best + 1))
    for w in range(n):
        expected = [
            (g.name, tuple(order[x] for x in g.wires), g.params)
            for g in gates
            if w in g.wires
        ]
        assert expected == [
            (g.name, g.wires, g.params) for g in out.instructions if order[w] in g.wires
        ]
    mapping = list(range(n))
    for segment in plan.segments:
        if segment.start_instruction:
            swap = next(
                s
                for s in plan.swaps
                if s.before_instruction == segment.start_instruction
            )
            a, b = swap.local_logical_qubit, swap.sharded_logical_qubit
            assert mapping[a] == swap.local_physical_qubit
            assert mapping[b] == n - 1
            mapping[a], mapping[b] = mapping[b], mapping[a]
        assert tuple(mapping) == segment.logical_to_physical
        for g in out.instructions[segment.start_instruction : segment.stop_instruction]:
            assert all(mapping[w] < n - 1 for w in g.wires)
    assert tuple(mapping) == plan.final_logical_to_physical


def test_commuting_controls_and_invalid_runs():
    c = fq.Circuit(6)
    for _ in range(4):
        for w in range(6):
            c.rx(w, 0.2)
        for w in range(5):
            c.cx(w, 5)
    ir = c.to_ir()
    assert _paired(ir, 3) is None
    out, _, plan = contiguous(*_paired(ir, 4))
    for swap in plan.swaps:
        rotation, cx = out.instructions[
            swap.before_instruction : swap.before_instruction + 2
        ]
        assert swap.local_physical_qubit == 0
        assert rotation.wires == (swap.sharded_logical_qubit,) == cx.wires[:1]
    c.cx(1, 0)
    assert _paired(c.to_ir(), 5) is None


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("target", [0, 4, 10])
def test_receive_cx(rank, target):
    state = torch.randn((2, 2048), device="cuda:0", dtype=torch.complex64)
    incoming = torch.randn_like(state[0])
    matrix = torch.randn((2, 2), device=state.device, dtype=state.dtype)
    fn = shard_aot.function(state.device, "shard-receive-cx", {})
    if fn is None:
        pytest.skip("requires verified receive artifact")
    reference = state.clone()
    reference[1 - rank] = incoming
    reference = matrix @ reference
    reference[1] = reference[1, torch.arange(2048, device=state.device) ^ (1 << target)]
    shard_aot.receive_cx(fn, state.view(1, -1), incoming, matrix, rank, target)
    torch.testing.assert_close(state, reference)
