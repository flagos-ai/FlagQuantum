"""Compare dependency schedules with the original ordered gate stream."""

from random import Random
from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
    _compile,
    _compose,
    _factors,
    schedule,
)

pytestmark = pytest.mark.unit


def test_ready_factors_cross_unrelated_instructions():
    bits = ((0, 1), (1, 2), (3, 4), (5, 6), (0, 7))
    order = schedule(bits, 8)
    assert order[0] == (0, 2, 3)
    assert set(order[1]) == {1, 4}


def _apply(state, matrix, bits):
    axes = tuple(7 - b for b in bits)
    axes += tuple(i for i in range(8) if i not in axes)
    x = state.permute(axes).reshape(1 << len(bits), -1)
    return (matrix @ x).reshape([2] * 8).permute(tuple(axes.index(i) for i in range(8)))


@pytest.mark.parametrize("width", [4, 8])
@pytest.mark.parametrize("seed", range(5))
def test_interleaved_factor_products_preserve_state(width, seed):
    rng = Random(seed)
    gen = torch.Generator().manual_seed(seed)
    word = tuple(tuple(rng.sample(range(8), rng.choice([1, 1, 2]))) for _ in range(52))

    def matrix(size):
        return torch.randn((size, size), generator=gen, dtype=torch.complex128) / (
            size**0.5
        )

    matrices = tuple(matrix(1 << len(w)) for w in word)
    state = torch.randn([2] * 8, generator=gen, dtype=torch.complex128)
    expected = state
    for m, w in zip(matrices, word, strict=True):
        expected = _apply(expected, m, w)
    bits, groups = _factors(word)
    assert sorted(i for group in groups for i in group) == list(range(len(word)))
    for batch in schedule(tuple(bits), width):
        wires = [b for i in batch for b in bits[i]]
        assert len(wires) == len(set(wires)) <= width
        for i in batch:
            m = _compose(
                bits[i], groups[i], word, matrices, torch.eye(2, dtype=state.dtype)
            )
            state = _apply(state, m, bits[i])
    torch.testing.assert_close(state, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("reason", ["swap", "rank", "unsupported"])
def test_partition_stops_at_barrier(reason):
    c = fq.Circuit(9)
    for i in range(8):
        c.ry(i, 0.5)
    c.cx(0, 1).cx(2, 3).cx(4, 5).cx(6, 7)
    if reason == "unsupported":
        c.cz(0, 1)
    else:
        c.h(8 if reason == "rank" else 0)
    ir = c.to_ir()
    sweep = SimpleNamespace(
        ir=ir,
        plan=SimpleNamespace(sharded_qubits=(8,)),
        persistent_mapping=list(range(9)),
        swaps_before={12: []} if reason == "swap" else {},
        partition_width=8,
        matrices=tuple(
            torch.eye(1 << len(i.wires), dtype=torch.complex64) for i in ir.instructions
        ),
    )
    plan = _compile(sweep, 0)
    assert plan.stop == 12 and len(plan.tiles) == 1 and len(plan.tiles[0].bits) == 8


def test_two_bridges_preserve_control_order():
    from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
        _tile,
    )

    generator = torch.Generator().manual_seed(71)
    matrices = [
        torch.randn(4, 4, dtype=torch.complex128, generator=generator) for _ in range(6)
    ]
    bits = [(1, 0), (2, 3), (5, 4), (7, 6), (1, 2), (6, 5)]
    # Three low address bits trigger the coalescing guard. Moving the
    # same dependency graph up one position makes the bridge eligible.
    assert len(schedule(tuple(bits), 8, bridges=True)) == 2
    order = schedule(tuple((a + 1, b + 1) for a, b in bits), 8, bridges=True)
    assert len(order) == 1
    tile = _tile(order[0], bits, matrices)
    state = torch.randn([2] * 8, dtype=torch.complex128, generator=generator)
    expected = state
    for m, b in zip(matrices, bits, strict=True):
        expected = _apply(expected, m, b)
    for m, i in zip(tile.matrices, (0, 2, 4, 6, 1, 5), strict=True):
        state = _apply(state, m, tile.bits[i : i + 2])
    torch.testing.assert_close(state, expected)
