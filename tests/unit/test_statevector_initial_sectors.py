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


def _sweep(width, order, n=12, *, bits=3, prefix_length=None):
    gates = [Instruction("ry", (i,), {"theta": (i + 1) * 0.27}) for i in range(width)]
    for i in range(width):
        gates.extend(
            [
                Instruction("cx", (i, (i + 2) % width)),
                Instruction("rz", (i,), {"theta": -0.43}),
                Instruction("rx", (i,), {"theta": 0.7}),
            ]
        )
    if prefix_length is not None:
        gates = list(itertools.islice(itertools.cycle(gates), prefix_length))
    stop = len(gates)
    swaps = [
        StatevectorLayoutSwap(stop, a, b, a, b) for b, a in enumerate(order, n - bits)
    ]
    return SimpleNamespace(
        ir=SimpleNamespace(
            n_wires=n, instructions=tuple(gates + [Instruction("cx", (3, 4))])
        ),
        forward_only=True,
        world_size=1 << bits,
        local_world_size=1 << (bits - 1),
        dtype=torch.complex64,
        swaps_before={stop: swaps[::-1]},
        matrices=tuple(
            _instruction_matrix(g, device=torch.device("cpu"), dtype=torch.complex64)
            for g in gates
        ),
        persistent_mapping=list(range(n)),
    )


@pytest.mark.parametrize(
    "order", list(itertools.permutations(range(3))) + [(0, 1), (1, 0)]
)
@pytest.mark.parametrize("width", [3, 6, 9])
def test_direct_sectors_match_full_transpose(width, order):
    bits = len(order)
    sweep = _sweep(width, order, bits=bits)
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
    for b, a in enumerate(order, n - bits):
        state = state.transpose(a, b)
    expected = state.reshape(-1, sweep.world_size).T
    for rank in range(sweep.world_size):
        sweep.rank = rank
        dest = torch.zeros_like(expected[rank], memory_format=torch.contiguous_format)
        dest[0] = int(rank == 0)
        sweep.shard_state = SimpleNamespace(amplitudes=dest[None, :])
        plan.write(sweep)
        assert sweep.local_count == sweep.index == plan.stop
        for b, a in enumerate(order, n - bits):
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


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_project_dense_local_state_in_place(order):
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(9, order)
    projection = local_projection(sweep)
    assert projection is not None
    # Compare to a full transpose including all three old zero rank qubits.
    gen = torch.Generator().manual_seed(31)
    dense = torch.randn(512, dtype=sweep.dtype, generator=gen)
    state = torch.zeros(512, 8, dtype=sweep.dtype)
    state[:, 0] = dense
    full = state.view((2,) * 12)
    for b, a in enumerate(order, 9):
        full = full.transpose(a, b)
    expected = full.reshape(512, 8).T
    for rank in range(8):
        sweep.rank = rank
        data = dense.clone()
        sweep.shard_state = SimpleNamespace(amplitudes=data[None, :])
        assert not projection.submit(sweep)
        assert projection.parts == projection.consumed == 0
        assert sweep.shard_state.amplitudes.data_ptr() == data.data_ptr()
        torch.testing.assert_close(data, expected[rank], rtol=0, atol=0)
        for b, a in enumerate(order, 9):
            assert sweep.persistent_mapping[b] == a and sweep.persistent_mapping[a] == b


def test_local_projection_guard(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(13, range(3), 20)
    tail = sweep.ir.instructions[1:]
    for gate in (
        Instruction("cry", (0, 12), {"theta": 0.2}),
        Instruction("cz", (2, 5)),
    ):
        sweep.ir.instructions = (gate, *tail)
        assert local_projection(sweep) is not None
        assert initial_sectors(sweep) is None
    for gate in (
        Instruction("cry", (0, 17), {"theta": 0.2}),
        Instruction("ry", (1,), {"theta": torch.tensor(0.3)}),
        Instruction("h", (0,), {"theta": 0.2}),
        Instruction("rzz", (0, 1), {"theta": 9.0}),
        Instruction("swap", (0, 1), metadata={"tag": "custom"}),
        Instruction("x", (0,), matrix=torch.eye(2)),
        Instruction("ccx", (0, 1, 2)),
    ):
        sweep.ir.instructions = (gate, *tail)
        assert local_projection(sweep) is None
    sweep = _sweep(9, range(3))
    sweep.forward_only = False
    assert local_projection(sweep) is None
    sweep.forward_only = True
    sweep.swaps_before[3] = []
    assert local_projection(sweep) is None
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "all")
    assert local_projection(_sweep(9, range(3))) is None


@pytest.mark.parametrize("rank", [0, 1, 7])
def test_replicate_on_cache_miss(monkeypatch, rank):
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        graph,
        replay,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(13, range(3), 16)
    sweep.auto_layout = True
    sweep.borrowed_graph = False
    sweep.index = sweep.local_count = 0
    sweep.layers = SimpleNamespace(replay=None)
    sweep.rank = rank
    sweep.local_projection = local_projection(sweep)
    assert sweep.local_projection is not None
    dest = torch.zeros(1, 8192, dtype=sweep.dtype)
    dest[0, 0] = int(rank == 0)
    sweep.shard_state = SimpleNamespace(amplitudes=dest)

    def step(index):
        assert index == 0 and dest[0, 0] == 1 and torch.count_nonzero(dest) == 1
        return len(sweep.ir.instructions)

    sweep.step = step
    monkeypatch.setattr(replay, "_key", lambda s: None)
    monkeypatch.setattr(graph, "try_graph", lambda s, p: False)
    replay.run_steps(sweep)


@pytest.mark.parametrize("stop,extended", [(36, False), (512, False), (36, True)])
def test_projection_replay_matches_complete_circuit(stop, extended):
    from dataclasses import replace

    from flagquantum.core.operators.schema import OPERATOR_SCHEMAS
    from flagquantum.runtime.executors.statevector.sharding.execution import replay
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(9, [2, 0, 1], prefix_length=stop)
    gates = list(sweep.ir.instructions)
    gates[10] = Instruction("cry", (0, 5), {"theta": -1.13})
    if extended:
        # Cover every supported arity, including multi-angle gates, on
        # both the retained axes and the axes that become rank bits.
        prefix = [
            Instruction(
                schema.opcode,
                ((i % 3), 7)[: schema.arity],
                {name: 0.25 * (j + 1) for j, name in enumerate(schema.parameters)},
            )
            for i, schema in enumerate(OPERATOR_SCHEMAS.values())
            if schema.unitary and schema.arity in (1, 2)
        ]
        gates[:0] = prefix
        stop += len(prefix)

        sweep.swaps_before = {
            stop: [
                replace(s, before_instruction=stop)
                for s in next(iter(sweep.swaps_before.values()))
            ]
        }
    gates[stop] = Instruction("cx", (9, 11))
    sweep.ir.instructions = tuple(gates)
    sweep.local_projection = local_projection(sweep)
    assert sweep.local_projection is not None and initial_sectors(sweep) is None
    matrices = [
        _instruction_matrix(g, device=torch.device("cpu"), dtype=sweep.dtype)
        for g in gates
    ]

    def apply(state, index, axes):
        matrix = matrices[index]
        front = tuple(range(len(axes)))
        block = state.movedim(axes, front)
        return (
            (matrix @ block.reshape(len(matrix), -1))
            .view(block.shape)
            .movedim(front, axes)
        )

    reference = torch.zeros((2,) * 12, dtype=sweep.dtype)
    reference.flatten()[0] = 1
    for i, g in enumerate(gates):
        reference = apply(reference, i, g.wires)
    for swap in sweep.swaps_before[stop]:
        reference = reference.transpose(
            swap.local_physical_qubit, swap.sharded_physical_qubit
        )

    def step(index):
        axes = tuple(sweep.persistent_mapping[w] for w in gates[index].wires)
        data = sweep.shard_state.amplitudes
        data.copy_(apply(data.view((2,) * 9), index, axes).reshape_as(data))
        return index + 1

    plan = replay.Replay(key=(), exchanges={stop: sweep.local_projection})
    sweep.step = sweep.after_swap = step
    for rank in range(8):
        sweep.rank = rank
        sweep.index = 0
        sweep.persistent_mapping = list(range(12))
        sweep.shard_state = SimpleNamespace(
            amplitudes=torch.zeros(1, 512, dtype=sweep.dtype)
        )
        replay._execute(sweep, plan, stream=0)
        assert sweep.index == len(gates)
        torch.testing.assert_close(
            sweep.shard_state.amplitudes.flatten(),
            reference.reshape(-1, 8)[:, rank],
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    "bits,pairs",
    [
        (2, [(0, 9)]),
        (2, [(8, 10)]),
        (2, [(1, 10), (8, 9)]),
        (2, [(0, 9), (4, 10)]),
        (3, [(0, 9)]),
        (3, [(8, 11)]),
        (3, [(3, 10)]),
        (3, [(1, 11), (8, 9)]),
        (3, [(0, 9), (4, 10), (6, 11)]),
        (3, [(7, 10), (0, 11), (2, 9)]),
        (3, [(3, 9), (1, 10), (2, 11)]),
    ],
)
@pytest.mark.parametrize("stop", [36, 512])
def test_first_projection_matches_dense_permutation_with_a_later_swap(
    pairs, bits, stop
):
    from flagquantum.runtime.executors.statevector.forward_sweep import (
        _ShardedForwardSweep,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.graph import (
        _projection_only,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(9, range(bits), n=9 + bits, bits=bits, prefix_length=stop)
    sweep.ir.instructions += (Instruction("cx", (4, 5)),)
    # Put the later boundary first in the dictionary.
    later = StatevectorLayoutSwap(stop + 1, 5, 9, 5, 9)
    sweep.swaps_before = {
        stop + 1: [later],
        stop: [StatevectorLayoutSwap(stop, a, b, a, b) for a, b in pairs],
    }
    projection = local_projection(sweep)
    assert projection is not None and projection.stop == stop
    sweep.local_projection = projection
    assert not _projection_only(sweep)
    assert initial_sectors(sweep) is None
    source = torch.randn(
        512, dtype=sweep.dtype, generator=torch.Generator().manual_seed(17)
    )
    dense = torch.zeros(512, sweep.world_size, dtype=sweep.dtype)
    dense[:, 0] = source
    expected = dense.view((2,) * (9 + bits))
    for a, b in pairs:
        expected = expected.transpose(a, b)
    for rank in range(sweep.world_size):
        sweep.rank = rank
        data = source.clone()
        sweep.shard_state = SimpleNamespace(amplitudes=data[None, :])
        assert _ShardedForwardSweep._apply_swaps(sweep, stop) == 0
        assert sweep.last_exchange is projection
        assert sweep.shard_state.amplitudes.data_ptr() == data.data_ptr()
        torch.testing.assert_close(
            data, expected.reshape(-1, sweep.world_size)[:, rank], rtol=0, atol=0
        )
        for a, b in pairs:
            assert sweep.persistent_mapping[a] == b and sweep.persistent_mapping[b] == a


@pytest.mark.parametrize(
    "pairs", [[(0, 9), (0, 10)], [(0, 10), (1, 10)], [(0, 8)], [(9, 10)], [(2, 12)], []]
)
def test_projection_rejects_invalid_first_boundary(pairs):
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(9, range(3))
    (stop,) = sweep.swaps_before
    sweep.swaps_before[stop] = [
        StatevectorLayoutSwap(stop, a, b, a, b) for a, b in pairs
    ]
    assert local_projection(sweep) is None


def test_projection_dispatches_later_exchange(monkeypatch):
    from flagquantum.runtime.executors.statevector.forward_sweep import (
        _ShardedForwardSweep,
    )
    from flagquantum.runtime.executors.statevector.sharding.communication import (
        exchange,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(9, range(3))
    (stop,) = sweep.swaps_before
    sweep.ir.instructions += (Instruction("cx", (4, 5)),)
    later = StatevectorLayoutSwap(stop + 1, 4, 2, 4, 11)
    sweep.swaps_before[stop + 1] = [later]
    sweep.local_projection = local_projection(sweep)
    assert sweep.local_projection is not None
    sweep.rank = 0
    sweep.local_compilation = False
    sweep.shard_state = SimpleNamespace(
        amplitudes=torch.zeros(1, 512, dtype=sweep.dtype)
    )
    sweep.matrices += (torch.eye(4), torch.eye(4))
    sweep.persistent_plan = object()
    calls = []

    def bind(bound, swap, decision):
        assert bound is sweep and swap is later
        return SimpleNamespace(
            consumed=1, submit=lambda s: calls.append(tuple(s.persistent_mapping))
        )

    monkeypatch.setattr(exchange, "bind", bind)
    assert _ShardedForwardSweep._apply_swaps(sweep, stop) == 0
    assert not calls
    assert _ShardedForwardSweep._apply_swaps(sweep, stop + 1) == 1
    assert calls == [sweep.local_projection.mapping]


def _random_program(n, depth, seed=618):
    import random

    import flagquantum as fq

    rng = random.Random(seed)
    circuit = fq.Circuit(n, device="cpu", dtype=torch.complex64)
    for q in range(n):
        circuit.ry(q, rng.uniform(-2, 2))
    for _ in range(depth):
        order = list(range(n))
        rng.shuffle(order)
        for i in range(0, n - 1, 2):
            target, control = order[i : i + 2]
            circuit.gate("cry", (control, target), theta=rng.random())
            circuit.cz(control, target).rx(target, rng.random())
    return circuit.to_ir()


def test_projected_placement_tracks_checkpoint_and_gate_eligibility(monkeypatch):
    from dataclasses import replace

    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _placement_key,
        multi_layout,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    ir = _random_program(30, 7)

    def key(theta):
        first = replace(ir.instructions[0], params={"theta": theta})
        program = replace(ir, instructions=(first, *ir.instructions[1:]))
        return _placement_key(program, 3, local_world_size=4)

    def boundaries():
        _, _, plan = multi_layout(ir, 8, merge=True, local_world_size=4)
        return {s.before_instruction for s in plan.swaps}

    default = key(0.25)
    assert default is not None and default == key(-8.0)
    assert default != key(8.1)
    chosen = boundaries()
    assert len(chosen) == 1
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "all")
    assert key(0.25) != default
    assert len(boundaries()) > 1
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS")
    assert boundaries() == chosen
    monkeypatch.setenv("FQ_STATEVECTOR_RANK_COSTS", "[[28,180],[28,180],[28,45]]")
    assert key(0.25) is None
    assert len(boundaries()) > 1


@pytest.mark.parametrize("depth, expected", [(7, 0), (14, 1)])
def test_rank_traffic_excludes_only_the_projected_change(monkeypatch, depth, expected):
    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        boundary_transport,
        link_times,
        place,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.cost import (
        ShardCost,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        multi_layout,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    model = ShardCost.for_topology(23, world_size=8, local_world_size=4)
    links = link_times(model, 3)
    candidate = multi_layout(
        _random_program(26, depth), 8, merge=True, local_world_size=4
    )
    key, (_, _, plan) = place(candidate, model, links)
    groups = [
        tuple(group)
        for _, group in itertools.groupby(plan.swaps, lambda s: s.before_instruction)
    ]
    assert len(groups) == 1 + expected
    transfers = [boundary_transport(model, 3, g, links=links) for g in groups[1:]]
    assert key[0] == sum(t.inter_node_bytes for t in transfers) == expected * (1 << 25)
    assert key[3] == sum(t.sent_bytes for t in transfers)
    assert key[1] > sum(t.cost for t in transfers)


@pytest.mark.parametrize("order", [(0, 1), (1, 0), (4, 7)])
def test_four_rank_projection_matches_dense_state(order):
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(9, order, n=11, bits=2)
    projection = local_projection(sweep)
    assert projection is not None
    source = torch.randn(
        512, dtype=sweep.dtype, generator=torch.Generator().manual_seed(45)
    )
    dense = torch.zeros(512, 4, dtype=sweep.dtype)
    dense[:, 0] = source
    expected = dense.view((2,) * 11)
    for b, a in enumerate(order, 9):
        expected = expected.transpose(a, b)
    for rank in range(4):
        sweep.rank = rank
        data = source.clone()
        sweep.shard_state = SimpleNamespace(amplitudes=data[None, :])
        projection.submit(sweep)
        torch.testing.assert_close(
            data, expected.reshape(-1, 4)[:, rank], rtol=0, atol=0
        )
    sweep.local_world_size = 4
    assert local_projection(sweep) is None
    assert initial_sectors(sweep) is None


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("stop", [256, 257, 512, 513])
def test_two_host_projection_cost_and_dense_initialization_limits(bits, stop):
    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        _projection_cost,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.cost import (
        ShardCost,
    )

    sweep = _sweep(3, range(bits), n=9 + bits, bits=bits, prefix_length=stop)
    swaps = sweep.swaps_before[stop]
    model = ShardCost.for_topology(
        9, world_size=sweep.world_size, local_world_size=sweep.local_world_size
    )
    assert (_projection_cost(sweep.ir, swaps, model) is not None) == (stop <= 512)
    assert (local_projection(sweep) is not None) == (stop <= 512)
    assert (initial_sectors(sweep) is not None) == (stop <= 256)


@pytest.mark.parametrize("bits", [1, 2, 3])
@pytest.mark.parametrize("stop", [1, 256, 257, 512, 513])
def test_single_host_projection_requires_full_leading_boundary(bits, stop, monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    n = 23 + bits
    sweep = _sweep(4, reversed(range(bits)), n, bits=bits)
    sweep.backend = "nccl"
    sweep.local_world_size = sweep.world_size
    gates = (Instruction("ry", (0,), {"theta": 0.25}),) * stop
    sweep.ir.instructions = gates + (Instruction("cx", (0, 1)),)
    swaps = [
        StatevectorLayoutSwap(stop, i, n - 1 - i, i, n - 1 - i) for i in range(bits)
    ]
    sweep.swaps_before = {stop: swaps}
    projection = local_projection(sweep)
    assert (projection is not None) == (stop <= 512)
    assert initial_sectors(sweep) is None
    if projection is None:
        return
    assert projection.only_boundary and projection.leading
    sweep.swaps_before[stop + 1] = swaps
    assert not local_projection(sweep).only_boundary
    del sweep.swaps_before[stop + 1]
    sweep.backend = "gloo"
    assert local_projection(sweep) is None
    sweep.backend = "nccl"
    sweep.swaps_before[stop] = swaps[:-1]
    assert local_projection(sweep) is None
    sweep.swaps_before[stop] = [
        *swaps[:-1],
        StatevectorLayoutSwap(stop, bits, 23, bits, 23),
    ]
    assert local_projection(sweep) is None
    sweep.swaps_before[stop] = swaps
    sweep.ir.instructions = (Instruction("cx", (23, 0)), *sweep.ir.instructions[1:])
    assert local_projection(sweep) is None
    sweep.ir.instructions = gates + (Instruction("cx", (0, 1)),)
    sweep.local_world_size //= 2
    assert (local_projection(sweep) is not None) == (bits > 1 and stop <= 512)
    sweep.local_world_size = sweep.world_size
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "all")
    assert local_projection(sweep) is None


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("projected", [True, False])
def test_initial_x_basis_uses_common_source_only_for_projection(
    monkeypatch, world, projected
):
    from flagquantum.runtime.executors.statevector.sharding.planning import partition
    from flagquantum.simulation.statevector import x_basis
    from flagquantum.simulation.statevector.triton import sharding

    rank = world - 1
    sweep = _sweep(4, range(2), 26, bits=2)
    sweep.rank = rank
    sweep.local_world_size = sweep.world_size = world
    sweep.auto_layout = True
    sweep.partition_width = 8
    sweep.local_projection = object() if projected else None
    state = torch.empty(1 << 24, device="meta", dtype=sweep.dtype)
    sweep.shard_state = SimpleNamespace(amplitudes=state)
    sweep.shard_functions = {}
    sweep._local_1q = object()
    sweep.kernel_dispatch_evidence = SimpleNamespace(record=lambda decision: None)
    calls = []
    monkeypatch.setenv("FQ_STATEVECTOR_PLAN_FUSION", "1")
    monkeypatch.setattr(partition, "replace", lambda decision, **kwargs: decision)
    monkeypatch.setattr(sharding, "x_basis_available", lambda *args: True)
    monkeypatch.setattr(
        sharding,
        "launch_x_basis",
        lambda state, factors, source, cache: calls.append(source) is None,
    )
    monkeypatch.setattr(
        x_basis, "x_basis_program", lambda *args: SimpleNamespace(terms=())
    )
    monkeypatch.setattr(x_basis, "x_basis_factors", lambda *args: ())
    monkeypatch.setattr(x_basis, "hadamard_tiles", lambda *args: [((0,), ())])
    plan = partition.Partition(1, (partition.Tile((0,), ()),) * 9)
    token = sharding.recording.set(sharding.Batch(zero_start=True))
    try:
        result = partition._initial_x_basis(sweep, plan)
    finally:
        sharding.recording.reset(token)
    if projected:
        assert calls == [0] and result == (partition.Tile((0,), ()),)
    elif world in (2, 4):
        assert calls == [rank] and result == ()
    else:
        assert not calls and result is None


@pytest.mark.parametrize("rank", [0, 1])
def test_two_rank_projection_replay_without_collective_slots(rank):
    from flagquantum.runtime.executors.statevector.forward_sweep import (
        _ShardedForwardSweep,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution import replay
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(4, [0], n=24, bits=1)
    sweep.backend = "nccl"
    sweep.rank = rank
    sweep.local_world_size = 2
    sweep.layout_slots = None
    sweep.local_projection = local_projection(sweep)
    assert sweep.local_projection and sweep.local_projection.only_boundary
    sweep.kernel_dispatch_evidence = SimpleNamespace(decisions={})
    sweep._apply_swaps = _ShardedForwardSweep._apply_swaps.__get__(sweep)
    stop = sweep.local_projection.stop
    source = torch.arange(16, dtype=torch.float32).to(sweep.dtype)
    expected = torch.zeros_like(source)
    expected[:8] = source.chunk(2)[rank]

    def step(index):
        assert index == 0
        data = sweep.shard_state.amplitudes
        assert data[0, 0] == 1 and torch.count_nonzero(data) == 1
        data[0].copy_(source)
        return stop

    def after_swap(index):
        assert index == stop
        assert sweep.persistent_mapping[0] == 23
        return stop + 1

    sweep.step = step
    sweep.after_swap = after_swap
    plan = replay.Replay(key=())
    for record in (True, False):
        sweep.index = sweep.local_count = 0
        sweep.persistent_mapping = list(range(24))
        sweep.shard_state = SimpleNamespace(amplitudes=torch.zeros_like(source)[None])
        if record:
            replay._record(sweep, plan)
            assert plan.exchanges == {stop: sweep.local_projection}
        else:
            replay._execute(sweep, plan, stream=0)
        torch.testing.assert_close(sweep.shard_state.amplitudes[0], expected)


def test_two_host_four_rank_default_admits_literal_layout(monkeypatch):
    from flagquantum.runtime.executors.statevector import forward_sweep as fs

    monkeypatch.setattr(fs, "_collective_backend", lambda group: "nccl")
    monkeypatch.setattr(fs, "_collective_world_size", lambda group: 4)
    monkeypatch.setattr(fs, "_collective_rank", lambda group: 0)
    monkeypatch.setattr(
        fs._ShardedForwardSweep, "_initialize_execution", lambda self, full: None
    )
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    ir = _random_program(28, 7)

    def automatic(**kwargs):
        return fs._ShardedForwardSweep(
            ir, device="cuda:0", local_world_size=2, infer_literals=True, **kwargs
        ).auto_layout

    assert automatic()
    assert not automatic(persistent_wire_layout=False)
    assert not automatic(fuse_cross_shard_gates=False)
    assert not automatic(dtype=torch.complex128)
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "all")
    assert not automatic()


# CZ and RZZ operands and CRY controls may move within a run.
# Each target still separates its preceding and following runs.
def _ordered_runs(gates, qubit):
    runs = [[]]
    for name, qubits, params in gates:
        entry = (name, qubits, tuple(sorted(params.items())))
        if name in ("cz", "rzz") or (name == "cry" and qubits[0] == qubit):
            runs[-1].append(entry)
        else:
            runs.extend([[entry], []])
    return [sorted(run) for run in runs]


@pytest.mark.parametrize(
    "n, depth, seed, crossings, bits",
    [
        (27, 18, 618, 1, 3),
        (28, 24, 618, 1, 3),
        (26, 28, 47, 2, 3),
        (28, 40, 618, 3, 3),
        (28, 26, 29, 2, 3),
        (26, 32, 157, 2, 3),
        (28, 28, 71, 2, 2),
        (28, 36, 29, 3, 2),
        (26, 50, 157, 4, 2),
        (26, 50, 777, 4, 3),
        (28, 50, 618, 4, 3),
        (28, 46, 618, 3, 3),
        (30, 46, 47, 3, 2),
        (30, 46, 29, 4, 3),
    ],
)
@pytest.mark.parametrize("strict", [True, False])
def test_host_residency_reduces_crossings_and_preserves_dependencies(
    monkeypatch, n, depth, seed, crossings, bits, strict
):
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _dependencies,
        _host_routes,
        multi_layout,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    # Exercise the strict search independently of the commuting fallback.
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    if strict:
        monkeypatch.setattr(multirank._Dependencies, "commuting", None)
    tightened = not strict and (n, depth, seed, bits) == (30, 46, 29, 3)
    if tightened:
        crossings = 3
    monkeypatch.setattr(multirank, "_placements", SimpleNamespace())
    original = _random_program(n, depth, seed)
    world = 1 << bits
    graph = _dependencies(original, bits, cross_node=True)
    assert not list(_host_routes(graph, 1, crossings=6))
    if crossings > 1:
        assert not list(_host_routes(graph, 8 * bits, crossings=2))
        assert 1 <= len(list(_host_routes(graph, 10 * bits, crossings=6))) <= 8
    for _ in range(2):
        program, order, plan = multi_layout(
            original, world, merge=True, local_world_size=world // 2
        )
        groups = {
            i: list(g)
            for i, g in itertools.groupby(plan.swaps, lambda s: s.before_instruction)
        }
        sweep = SimpleNamespace(
            ir=program,
            world_size=world,
            local_world_size=world // 2,
            forward_only=True,
            dtype=torch.complex64,
            swaps_before=groups,
        )
        projection = local_projection(sweep)
        assert projection is not None
        assert (
            sum(
                s.sharded_physical_qubit == n - bits
                for s in plan.swaps
                if s.before_instruction != projection.stop
            )
            == crossings
        )
        _check_wire_order(original, program, order, commuting=tightened)


def _check_wire_order(original, program, order, *, commuting):
    for q in range(original.n_wires):
        expected = [
            (g.name, tuple(order[w] for w in g.wires), g.params)
            for g in original.instructions
            if q in g.wires
        ]
        actual = [
            (g.name, g.wires, g.params)
            for g in program.instructions
            if order[q] in g.wires
        ]
        if commuting:
            assert _ordered_runs(actual, order[q]) == _ordered_runs(expected, order[q])
        else:
            assert actual == expected


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("n,depth,expected", [(26, 88, 7), (26, 96, 8), (28, 80, 6)])
def test_long_host_residency_preserves_local_progress(
    monkeypatch, bits, n, depth, expected
):
    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        link_times,
        place,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    monkeypatch.setattr(multirank, "_placements", SimpleNamespace())
    ir = _random_program(n, depth)
    world = 1 << bits
    model = multirank.ShardCost.for_topology(
        n - bits, world_size=world, local_world_size=world // 2
    )

    def plan():
        return multirank.multi_layout(
            ir, world, merge=True, local_world_size=world // 2
        )

    candidate = plan()
    key, (program, order, layout) = place(candidate, model, link_times(model, bits))
    assert key[0] == expected * (model.shard_bytes // 2)
    changes = {s.before_instruction for s in layout.swaps}
    # Several local changes can share a single host placement. The
    # previous twelve-boundary cap discarded these complete schedules.
    assert 12 < len(changes) <= multirank._MAX_HOST_STEPS
    assert len(layout.swaps) <= len(
        multirank.plan_persistent_statevector_layout(ir, world_size=world).swaps
    )
    assert plan() == candidate
    _check_wire_order(ir, program, order, commuting=True)


@pytest.mark.parametrize("bits", [2, 3])
def test_projected_ring_removes_last_host_exchange(monkeypatch, bits):
    import random

    import flagquantum as fq
    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        link_times,
        place,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    n = 14
    world = 1 << bits
    rng = random.Random(2)
    circuit = fq.Circuit(n, dtype=torch.complex64, device="cpu")
    for q in range(n):
        circuit.h(q)
    for _ in range(3):
        ring = list(range(n))
        rng.shuffle(ring)
        for i, q in enumerate(ring):
            circuit.rzz(q, ring[i - 1], 0.7)
        for q in range(n):
            circuit.rx(q, 0.3)
    ir = circuit.to_ir()
    model = multirank.ShardCost.for_topology(
        n - bits, world_size=world, local_world_size=world // 2
    )

    def plan():
        monkeypatch.setattr(multirank, "_placements", SimpleNamespace())
        candidate = multirank.multi_layout(
            ir, world, merge=True, local_world_size=world // 2
        )
        return place(candidate, model, link_times(model, bits))

    with monkeypatch.context() as patch:
        patch.setattr(multirank, "_host_candidates", lambda *args: ())
        assert plan()[0][0] == model.shard_bytes // 2
    key, (program, order, layout) = plan()
    assert key[0] == 0 and key[3] > 0
    groups = {
        i: list(g)
        for i, g in itertools.groupby(layout.swaps, lambda s: s.before_instruction)
    }
    sweep = SimpleNamespace(
        ir=program,
        world_size=world,
        local_world_size=world // 2,
        forward_only=True,
        dtype=torch.complex64,
        swaps_before=groups,
    )
    projection = local_projection(sweep)
    assert projection is not None and not projection.only_boundary
    # Only the two diagonal edges incident to a wire may commute between mixers.
    _check_wire_order(ir, program, order, commuting=True)


@pytest.mark.parametrize("bits", [2, 3])
def test_host_floor_skips_only_losing_routes(monkeypatch, bits):
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    ir = _random_program(30, 46, 47)
    schedule = multirank._scheduled
    remap = multirank._remap
    scheduled = []
    remapped = []

    def count_schedule(*args):
        scheduled.append(1)
        return schedule(*args)

    def count_remap(*args):
        remapped.append(1)
        return remap(*args)

    def plan():
        monkeypatch.setattr(multirank, "_placements", SimpleNamespace())
        return multirank.multi_layout(
            ir, 1 << bits, merge=True, local_world_size=1 << (bits - 1)
        )

    monkeypatch.setattr(multirank, "_scheduled", count_schedule)
    monkeypatch.setattr(multirank, "_remap", count_remap)
    result = plan()
    pruned = len(scheduled)
    scheduled.clear()
    remapped.clear()
    monkeypatch.setattr(multirank, "_host_floor", lambda *args: 0)
    assert plan() == result
    assert pruned < len(scheduled)
    # Only the baseline and a winning alternative need physical gates.
    assert len(remapped) <= 2


def test_host_seed_mask_matches_per_wire_blockers() -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _dependencies,
        _last_blockers,
    )

    graph = _dependencies(_random_program(26, 50, 777), 3, cross_node=True)
    last = _last_blockers(graph.blocking_uses)
    assert last
    for cone in graph.cones:
        assert (cone & last == last) == all(cone & uses for uses in graph.blocking_uses)
    # A final two-target gate can be the last blocker of both wires.
    assert _last_blockers([0b101, 0b110, 0b010]) == 0b110
    # A wire with only controls or diagonals is always available.
    assert _last_blockers([0b101, 0, 0b010]) == 0


@pytest.mark.parametrize("depth", [0, 32])
def test_host_crossing_masks_match_unpruned_suffixes(depth) -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _can_reduce_crossings,
        _dependencies,
    )

    # At depth zero all 18 independent rotations block the first step.
    # Their cones are incomparable, beyond the old 16-entry frontier.
    graph = _dependencies(_random_program(18, depth), 2, cross_node=True)
    full = (1 << len(graph.cones)) - 1
    roots = [graph.blocked(w, full) for w in range(18)]
    for initial in ({full}, {roots[0] | roots[1]}, set(roots)):
        tails = initial
        for steps in range(1, 7):
            tails = {graph.blocked(w, tail) for tail in tails for w in range(18)}
            assert _can_reduce_crossings(graph, initial, steps) == (0 in tails)
    assert not _can_reduce_crossings(graph, set(), 2)
    assert not _can_reduce_crossings(graph, {full}, 0)


def test_host_search_rejects_unreachable_crossing_budget() -> None:
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _dependencies,
        _host_routes,
    )

    graph = _dependencies(_random_program(26, 50, 777), 3, cross_node=True)
    assert not list(_host_routes(graph, 30, crossings=4))
    assert list(_host_routes(graph, 30, crossings=5))


@pytest.mark.parametrize("depth,expected", [(40, False), (46, True)])
def test_host_lookahead_is_a_fallback(monkeypatch, depth, expected):
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    monkeypatch.setattr(multirank, "_placements", SimpleNamespace())
    original = multirank._host_routes
    calls = []

    def track(*args, **kwargs):
        calls.append((kwargs.get("lookahead", False), kwargs["crossings"]))
        yield from original(*args, **kwargs)

    monkeypatch.setattr(multirank, "_host_routes", track)
    multirank.multi_layout(
        _random_program(28, depth, 618), 8, merge=True, local_world_size=4
    )
    assert calls == (
        [(False, 4), (True, 4), (True, 3)] if expected else [(False, 4), (True, 3)]
    )


def test_search_remaps_follow_source_index_and_destination():
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        _emit,
        _State,
    )

    ir = _random_program(6, 1)
    original = ir.instructions
    # Emit the second rotation before the first. The two have different angles.
    mask = (1 << len(original)) - 1
    path = [_State((), mask ^ 2), _State((), 0)]

    def emit(order):
        return _emit(ir, path, (order, None))[0].instructions

    order = (1, 0, 2, 3, 4, 5)
    first = emit(order)
    second = emit((1, 0, 3, 2, 4, 5))
    assert first[0] is second[0]
    assert first[1] is second[1]
    assert first[2] is not second[2]
    assert second[0].params == original[1].params
    assert second[1].params == original[0].params
    assert second[0].wires == (0,)
    assert second[1].wires == (1,)
    assert second[2].wires == (3,)
    restored = emit(tuple(range(6)))
    assert restored == (original[1], original[0], *original[2:])
    assert first == _emit(ir, path, (order, None))[0].instructions


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("depth", [2, 12, 32])
def test_grouped_search_skips_only_equivalent_budgets(bits, depth):
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    ir = _random_program(16, depth)
    graph = multirank._dependencies(ir, bits, cross_node=True)
    limit = 8 * bits
    budget = bits
    visited = 0
    while budget <= limit:
        route, following = multirank._grouped_search(graph, budget)
        stop = limit + 1 if following is None else min(following, limit + 1)
        assert budget < stop
        for skipped in range(budget + 1, stop):
            assert multirank._grouped_search(graph, skipped)[0] == route
        budget = stop
        visited += 1
    assert visited < limit - bits + 1


def test_host_cone_summary_matches_per_qubit_blockers():
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    ir = _random_program(16, 18)
    strict = multirank._dependencies(ir, 3, cross_node=True)
    relaxed = strict.commuting
    assert relaxed is not None
    for graph in (strict, relaxed):
        last = graph.last_blockers
        for cone in graph.cones:
            assert bool(last and cone & last == last) == all(
                cone & uses for uses in graph.blocking_uses
            )
        masks = graph.crossing_masks
        assert masks and masks[0] == last
        assert graph.crossing_masks is masks
        assert multirank._can_reduce_crossings(graph, {0}, 0)
    assert strict.crossing_masks is not relaxed.crossing_masks


@pytest.mark.parametrize("world", [4, 8])
def test_cached_host_schedule_keeps_rank_slots_and_rebinds_angles(monkeypatch, world):
    from dataclasses import replace

    from flagquantum.runtime.executors.statevector.sharding.communication import (
        topology,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning import multirank

    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_FUSION_CUTS", "1")
    monkeypatch.setattr(multirank, "_placements", SimpleNamespace())
    ir = _random_program(26, 20)
    gate = replace(ir.instructions[0], params={"theta": 0.123})
    updated = replace(ir, instructions=(gate, *ir.instructions[1:]))

    def plan(program):
        return multirank.multi_layout(
            program, world, merge=True, local_world_size=world // 2
        )

    expected = plan(updated)
    monkeypatch.setattr(multirank, "_placements", SimpleNamespace())
    original = plan(ir)
    assert original[0].instructions != expected[0].instructions
    monkeypatch.setattr(
        topology, "rank_placement", lambda *a, **kw: pytest.fail("repeated placement")
    )
    assert plan(updated) == expected


@pytest.mark.parametrize(
    "axes, accepted",
    [((15, 2, 1), True), ((1, 23, 2), True), ((1, 2, 24), False), ((0, 1, 7), False)],
)
def test_single_host_displaced_prefix(axes, accepted):
    from flagquantum.runtime.executors.statevector.sharding.execution.prefix import (
        local_projection,
    )

    sweep = _sweep(4, axes, n=32)
    sweep.backend = "nccl"
    sweep.local_world_size = sweep.world_size
    gate = Instruction("rx", (0,), {"theta": 0.3})
    sweep.ir.instructions = (gate,) * 2049
    assert local_projection(sweep) is None
    sweep.swaps_before[1024] = sweep.swaps_before[min(sweep.swaps_before)]
    assert (local_projection(sweep) is not None) == accepted
    sweep.ir.instructions = (gate,) * 2048
    assert local_projection(sweep) is None
