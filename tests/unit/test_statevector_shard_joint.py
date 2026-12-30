"""Verify joint destination routing and NCCL scheduling without GPUs."""

from itertools import product
from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.statevector.layout import StatevectorLayoutSwap
from flagquantum.runtime.executors.statevector.sharding.communication import (
    joint as shard_joint,
)
from flagquantum.runtime.executors.statevector.sharding.communication.exchange import (
    Exchange,
)
from flagquantum.runtime.executors.statevector.sharding.communication.joint import (
    bind_joint,
)

pytestmark = pytest.mark.unit


def _sweep(rank):
    state = torch.arange(64 * rank, 64 * (rank + 1)).view(1, -1).to(torch.complex64)
    return SimpleNamespace(
        rank=rank,
        ir=SimpleNamespace(n_wires=9),
        plan=SimpleNamespace(rank_address_bits=3),
        persistent_mapping=list(range(9)),
        shard_state=SimpleNamespace(amplitudes=state),
        process_group=None,
        communication_count=0,
        communication_bytes=0,
        peak_scratch=0,
        layout_slots=None,
        layout_send_buffer=torch.empty_like(state[:, :32]),
        layout_receive_buffer=torch.empty_like(state[:, :32]),
    )


@pytest.mark.parametrize(
    "local,remote",
    [
        ((0, 1), (8, 6)),
        ((4, 1), (6, 7)),
        ((0, 5), (7, 8)),
        ((2, 3, 5), (8, 7, 6)),
        ((1, 0, 2), (7, 6, 8)),
    ],
)
@pytest.mark.parametrize("staged", [None, "fallback", "packed"])
def test_sectors(local, remote, monkeypatch, staged):
    from flagquantum.runtime.executors.statevector.models import StatevectorShardState

    if staged == "packed":
        from flagquantum.simulation.statevector.triton import sharding

        def move(state, staging, *, count, patterns, positions, pack, cache):
            indices = torch.arange(state.numel())
            for j, slot in enumerate(staging.view(count, -1)):
                mask = torch.ones_like(indices, dtype=torch.bool)
                for axis, bit in enumerate(positions):
                    mask &= (indices >> bit) & 1 == (patterns >> (3 * j + axis)) & 1
                if pack:
                    slot.copy_(state.flatten()[mask])
                else:
                    state.flatten()[mask] = slot
            return True

        monkeypatch.setattr(sharding, "move_joint_sectors", move)

    pairs = tuple(zip(local, remote, strict=True))
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in pairs)
    sweeps = [_sweep(i) for i in range(8)]
    if staged:
        for sweep in sweeps:
            state = sweep.shard_state.amplitudes
            sweep.shard_state = StatevectorShardState(
                sweep.rank, None, state, torch.empty(0)
            )
            sweep.joint_staging = torch.empty_like(state)
            sweep.layout_send_buffer, sweep.layout_receive_buffer = (
                sweep.joint_staging.chunk(2, dim=1)
            )
    plans = [bind_joint(s, swaps) for s in sweeps]
    monkeypatch.setattr(shard_joint.dist, "P2POp", lambda op, t, peer, g: (op, t, peer))
    sent = {}

    def batch(ops):
        if staged:
            assert len(ops) == 2 * (2 ** len(pairs) - 1)
        for op, t, peer in ops:
            if op is shard_joint.dist.isend:
                sent[rank, peer] = t.clone()
            else:
                # Read from an immutable snapshot of the other rank.
                plan = plans[peer]
                selector = dict(plan.sectors)[rank]
                t.copy_(
                    _sweep(peer)
                    .shard_state.amplitudes.view(plan.shape)[selector]
                    .flatten()
                )
        return []

    monkeypatch.setattr(shard_joint.dist, "batch_isend_irecv", batch)
    for rank, sweep in enumerate(sweeps):
        plan = plans[rank]
        assert plan.direct == (set(local) == set(range(len(pairs))))
        initial = sweep.shard_state.amplitudes
        scratch = getattr(sweep, "joint_staging", None)
        plan.submit(sweep)
        if staged and not plan.direct:
            assert sweep.shard_state.amplitudes is scratch
            assert sweep.joint_staging is initial
            assert sweep.peak_scratch == 2 * initial.nbytes
        assert sweep.communication_count == 2 ** len(pairs) - 1
        assert sweep.communication_bytes == 8 * (64 - (64 >> len(pairs)))
        assert all(
            sweep.persistent_mapping[a] == b and sweep.persistent_mapping[b] == a
            for a, b in pairs
        )
    for rank, i in product(range(8), range(64)):
        src = (rank << 6) + i
        for a, b in pairs:
            if ((src >> (5 - a)) ^ (src >> (14 - b))) & 1:
                src ^= (1 << (5 - a)) | (1 << (14 - b))
        assert sweeps[rank].shard_state.amplitudes[0, i].item() == src
    assert len(sent) == 8 * (2 ** len(pairs) - 1)


def test_dependent_swaps_fall_back():
    first = StatevectorLayoutSwap(0, 0, 8, 0, 8)
    for second in (
        StatevectorLayoutSwap(0, 8, 7, 0, 7),
        StatevectorLayoutSwap(0, 1, 0, 1, 8),
    ):
        assert bind_joint(_sweep(0), (first, second)) is None


def test_width_four_joint_uses_ordinary_sector_copies(monkeypatch):
    bits = 4
    local = 6
    world = 1 << bits
    pairs = tuple(zip(range(bits), range(local + bits - 1, local - 1, -1), strict=True))
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in pairs)
    sweeps = []
    for rank in range(world):
        state = torch.arange(64 * rank, 64 * (rank + 1)).view(1, -1)
        amplitudes = state.to(torch.complex64)
        sweeps.append(
            SimpleNamespace(
                rank=rank,
                ir=SimpleNamespace(n_wires=local + bits),
                plan=SimpleNamespace(rank_address_bits=bits),
                persistent_mapping=list(range(local + bits)),
                shard_state=SimpleNamespace(amplitudes=amplitudes),
                process_group=None,
                communication_count=0,
                communication_bytes=0,
                peak_scratch=0,
                layout_slots=None,
                layout_send_buffer=torch.empty_like(amplitudes[:, :32]),
                layout_receive_buffer=torch.empty_like(amplitudes[:, :32]),
                local_compilation=False,
            )
        )
    plans = [bind_joint(s, swaps, fuse=True) for s in sweeps]
    assert all(p is not None for p in plans)
    assert all(
        p.parts == world - 1
        and p.direct
        and p.fusion is None
        and p.position_bits == ()
        and p.sector_patterns == 0
        for p in plans
    )
    monkeypatch.setattr(shard_joint.dist, "P2POp", lambda op, t, peer, g: (op, t, peer))
    snapshots = [s.shard_state.amplitudes.clone() for s in sweeps]

    for rank, sweep in enumerate(sweeps):
        plan = plans[rank]

        def batch(ops, receiver=rank):
            for op, tensor, peer in ops:
                if op is shard_joint.dist.irecv:
                    peer_plan = plans[peer]
                    selector = dict(peer_plan.sectors)[receiver]
                    tensor.copy_(
                        snapshots[peer].view(peer_plan.shape)[selector].flatten()
                    )
            return []

        monkeypatch.setattr(shard_joint.dist, "batch_isend_irecv", batch)
        assert not plan.submit(sweep)
        assert sweep.communication_count == world - 1
        assert sweep.communication_bytes == 8 * 60
        assert all(
            sweep.persistent_mapping[a] == b and sweep.persistent_mapping[b] == a
            for a, b in pairs
        )
    for rank, i in product(range(world), range(64)):
        src = (rank << 6) + i
        for a, b in pairs:
            rank_storage_bit = local + (local + bits - 1 - b)
            if ((src >> (local - 1 - a)) ^ (src >> rank_storage_bit)) & 1:
                src ^= (1 << (local - 1 - a)) | (1 << rank_storage_bit)
        assert sweeps[rank].shard_state.amplitudes[0, i].item() == src


@pytest.mark.parametrize(
    "local,remote",
    [
        ((0, 1), (8, 6)),
        ((4, 1), (6, 7)),
        ((2, 3, 5), (8, 7, 6)),
        ((1, 0, 2), (7, 6, 8)),
    ],
)
def test_sector_patterns_match_selected_views(local, remote):
    pairs = tuple(zip(local, remote, strict=True))
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in pairs)
    for rank in range(8):
        sweep = _sweep(rank)
        plan = bind_joint(sweep, swaps)
        positions = plan.position_bits
        for index, (_, selector) in enumerate(plan.sectors):
            pattern = (plan.sector_patterns >> (3 * index)) & 7
            actual = sweep.shard_state.amplitudes.view(plan.shape)[selector].flatten()
            for value in actual.real.to(torch.int64):
                selected = sum(
                    ((int(value) >> bit) & 1) << i for i, bit in enumerate(positions)
                )
                assert selected == pattern


@pytest.mark.parametrize("bit", [2, 5])
def test_both_transfers_posted_before_first_consumer(monkeypatch, bit):
    events = []
    peer_exchanges = []
    sweep = _sweep(2)
    sweep.exchange_workspace = SimpleNamespace(
        pipeline_prefetch_count=0,
        pipelined_gate_count=0,
        record_peer_exchange=lambda peer, sent: peer_exchanges.append((peer, sent)),
    )
    sweep.matrices = (None,)
    sweep.kernel_dispatch_evidence = SimpleNamespace(record=lambda x: None)

    def batch(ops):
        events.append("post")
        assert ops[0][1] == 0
        ops[1][0].copy_(ops[0][0] + 1000)
        return [SimpleNamespace(wait=lambda: events.append("wait"))]

    monkeypatch.setattr(shard_joint.dist, "P2POp", lambda op, t, peer, g: (t, peer))
    monkeypatch.setattr(shard_joint.dist, "batch_isend_irecv", batch)

    def apply(block, incoming, matrix, *, bit_position, exchanged_bit_value):
        events.append("compute")
        assert bit_position == bit and exchanged_bit_value == 0
        if bit == 5:
            assert block.stride(0) == 32
            block[0].copy_(incoming.flatten())
        else:
            block.view(-1, 2, 4)[:, 0].copy_(incoming.view(-1, 4))

    swap = StatevectorLayoutSwap(0, 5 - bit, 7, 5 - bit, 7)
    ex = Exchange(
        swap,
        bit,
        (32 >> bit, 2, 1 << bit),
        256,
        2,
        apply,
        None,
        fused_cx=bit == 5,
        rank_bit=1,
    )
    assert ex.submit(sweep)
    assert events == ["post", "post", "wait", "compute", "wait", "compute"]
    expected = _sweep(2).shard_state.amplitudes
    expected.view(-1, 2, 1 << bit)[:, 0] += 1000
    torch.testing.assert_close(sweep.shard_state.amplitudes, expected)
    assert sweep.communication_count == 2 and sweep.communication_bytes == 256
    assert sweep.exchange_workspace.pipeline_prefetch_count == 1
    assert peer_exchanges == [(0, 128), (0, 128)]


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_fan_joint_layout(bits, monkeypatch):
    import flagquantum as fq
    from flagquantum.runtime.executors.statevector.sharding.planning.multirank import (
        multi_layout,
    )

    circuit = fq.Circuit(28)
    for _ in range(4):
        for i in range(28):
            circuit.ry(i, 0.1)
        for i in range(27):
            circuit.cx(i, 27)
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "1")
    ir, order, plan = multi_layout(circuit.to_ir(), 1 << bits, merge=True)
    assert len(set(order)) == 28
    assert len(plan.swaps) == bits * 4
    assert len(ir.instructions) == 4 * 55
    for j in range(4):
        swaps = plan.swaps[j * bits : (j + 1) * bits]
        assert len({x.before_instruction for x in swaps}) == 1
        assert {x.local_physical_qubit for x in swaps} == set(range(bits))
        assert len({x.sharded_physical_qubit for x in swaps}) == bits


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("cx", [False, True])
def test_sliced_high_plane(rank, cx):
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        aot as shard_aot,
    )

    state = torch.randn((2, 4096), device="cuda", dtype=torch.complex64)
    received = torch.randn((1, 4096), device="cuda", dtype=state.dtype)
    matrix = torch.randn((2, 2), device="cuda", dtype=state.dtype)
    expected = state.clone()
    expected[1 - rank] = received.flatten()
    expected = matrix @ expected
    if cx:
        expected[1] = expected[1, torch.arange(4096, device="cuda") ^ 128]
    fn = shard_aot.function(
        state.device, "shard-receive-cx" if cx else "shard-transpose"
    )
    if fn is None:
        pytest.skip("requires verified shard artifacts")
    for block, tile in zip(state.chunk(2, 1), received.chunk(2, 1), strict=True):
        if cx:
            shard_aot.receive_cx(fn, block, tile, matrix, rank, 7)
        else:
            shard_aot.receive_slice(
                fn, block, tile, matrix, bit_position=12, exchanged_bit_value=1 - rank
            )
    torch.testing.assert_close(state, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("bits", [2, 3])
def test_auto_joint_topology(bits, monkeypatch):
    import json

    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        joint_cost,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.cost import (
        ShardCost,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_JOINT_EXCHANGE", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_RANK_COSTS", raising=False)
    axes = tuple(range(bits))
    assert joint_cost(ShardCost(21), bits, axes, direct=True) is None
    for local_bits in (22, 23, 24):
        assert joint_cost(ShardCost(local_bits), bits, axes, direct=True) is not None
        wide = ShardCost(local_bits, state_dtype=torch.complex128)
        assert joint_cost(wide, bits, axes, direct=True) is None
    assert joint_cost(ShardCost(24), 4, axes, direct=True) is None
    model = ShardCost(26)
    direct = joint_cost(model, bits, axes, direct=True)
    assert 0 < direct < joint_cost(model, bits, axes, direct=False)
    monkeypatch.setenv(
        "FQ_STATEVECTOR_RANK_COSTS", json.dumps([[8, 5]] + [[8, 175]] * (bits - 1))
    )
    assert joint_cost(model, bits, axes, direct=True) is None
    assert joint_cost(ShardCost(22), bits, axes, direct=True) is None
    if bits == 3:
        assert joint_cost(model, 3, (1, 2), direct=True) is not None
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "1")
    assert joint_cost(model, bits, axes, direct=True) is not None
    assert joint_cost(model, bits, (0, 0), direct=True) is None
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "0")
    assert joint_cost(model, bits, axes, direct=True) is None


def test_nested_output_ownership():
    from flagquantum.runtime.executors.statevector.sharding.execution.graph import (
        distributed_graph_replay,
    )

    with (
        distributed_graph_replay(reuse_output=True),
        pytest.raises(ValueError, match="ownership"),
        distributed_graph_replay(),
    ):
        pass
    with distributed_graph_replay(), distributed_graph_replay():
        pass


@pytest.mark.gpu
@pytest.mark.triton
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("flip", [0, 1, 128])
def test_joint_butterfly(width, flip):
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        aot as shard_aot,
    )

    state = torch.randn(1 << width, 256, dtype=torch.complex64, device="cuda")
    fn = shard_aot.function(
        state.device, "shard-joint2" if width == 2 else "shard-joint3"
    )
    if fn is None:
        pytest.skip("joint receive cubin unavailable")
    matrices = tuple(
        torch.randn(2, 2, dtype=state.dtype, device=state.device) for _ in range(width)
    )
    product_matrix = matrices[0]
    for m in matrices[1:]:
        product_matrix = torch.kron(product_matrix, m)
    expected = product_matrix @ state
    lanes = torch.arange(256, device=state.device)
    for i in range(1 << width):
        if i.bit_count() % 2:
            expected[i] = expected[i, lanes ^ flip]
    result = torch.empty_like(state)
    shard_aot.receive_joint(fn, result, *state.chunk(2), matrices, flip)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("width", [2, 3])
@torch.no_grad()
def test_joint_consumer_order_and_barriers(monkeypatch, width):
    import flagquantum as fq
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        aot as shard_aot,
    )

    local = 10
    n = local + width
    # Physical wire zero gets the low rank bit. Reverse both matrix and swap order.
    wires = tuple(range(n - 1, local - 1, -1))
    swaps = tuple(
        StatevectorLayoutSwap(0, j, w, j, w)
        for j, w in reversed(list(enumerate(wires)))
    )
    c = fq.Circuit(n)
    for w in reversed(wires):
        c.ry(w, 0.2)
    for w in wires:
        c.cx(w, local - 1)
    sweep = _sweep(1)
    sweep.ir = c.to_ir()
    sweep.plan.rank_address_bits = width
    sweep.persistent_mapping = list(range(n))
    device = torch.device("cuda:0")
    sweep.shard_state.amplitudes = SimpleNamespace(
        device=device,
        dtype=torch.complex64,
        data_ptr=lambda: 16,
        numel=lambda: 1 << local,
        element_size=lambda: 8,
        shape=(1, 1 << local),
        is_contiguous=lambda: True,
    )
    matrix = SimpleNamespace(
        device=device,
        dtype=torch.complex64,
        shape=(2, 2),
        data_ptr=lambda: 16,
        is_contiguous=lambda: True,
    )
    sweep.matrices = (matrix,) * width
    sweep._local_1q = sweep._local_cx = SimpleNamespace(accelerated=True)
    sweep.shard_functions = {}
    sweep.local_compilation = True
    sweep.swaps_before = {0: swaps}
    monkeypatch.setattr(shard_aot, "function", lambda *_: 1)
    plan = bind_joint(sweep, swaps, fuse=True)
    assert plan.consumed == 2 * width
    assert plan.fusion.indices == tuple(reversed(range(width)))
    assert plan.fusion.flip == 1
    assert plan.fusion.order == tuple(
        int(f"{rank:0{width}b}"[::-1], 2)
        for rank in (1, *(peer for peer, _ in plan.sectors))
    )
    sweep.swaps_before[width + 1] = swaps
    assert bind_joint(sweep, swaps, fuse=True).consumed == 0
    del sweep.swaps_before[width + 1]
    sweep.swaps_before[1] = swaps
    assert bind_joint(sweep, swaps, fuse=True).consumed == 0
    sweep.swaps_before = {0: swaps}
    monkeypatch.setattr(shard_aot, "function", lambda *_: None)
    assert bind_joint(sweep, swaps, fuse=True).consumed == 0


@pytest.mark.parametrize(
    "local,buffer_size",
    [
        ((0, 3), 32),
        ((1, 4), 32),
        ((0, 3, 5), 32),
        ((1, 3, 5), 32),
        ((1, 4), 28),
        ((1, 3, 5), 28),
        ((1, 4), 16),
        ((1, 3, 5), 16),
    ],
)
@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("out_of_place", [False, True])
def test_half_pipeline_peer_order_and_readiness(
    local, buffer_size, monkeypatch, rank, out_of_place
):
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", "1")
    monkeypatch.setattr(shard_joint, "_MIN_PIPELINE_ELEMENTS", 1)
    monkeypatch.setattr(shard_joint.dist, "P2POp", lambda op, t, peer, g: (op, t, peer))
    pairs = tuple(zip(local, (8, 6, 7)[: len(local)], strict=True))
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in pairs)
    plans = [bind_joint(_sweep(i), swaps) for i in range(8)]
    plan = plans[rank]
    sweep = _sweep(rank)
    sweep.exchange_workspace = None
    compact = buffer_size == 16
    if buffer_size != 32:
        sweep.layout_send_buffer = torch.empty((1, buffer_size), dtype=torch.complex64)
        sweep.layout_receive_buffer = torch.empty_like(sweep.layout_send_buffer)
    original = sweep.shard_state.amplitudes
    scratch = torch.empty_like(original) if out_of_place else None
    sweep.cx_segment_scratch = scratch
    expected = []
    for i in range(64):
        src = (rank << 6) + i
        for a, b in pairs:
            if ((src >> (5 - a)) ^ (src >> (14 - b))) & 1:
                src ^= (1 << (5 - a)) | (1 << (14 - b))
        expected.append(src)
    result = torch.tensor(expected, dtype=original.dtype).view_as(original)
    events = []

    def batch(ops):
        wave = events.count("post")
        events.append("post")
        pending = []
        for op, t, peer in ops:
            if op is shard_joint.dist.irecv:
                other = plans[peer]
                size = (other.parts + 1) // 2
                half = wave // 2 if compact else wave
                selector = dict(other.sectors[half * size : (half + 1) * size])[rank]
                view = _sweep(peer).shard_state.amplitudes.view(other.shape)[selector]
                pending.append((t, view.flatten()))

        def wait():
            events.append("wait")
            for dst, src in pending:
                dst.copy_(src)

        return [SimpleNamespace(wait=wait)]

    def consume(half, stream, destination=None):
        index = plan.first_half ^ events.count("compute")
        events.append("compute")
        torch.testing.assert_close(half, result.chunk(2, dim=1)[index])
        if out_of_place:
            assert scratch is not None and destination is not None
            assert destination.data_ptr() == scratch.chunk(2, dim=1)[index].data_ptr()
        else:
            assert destination is None
        half.add_(1)

    monkeypatch.setattr(shard_joint.dist, "batch_isend_irecv", batch)
    plan.submit(
        sweep,
        batch=SimpleNamespace(
            submit_half=consume,
            out_of_place=out_of_place,
        ),
        stream=0,
    )
    if compact:
        assert events == [
            "post",
            "wait",
            "post",
            "wait",
            "post",
            "compute",
            "wait",
            "post",
            "wait",
            "compute",
        ]
    else:
        assert events == ["post", "wait", "post", "compute", "wait", "compute"]
    assert sweep.peak_scratch == (64 + 2 * buffer_size) * original.element_size()
    torch.testing.assert_close(original, result + 1)
    assert sweep.communication_bytes == 8 * (64 - (64 >> len(local)))


def test_half_order_respects_transitive_dependencies():
    from flagquantum.runtime.executors.statevector.sharding.planning.partition import (
        Tile,
        _half_order,
    )

    axes = ((7, 2), (2, 3), (4, 5), (3, 6), (4, 1), (5, 6))
    tiles = tuple(Tile(bits, ()) for bits in axes)
    assert _half_order(tiles, 7) == tuple(tiles[i] for i in (2, 4, 0, 1, 3, 5))


@pytest.mark.parametrize(
    "local_size,dtype,override,waves",
    [
        (2, torch.complex64, None, 1),
        (2, torch.complex64, "1", 2),
        (2, torch.complex128, None, 2),
        (4, torch.complex64, None, 2),
        (4, torch.complex64, "0", 1),
    ],
)
def test_joint_waves_on_four_ranks(monkeypatch, local_size, dtype, override, waves):
    name = "FQ_STATEVECTOR_JOINT_PIPELINE"
    monkeypatch.delenv(name, raising=False)
    if override is not None:
        monkeypatch.setenv(name, override)
    monkeypatch.setattr(shard_joint, "_MIN_PIPELINE_ELEMENTS", 64)
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in ((1, 6), (3, 7)))
    for rank in range(4):
        sweep = _sweep(rank)
        sweep.local_world_size = local_size
        sweep.ir.n_wires = 8
        sweep.plan.rank_address_bits = 2
        sweep.shard_state.amplitudes = sweep.shard_state.amplitudes.to(dtype)
        plan = bind_joint(sweep, swaps)
        assert len(plan.sectors) == 3 * waves
        assert (plan.first_half is None) == (waves == 1)


def test_two_host_joint_message_count(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.communication.topology import (
        boundary_transport,
    )
    from flagquantum.runtime.executors.statevector.sharding.planning.cost import (
        ShardCost,
    )

    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "1")
    monkeypatch.delenv("FQ_STATEVECTOR_JOINT_PIPELINE", raising=False)
    model = ShardCost(26, cross_node_rank_bits=frozenset({1}))
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in ((1, 26), (3, 27)))
    assert boundary_transport(model, 2, swaps).messages == 3
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", "1")
    assert boundary_transport(model, 2, swaps).messages == 6


@pytest.mark.parametrize(
    "case",
    [
        "split",
        "subgroup",
        "mixed",
        "single",
        "direct",
        "serial",
        "projection",
        "later",
        "disabled",
        "checkpoint",
        "small",
    ],
)
def test_joint_buffer_size_requires_all_remaining_boundaries(monkeypatch, case):
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        exchange_buffers,
    )

    monkeypatch.setattr(
        shard_joint, "_MIN_COMPACT_ELEMENTS", 65 if case == "small" else 64
    )
    monkeypatch.setattr(shard_joint, "_MIN_PIPELINE_ELEMENTS", 1)
    monkeypatch.setenv(
        "FQ_STATEVECTOR_JOINT_PIPELINE", "0" if case == "disabled" else "1"
    )
    monkeypatch.setenv(
        "FQ_STATEVECTOR_JOINT_EXCHANGE", "0" if case == "serial" else "1"
    )
    monkeypatch.setenv(
        "FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS",
        "all" if case == "checkpoint" else "off",
    )
    s = _sweep(0)
    s.auto_layout = s.forward_only = True
    s.world_size, s.local_world_size = 8, 4
    s.local_projection = None
    first = tuple(StatevectorLayoutSwap(0, i, 8 - i, i, 8 - i) for i in range(3))
    second = tuple(
        StatevectorLayoutSwap(5, i + 1, 8 - i, i + 1, 8 - i) for i in range(3)
    )
    s.swaps_before = {5: second}
    if case in ("projection", "direct"):
        s.swaps_before[0] = first
    if case == "projection":
        s.local_projection = SimpleNamespace(stop=0)
    if case == "subgroup":
        s.swaps_before[5] = second[:2]
    if case == "mixed":
        s.swaps_before[9] = second[:2]
    if case == "single":
        s.swaps_before[5] = second[:1]
    if case == "later":
        s.swaps_before[9] = first
    send, recv, slots = exchange_buffers(s)
    assert slots is None
    assert (
        send.numel()
        == recv.numel()
        == (16 if case in ("split", "projection", "mixed") else 32)
    )


@pytest.mark.parametrize(
    "local, local_size, dtype, forward, leading_bit, override, mixed",
    [
        (24, 4, torch.complex64, True, 2, None, True),
        (25, 4, torch.complex64, True, 2, None, True),
        (26, 4, torch.complex64, True, 2, None, False),
        (25, 8, torch.complex64, True, 2, None, False),
        (25, 4, torch.complex128, True, 2, None, False),
        (25, 4, torch.complex64, False, 2, None, False),
        (25, 4, torch.complex64, True, 1, None, False),
        (25, 4, torch.complex64, True, 2, "1", False),
        (25, 4, torch.complex64, True, 2, "0", True),
    ],
)
def test_joint_order_with_leading_rank_bit(
    monkeypatch, local, local_size, dtype, forward, leading_bit, override, mixed
):
    monkeypatch.delenv("FQ_STATEVECTOR_JOINT_PIPELINE", raising=False)
    if override is not None:
        monkeypatch.setenv("FQ_STATEVECTOR_JOINT_PIPELINE", override)
    monkeypatch.setenv("FQ_STATEVECTOR_SECTOR_COPY", "1")
    rank_bits = (leading_bit, 3 - leading_bit, 0)
    swaps = tuple(
        StatevectorLayoutSwap(0, a, local + 2 - bit, a, local + 2 - bit)
        for a, bit in zip((0, 3, 6), rank_bits, strict=True)
    )
    state = torch.empty((1, 1 << local), device="meta", dtype=dtype)
    peers = []
    for rank in range(8):
        sweep = _sweep(rank)
        sweep.ir.n_wires = local + 3
        sweep.local_world_size = local_size
        sweep.forward_only = forward
        sweep.shard_state.amplitudes = state
        exchange = bind_joint(sweep, swaps)
        assert exchange is not None and not exchange.direct
        assert (exchange.first_half is None) == mixed
        assert exchange.sent == 7 * state.nbytes // 8
        order = [peer for peer, _ in exchange.sectors]
        assert sorted(order) == [other for other in range(8) if other != rank]
        if leading_bit == 2:
            assert sum((peer ^ rank) >= 4 for peer in order[:4]) == (2 if mixed else 4)
        for i, (peer, selector) in enumerate(exchange.sectors):
            bits = tuple((peer >> bit) & 1 for bit in rank_bits)
            assert selector[1::2] == bits
            assert (exchange.sector_patterns >> (3 * i)) & 7 == sum(
                bit << j for j, bit in enumerate(bits)
            )
        peers.append(order)
    for rank, order in enumerate(peers):
        for slot, peer in enumerate(order):
            assert peers[peer][slot] == rank


@pytest.mark.parametrize("unpack", [False, True])
def test_packed_wave_defers_sector_views_until_fallback(monkeypatch, unpack):
    from flagquantum.simulation.statevector.triton import sharding

    sweep = _sweep(0)
    swaps = tuple(StatevectorLayoutSwap(0, a, b, a, b) for a, b in [(4, 6), (1, 7)])
    plan = bind_joint(sweep, swaps)
    state = sweep.shard_state.amplitudes
    blocks = state.view(plan.shape)
    accessed = []
    waves = iter((plan.sectors[:2], plan.sectors[2:]))

    class Shard:
        device = torch.device("cuda")
        nbytes = state.nbytes
        numel = state.numel

        def view(self, shape):
            assert shape == plan.shape
            return self

        def __getitem__(self, selector):
            accessed.append(selector)
            return blocks[selector]

    def move(region, staging, *, count, pack, **kwargs):
        nonlocal wave
        if pack:
            wave = next(waves)
        elif not unpack:
            return False
        assert count == len(wave)
        for slot, (_, selector) in zip(staging.chunk(count), wave, strict=True):
            view = blocks[selector]
            if pack:
                slot.view_as(view).copy_(view)
            else:
                view.copy_(slot.view_as(view))
        return True

    def transfer(ops):
        for source, target in zip(ops[::2], ops[1::2], strict=True):
            target.copy_(source + 100)
        return []

    wave = ()
    expected = state.clone()
    for _, selector in plan.sectors:
        expected.view(plan.shape)[selector].add_(100)
    sweep.shard_state.amplitudes = Shard()
    monkeypatch.setattr(sharding, "move_joint_sectors", move)
    monkeypatch.setattr(shard_joint.dist, "P2POp", lambda op, t, peer, group: t)
    monkeypatch.setattr(shard_joint.dist, "batch_isend_irecv", transfer)
    plan.submit(sweep)
    assert torch.equal(state, expected)
    assert accessed == ([] if unpack else [s for _, s in plan.sectors])
