"""Cold admission, initial support and stream-local replay invariants."""

import ctypes as ct
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
    layer_word,
)
from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
    exchange_buffers,
    literal_matrices,
)
from flagquantum.simulation.kernels.triton.statevector.aot import launch as aot
from flagquantum.simulation.kernels.triton.statevector.sharding.batch import Batch
from flagquantum.simulation.statevector.operations import _instruction_matrix

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("rank", [0, 1])
def test_rank_slots_share_one_shard(rank, monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "all_gather_single", lambda *args: None, raising=False)
    monkeypatch.setenv("FQ_STATEVECTOR_SHARD_COLLECTIVE", "1")
    monkeypatch.setenv("FQ_STATEVECTOR_OVERLAP_TRANSPOSE", "0")
    state = torch.zeros(1, 64, dtype=torch.complex64)
    sweep = SimpleNamespace(
        auto_layout=True,
        world_size=2,
        rank=rank,
        shard_state=SimpleNamespace(amplitudes=state),
    )
    send, receive, slots = exchange_buffers(sweep)
    assert slots.numel() == state.numel()
    assert send.data_ptr() == slots[rank].data_ptr()
    assert receive.data_ptr() == slots[1 - rank].data_ptr()
    monkeypatch.setenv("FQ_STATEVECTOR_OVERLAP_TRANSPOSE", "1")
    assert exchange_buffers(sweep)[2] is None


def test_batched_rotations_keep_original_positions():
    c = fq.Circuit(4)
    for angle in (0.2, 0.7, -1.3):
        c.rx(0, angle).ry(1, angle / 2).rz(3, -angle).cx(0, 1)
    ir = c.to_ir()
    device = torch.device("cpu")
    matrices = literal_matrices(ir.instructions, device)
    for gate, matrix in zip(ir.instructions, matrices, strict=True):
        torch.testing.assert_close(
            matrix, _instruction_matrix(gate, device=device, dtype=torch.complex64)
        )
    assert not literal_matrices(fq.Circuit(1).ry(0, 0.4).to_ir().instructions, device)


def test_dense_words_extend_only_within_one_local_interval():
    c = fq.Circuit(5)
    for _ in range(40):
        c.ry(0, 0.4).cx(0, 1)

    def size(dense, swaps):
        return len(
            layer_word(
                c.to_ir().instructions,
                0,
                list(range(5)),
                4,
                swaps,
                multilayer=True,
                mixed=True,
                dense=dense,
            )
        )

    assert size(False, ()) == 12
    assert size(True, ()) == 64
    assert size(True, (19,)) == 19


def test_sparse_first_grid_is_consumed_even_on_fallback():
    for kind in ("shard-word", "shard-tile5", "factor-bridge", "shard-rotate4"):
        batch = Batch(zero_start=True)
        assert batch.launch_grid(kind, 2048) == 1
        assert batch.launch_grid(kind, 2048) == 2048
    batch = Batch(zero_start=True)
    assert batch.launch_grid("shard-gather2", 2048) == 2048
    assert batch.launch_grid("shard-word", 2048) == 2048


def test_rebinds_both_buffers_without_retaining_amplitudes(monkeypatch):
    first = torch.empty(64)
    second = torch.empty_like(first)
    old = (weakref.ref(first), weakref.ref(second))
    indices = torch.tensor([1, 2], dtype=torch.int32)
    batch = Batch()
    batch.append(
        ct.c_void_p(1), "shard-network", (first, second, indices, indices), (2,), 1
    )
    del first, second
    gc.collect()
    assert all(ref() is None for ref in old)
    a, b = torch.empty(64), torch.empty(64)
    seen = []

    def submit(fn, grid, threads, shared, stream, params):
        seen.append(tuple(ct.c_uint64.from_address(params[i]).value for i in range(3)))

    monkeypatch.setattr(aot, "_submit", submit)
    batch.submit(a, b, 0)
    batch.submit(b, a, 0)
    assert seen == [
        (a.data_ptr(), b.data_ptr(), indices.data_ptr()),
        (b.data_ptr(), a.data_ptr(), indices.data_ptr()),
    ]

    def fail(*args):
        raise RuntimeError("launch failure")

    monkeypatch.setattr(aot, "_submit", fail)
    with pytest.raises(RuntimeError, match="launch failure"):
        batch.submit(a, b, 0)
    assert batch.source.value == batch.destination.value == 0


def test_short_network_requires_both_existing_scratch_and_artifact(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        reuse_segment,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        aot as shard_aot,
    )

    sweep = SimpleNamespace(
        auto_layout=True, cx_segment_scratch=None, shard_functions={}
    )
    monkeypatch.setattr(shard_aot, "function", lambda *args: ct.c_void_p(1))
    assert not reuse_segment(sweep, 3)
    sweep.cx_segment_scratch = torch.empty(32)
    assert not reuse_segment(sweep, 1)
    assert reuse_segment(sweep, 2)
    monkeypatch.setattr(shard_aot, "function", lambda *args: None)
    assert not reuse_segment(sweep, 3)


def test_partial_launch_and_exchange_are_not_recorded():
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDecision,
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        _record,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding.batch import (
        recording,
    )

    evidence = KernelDispatchEvidence()
    decision = KernelDecision("local_1q", "triton", "supported")
    sweep = SimpleNamespace(
        ir=fq.Circuit(3).h(0).h(1).h(2).to_ir(),
        index=0,
        local_count=0,
        swaps_before={1: []},
        kernel_dispatch_evidence=evidence,
    )
    state = torch.empty(32)

    def step(i):
        if i == 1:
            assert recording.get() is None
        else:
            recording.get().append(
                ct.c_void_p(1), "shard-single", (state, torch.eye(2)), (32, 1), 1
            )
            evidence.record(decision, count=2 if i == 0 else 1)
        sweep.local_count += 1
        return i + 1

    sweep.step = step
    plan = Replay(())
    _record(sweep, plan)
    assert list(plan.steps) == [2]
    assert recording.get() is None


@pytest.mark.parametrize(("rank", "complete"), [(0, True), (1, False)])
@pytest.mark.parametrize("name", ["cx", "cy", "cry"])
def test_sharded_control_zero_command_branch(rank, complete, name):
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        _record,
    )

    evidence = KernelDispatchEvidence()
    kwargs = {"theta": 0.31} if name == "cry" else {}
    ir = fq.Circuit(4).gate(name, (2, 0), **kwargs).to_ir()
    sweep = SimpleNamespace(
        ir=ir,
        index=0,
        rank=rank,
        local_count=0,
        communication_count=0,
        swaps_before={},
        persistent_mapping=[0, 1, 2, 3],
        plan=SimpleNamespace(sharded_qubits=(2,)),
        kernel_dispatch_evidence=evidence,
    )

    def step(index):
        sweep.local_count += 1
        return index + 1

    sweep.step = step
    plan = Replay(())
    _record(sweep, plan)
    assert plan.complete is complete
    assert list(plan.steps) == ([0] if complete else [])
    if complete:
        assert not plan.steps[0].batch.commands
        assert not plan.incomplete
    else:
        assert "commands=0" in plan.incomplete[0][1]


def test_sharded_control_cx_uses_instruction_index_beyond_qubit_count():
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        _is_sharded_control_noop,
        _record,
    )

    instructions = (fq.Circuit(4).cx(2, 0).to_ir().instructions[0],) * 9
    sweep = SimpleNamespace(
        ir=SimpleNamespace(instructions=instructions),
        persistent_mapping=[0, 1, 2, 3],
        plan=SimpleNamespace(sharded_qubits=(2,)),
        rank=0,
        index=8,
        local_count=0,
        communication_count=0,
        swaps_before={},
        kernel_dispatch_evidence=KernelDispatchEvidence(),
    )

    def step(index):
        sweep.local_count += 1
        return index + 1

    sweep.step = step
    assert _is_sharded_control_noop(sweep, 8)
    plan = Replay(())
    _record(sweep, plan)
    assert plan.complete
    assert list(plan.steps) == [8]
    assert not plan.incomplete


def test_record_scope_resets_on_exception():
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        _record,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding.batch import (
        recording,
    )

    def fail(index):
        assert recording.get() is not None
        raise RuntimeError("failed step")

    sweep = SimpleNamespace(
        ir=fq.Circuit(3).h(0).to_ir(),
        index=0,
        local_count=0,
        swaps_before={},
        kernel_dispatch_evidence=KernelDispatchEvidence(),
        step=fail,
    )
    with pytest.raises(RuntimeError, match="failed step"):
        _record(sweep, Replay(()))
    assert recording.get() is None


def test_region_cost_and_exchange_boundaries():
    from flagquantum.runtime.executors.statevector.sharding.execution.regions import (
        _spans,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        Step,
    )

    batch = SimpleNamespace(commands=[1])
    plan = Replay(())
    plan.steps = {i: Step(i + 1, batch, ()) for i in range(8)}
    assert not _spans(plan, 16 << 20)
    plan.steps.update({i: Step(i + 1, batch, ()) for i in range(9, 17)})
    spans = _spans(plan, 16 << 20)
    assert list(spans) == [0, 9]
    assert spans[0].steps[-1].stop == 8
    assert not _spans(plan, 128 << 20)
    bridge = SimpleNamespace(feature="local_factor_bridge")
    plan.steps.update({i: Step(i + 1, batch, ((bridge, 1),)) for i in range(9, 17)})
    assert not _spans(plan, 16 << 20)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("parts", [1, 2])
@pytest.mark.parametrize("fused", [True, False])
def test_bound_exchange_submits_disjoint_chunks_before_wait(
    rank, parts, fused, monkeypatch
):
    from flagquantum.runtime.executors.statevector.sharding.communication import (
        exchange as shard_exchange,
    )
    from flagquantum.runtime.executors.statevector.sharding.communication.exchange import (
        Exchange,
    )

    events = []

    def gather(out, source, group, async_op=False):
        assert async_op == (parts == 2)
        assert source.data_ptr() == out.chunk(2)[rank].data_ptr()
        events.append("post")
        torch.view_as_complex(out.chunk(2)[1 - rank].view(-1, 2)).copy_(
            torch.view_as_complex(source.view(-1, 2)) + 100
        )
        return SimpleNamespace(wait=lambda: events.append("wait"))

    monkeypatch.setattr(shard_exchange.dist, "all_gather_single", gather, raising=False)

    def apply(block, incoming, matrix, *, bit_position, exchanged_bit_value):
        assert bit_position == 1 and exchanged_bit_value == 1 - rank
        block.view(-1, 2, 2)[:, exchanged_bit_value, :].copy_(incoming.view(-1, 2))
        block.mul_(matrix)

    swap = SimpleNamespace(
        local_logical_qubit=0, sharded_logical_qubit=2, before_instruction=0
    )
    ex = Exchange(swap, 1, (4, 2, 2), 64, parts, apply if fused else None, None)
    for offset in (0, 25):
        state = (torch.arange(16) + offset).to(torch.complex64).view(1, -1)
        expected = state.clone()
        expected.view(-1, 2, 2)[:, 1 - rank, :] += 100
        workspace = SimpleNamespace(pipeline_prefetch_count=0, pipelined_gate_count=0)
        sweep = SimpleNamespace(
            shard_state=SimpleNamespace(amplitudes=state),
            rank=rank,
            layout_slots=torch.empty((2, 8), dtype=torch.complex64),
            process_group=None,
            exchange_workspace=workspace,
            matrices=(2,),
            kernel_dispatch_evidence=SimpleNamespace(record=lambda d: None),
            communication_bytes=0,
            communication_count=0,
            peak_scratch=0,
            persistent_mapping=[0, 1, 2],
        )
        events.clear()
        assert ex.submit(sweep) is fused
        assert events == (["post"] if parts == 1 else ["post", "post", "wait", "wait"])
        assert sweep.communication_bytes == 64 and sweep.communication_count == parts
        assert workspace.pipeline_prefetch_count == parts - 1
        assert sweep.persistent_mapping == [2, 1, 0]
        torch.testing.assert_close(state, expected * 2 if fused else expected)


def test_graph_scope_releases_executable_once():
    from flagquantum.runtime.executors.statevector.sharding.execution.graph import (
        _Scope,
    )

    events = []
    runner = SimpleNamespace(
        stream=SimpleNamespace(synchronize=lambda: events.append("sync")),
        graph=SimpleNamespace(reset=lambda: events.append("reset")),
    )
    owner = SimpleNamespace(graph=SimpleNamespace(runner=runner))
    scope = _Scope(owner)
    scope.release()
    scope.release()
    assert scope.owner is owner.graph is None
    assert events == ["sync", "reset"]


@pytest.mark.parametrize(
    "kind", ["shard-tile2", "shard-tile5", "shard-tile8", "factor-bridge"]
)
def test_half_prefix_stops_at_first_cross_half_tile(monkeypatch, kind):
    state = torch.empty(1, 1 << 16, dtype=torch.complex64)
    batch = Batch()
    width = 8 if kind == "factor-bridge" else int(kind[-1])
    for i, bit in enumerate((10, 15, 11)):
        bits = (bit, *range(width - 1))
        batch.append(ct.c_void_p(i + 1), kind, (state,), aot.pack_quad_bits(bits), 32)
    assert batch.half_prefix == 1
    calls = []

    def launch(fn, grid, threads, shared, stream, params):
        calls.append((fn.value, grid, ct.c_uint64.from_address(params[0]).value))

    monkeypatch.setattr(aot, "_submit", launch)
    low, high = state.chunk(2, dim=1)
    batch.submit_half(high, 0)
    batch.submit_half(low, 0)
    batch.submit(state, None, 0, skip_prefix=True)
    assert calls == [
        (1, 16, high.data_ptr()),
        (1, 16, low.data_ptr()),
        (2, 32, state.data_ptr()),
        (3, 32, state.data_ptr()),
    ]
    assert batch.source.value == 0


def test_peer_index_matches_undirected_segment_trace():
    from flagquantum.runtime.executors.statevector.planning import (
        plan_distributed_statevector,
    )

    c = fq.Circuit(8)
    for i in range(8):
        c.ry(i, 0.3).cx(i, (i + 1) % 8)
    plan = plan_distributed_statevector(c.to_ir(), world_size=8)
    report = plan.validate()
    assert report.valid and any(e.peer_ranks for e in report.events)
    for event in report.events:
        expected = set()
        for edge in plan.topology.edges:
            if event.segment_index in edge.segment_indices:
                if event.rank == edge.src_rank:
                    expected.add(edge.dst_rank)
                if event.rank == edge.dst_rank:
                    expected.add(edge.src_rank)
        assert event.peer_ranks == tuple(sorted(expected))
    assert report.per_rank_event_counts == (len(plan.execution_segments),) * 8


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize(
    "name", ["rx", "ry", "rz", "crx", "cry", "crz", "rxx", "ryy", "rzz"]
)
def test_literal_family_matches_scalar_with_trainable_neighbor(name, dtype):
    device = torch.device("cpu")
    wires = (0,) if len(name) == 2 else (1, 0)
    theta = torch.tensor(0.48, dtype=torch.float64, requires_grad=True)
    circuit = fq.Circuit(2, dtype=dtype)
    for angle in (0.123456789123, theta, -2.43, 0):
        circuit.gate(name, wires, theta=angle)
    gates = circuit.to_ir().instructions
    batch = literal_matrices(gates, device, dtype=dtype)
    for gate, actual in zip(gates, batch, strict=True):
        expected = _instruction_matrix(gate, device=device, dtype=dtype)
        torch.testing.assert_close(
            actual, expected, atol=1e-14 if dtype == torch.complex128 else 1e-6, rtol=0
        )
    assert not batch[0].requires_grad
    (grad,) = torch.autograd.grad(batch[1].real.trace(), theta)
    assert torch.isfinite(grad) and grad.abs() > 0


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_default_shard_batches_literal_families_and_preserves_gradients(
    monkeypatch, dtype
):
    from flagquantum.runtime.executors.statevector import forward_sweep as sweep
    from flagquantum.runtime.executors.statevector.sharding.execution import replay

    monkeypatch.setattr(sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(sweep, "_collective_rank", lambda group: 0)
    angle = torch.tensor(0.13, dtype=torch.float64, requires_grad=True)
    circuit = fq.Circuit(5, dtype=dtype).h(1).rx(2, angle)
    for theta in (0.2, -0.38, 0.49):
        circuit.ry(0, theta).rzz(2, 3, theta).gate("cry", (1, 2), theta=theta)
    calls = []
    build = replay.gate_matrix

    def record(gate, **kwargs):
        calls.append((gate.name, kwargs["bsz"]))
        return build(gate, **kwargs)

    monkeypatch.setattr(replay, "gate_matrix", record)
    result = sweep._ShardedForwardSweep(
        circuit.to_ir(),
        device="cpu",
        dtype=dtype,
        local_world_size=2,
        infer_literals=True,
    ).run()
    assert calls == [("ry", 3), ("rzz", 3), ("cry", 3)]
    actual = result.shard_state.amplitudes
    expected = circuit.state()[:, ::2]
    torch.testing.assert_close(actual, expected)
    (actual_grad,) = torch.autograd.grad(actual.real.sum(), angle)
    (expected_grad,) = torch.autograd.grad(expected.real.sum(), angle)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("wires", [(3, 1), (0, 1), (2, 0), (0, 2)])
def test_literal_cz_replay_uses_physical_axes_and_counts(rank, wires):
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        _execute,
        _record,
    )

    mapping = [2, 0, 3, 1]
    state = torch.tensor([[1 + 2j, 2 - 3j, 3 - 4j, 4 + 5j]])
    sweep = SimpleNamespace(
        ir=fq.Circuit(4).gate("cz", wires).to_ir(),
        index=0,
        rank=rank,
        local_count=0,
        local_diagonal_count=0,
        communication_count=0,
        swaps_before={},
        persistent_mapping=mapping,
        local_output_in_place=True,
        plan=SimpleNamespace(
            sharded_qubits=(2, 3), distribution="qubit_address_sharded"
        ),
        shard_state=SimpleNamespace(amplitudes=state),
        kernel_dispatch_evidence=KernelDispatchEvidence(),
    )

    def step(index):
        sweep.local_count += 1
        sweep.local_diagonal_count += 1
        return index + 1

    sweep.step = step
    plan = Replay(())
    _record(sweep, plan)
    assert plan.complete and 0 in plan.cz
    expected = state.clone()
    for i in range(4):
        basis = (i << 2) | rank
        if all(basis & (1 << (3 - mapping[w])) for w in wires):
            expected[0, i] *= -1
    sweep.index = sweep.local_count = sweep.local_diagonal_count = 0
    sweep.step = None
    _execute(sweep, plan, 0)
    torch.testing.assert_close(state, expected)
    assert sweep.index == sweep.local_count == sweep.local_diagonal_count == 1


@pytest.mark.parametrize("out_of_place", [False, True])
def test_tail_batch_uses_state_returned_by_exchange(out_of_place):
    from dataclasses import replace

    from flagquantum.runtime.executors.statevector.models import StatevectorShardState
    from flagquantum.runtime.executors.statevector.sharding.execution.replay import (
        Replay,
        Step,
        _execute,
    )

    old = torch.zeros(1, 8, dtype=torch.complex64)
    incoming = torch.ones_like(old)
    scratch = torch.empty_like(old)
    sweep = SimpleNamespace(
        ir=SimpleNamespace(instructions=(None,)),
        index=0,
        local_count=0,
        peak_scratch=0,
        shard_state=StatevectorShardState(0, None, old, torch.empty(0)),
        cx_segment_scratch=scratch,
    )

    def exchange(worker):
        worker.shard_state = replace(worker.shard_state, amplitudes=incoming)
        return False

    def submit(source, destination, stream):
        target = destination if out_of_place else source
        target.copy_(source * 2)

    plan = Replay(())
    plan.exchanges[0] = SimpleNamespace(submit=exchange)
    plan.tails[0] = Step(
        1, SimpleNamespace(out_of_place=out_of_place, submit=submit), ()
    )
    _execute(sweep, plan, 0)
    assert torch.equal(sweep.shard_state.amplitudes, torch.full_like(old, 2))
    assert not old.any()
    assert sweep.cx_segment_scratch is (incoming if out_of_place else scratch)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_fixed_controlled_matrices_are_resolved_once_per_family(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    from dataclasses import replace

    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.runtime.executors.statevector.sharding.execution import replay

    device = torch.device("cpu")
    gates = (
        fq.Circuit(3)
        .rx(0, 0.1)
        .cz(0, 2)
        .cx(0, 1)
        .rx(2, 0.5)
        .cz(1, 0)
        .cx(2, 1)
        .to_ir()
        .instructions
    )
    tagged = replace(gates[1], metadata={"tag": "distinct"})
    calls: list[Instruction] = []

    def resolve(
        gate: Instruction, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        calls.append(gate)
        return _instruction_matrix(gate, device=device, dtype=dtype)

    monkeypatch.setattr(replay, "_instruction_matrix", resolve)
    matrices = literal_matrices((*gates, tagged), device, dtype=dtype)
    assert calls == [gates[1], gates[2], tagged]
    assert matrices[1] is matrices[4] and matrices[2] is matrices[5]
    for gate, matrix in zip((*gates, tagged), matrices, strict=True):
        torch.testing.assert_close(
            matrix, _instruction_matrix(gate, device=device, dtype=dtype)
        )


def test_prepare_shard_kernels_uses_checked_sweep_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.simulation.statevector.triton import sharding

    device = torch.device("cuda", 0)
    cache: sharding.Functions = {}
    calls: list[str] = []

    def lookup(target: torch.device, kind: str) -> ct.c_void_p | None:
        assert target == device
        calls.append(kind)
        return None if kind == "shard-single" else ct.c_void_p(1)

    monkeypatch.setattr(sharding.shard_aot, "_resolve", lookup)
    monkeypatch.setattr(sharding.aot, "_device_arch", lambda _: 90)
    sharding.prepare_shard_kernels(device, cache)
    assert not calls
    monkeypatch.setattr(sharding.aot, "_device_arch", lambda _: 80)
    sharding.prepare_shard_kernels(device, cache)
    sharding.prepare_shard_kernels(device, cache)
    assert cache["shard-single"] is None
    assert cache["shard-tile8"] is not None
    assert cache["factor-bridge"] is not None
    assert len(calls) == len(cache)
    assert not any(kind.endswith("-low") for kind in calls)


@pytest.mark.parametrize(
    ("local", "length", "forward", "expected"),
    [
        (8, 1024, True, True),
        (4, 1024, True, False),
        (8, 1023, True, False),
        (8, 1024, False, False),
    ],
)
def test_prepare_only_before_long_single_node_recording(
    monkeypatch: pytest.MonkeyPatch,
    local: int,
    length: int,
    forward: bool,
    expected: bool,
) -> None:
    from unittest.mock import Mock

    from flagquantum.runtime.executors.statevector.sharding.execution import (
        graph,
        prefix,
        replay,
    )
    from flagquantum.simulation.statevector.triton import sharding

    sweep = Mock(
        rank=0,
        auto_layout=True,
        borrowed_graph=False,
        world_size=8,
        local_world_size=local,
        forward_only=forward,
        swaps_before={1: (0,)},
        shard_functions={},
        layers=SimpleNamespace(replay=None),
        ir=SimpleNamespace(n_wires=32, instructions=range(length)),
        shard_state=SimpleNamespace(amplitudes=torch.empty(0, dtype=torch.complex64)),
    )
    prepare = Mock()
    monkeypatch.setattr(replay, "_key", lambda _: ())
    monkeypatch.setattr(prefix, "initial_sectors", lambda _: None)
    monkeypatch.setattr(graph, "try_graph", lambda *_: False)
    monkeypatch.setattr(sharding, "prepare_shard_kernels", prepare)
    monkeypatch.setattr(replay, "_record", Mock(side_effect=StopIteration))
    with pytest.raises(StopIteration):
        replay.run_steps(sweep)
    if expected:
        prepare.assert_called_once_with(torch.device("cpu"), sweep.shard_functions)
    else:
        prepare.assert_not_called()
