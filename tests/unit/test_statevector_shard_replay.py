"""Cold admission, initial support and stream-local replay invariants."""

import ctypes as ct
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.shard_layers import layer_word
from flagquantum.runtime.executors.statevector.shard_replay import (
    exchange_buffers,
    literal_matrices,
)
from flagquantum.simulation.kernels.triton.statevector import runtime_tile_aot as aot
from flagquantum.simulation.kernels.triton.statevector.shard_batch import Batch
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
        auto_layout=True, rank=rank, shard_state=SimpleNamespace(amplitudes=state)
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
    from flagquantum.runtime.executors.statevector.shard_replay import reuse_segment
    from flagquantum.simulation.kernels.triton.statevector import shard_aot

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
    from flagquantum.runtime.executors.statevector.shard_replay import Replay, _record
    from flagquantum.simulation.kernels.triton.statevector.shard_batch import recording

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


def test_record_scope_resets_on_exception():
    from flagquantum.runtime.executors.statevector.kernel_dispatch import (
        KernelDispatchEvidence,
    )
    from flagquantum.runtime.executors.statevector.shard_replay import Replay, _record
    from flagquantum.simulation.kernels.triton.statevector.shard_batch import recording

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
