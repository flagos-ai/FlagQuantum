"""Lifecycle guards for explicitly warmed statevector inference."""

import pytest
import torch

from flagquantum.runtime.executors.statevector import ResidentCutExecutor, resident

pytestmark = pytest.mark.unit


def test_resident_requires_group(monkeypatch):
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="NCCL"):
        ResidentCutExecutor(None)


def test_resident_rejects_replaced_group(monkeypatch):
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(resident.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    handle = ResidentCutExecutor(None)
    handle._group = object()
    with pytest.raises(RuntimeError, match="group changed"):
        handle()


def test_failed_preparation_restores_cache(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(resident.recent, "entry", sentinel)

    def fail(*args, **kwargs):
        assert resident.recent.entry is None
        raise ValueError("unsupported circuit")

    monkeypatch.setattr(resident, "_ShardedForwardSweep", fail)
    handle = object.__new__(ResidentCutExecutor)
    handle._program = None
    handle._device = torch.device("cuda", 0)
    handle._local_world_size = 8
    with pytest.raises(ValueError, match="unsupported circuit"):
        handle._prepare(())
    assert resident.recent.entry is sentinel


@pytest.mark.parametrize("count", [True, 0, -2, 2.0, None])
def test_invalid_batch_size(count):
    handle = object.__new__(ResidentCutExecutor)
    with pytest.raises(ValueError, match="positive integer"):
        handle.run_many(count)


def test_batch_one_delegates_to_single(monkeypatch):
    handle = object.__new__(ResidentCutExecutor)
    sentinel = object()
    monkeypatch.setattr(ResidentCutExecutor, "__call__", lambda self: sentinel)
    assert handle.run_many(1) == (sentinel,)


@pytest.mark.parametrize("fails", (False, True))
def test_origin_replay_orders_capture_pool(monkeypatch, fails):
    from dataclasses import dataclass
    from types import SimpleNamespace

    @dataclass
    class Result:
        shard_state: object
        kernel_dispatch_evidence: object

    import sys

    # The private-stream fallback is not exercised by this CPU-only test.
    monkeypatch.setitem(
        sys.modules,
        "flagquantum.simulation.kernels.triton.statevector.sharding.chain_cut",
        SimpleNamespace(_replay_to=None),
    )
    calls = []
    origin = object()
    event = SimpleNamespace(record=lambda stream: calls.append(("record", stream)))
    monkeypatch.setattr(
        resident.CUDAPlatformRuntime, "event", lambda self, device: event
    )

    def replay():
        calls.append("launch")
        if fails:
            raise RuntimeError("failed launch")

    runner = SimpleNamespace(
        graph=SimpleNamespace(replay=replay),
        stream=SimpleNamespace(wait_event=lambda value: calls.append(("wait", value))),
    )
    layers = SimpleNamespace(factor_graph=runner, cut_snapshot=object())
    result = Result(
        SimpleNamespace(amplitudes=torch.empty(1)), SimpleNamespace(decisions=[])
    )
    sweep = SimpleNamespace(
        full_cut=True,
        layers=layers,
        run=lambda: result,
        cut_vector_write=True,
        world_size=8,
        rank=0,
    )
    monkeypatch.setattr(resident, "_ShardedForwardSweep", lambda *a, **kw: sweep)
    h = object.__new__(ResidentCutExecutor)
    h._origin_replay = True
    h._program = h._device = None
    h._local_world_size = 8
    h.preparations = 0
    h._prepare((origin,))
    slot = SimpleNamespace(fill_=lambda ptr: calls.append(("bind", ptr)))
    state = SimpleNamespace(data_ptr=lambda: 123)
    if fails:
        with pytest.raises(RuntimeError, match="failed launch"):
            h._launch(runner, slot, state)
    else:
        h._launch(runner, slot, state)
    assert calls == [("bind", 123), "launch", ("record", origin), ("wait", event)]


@pytest.mark.parametrize("valid", [False, True])
def test_speculative_output_is_private(valid):
    from types import SimpleNamespace

    h = object.__new__(ResidentCutExecutor)
    h._device = torch.device("cpu")
    h._shape = (1,)
    h._overlap_validation = True
    h.replays = h.discarded_replays = 0
    h._layers = SimpleNamespace(factor_graph=1, cut_destination=None)
    h._ready = lambda *, defer=False: (
        h._layers if defer else SimpleNamespace(factor_graph=2, cut_destination=None)
    )
    h._matches = lambda layers: valid
    h._launch = lambda graph, slot, state: state.fill_(graph)
    h._result = lambda state: state.item()
    assert h() == (1 if valid else 2)
    assert h.replays == 1 and h.discarded_replays == int(not valid)


@pytest.mark.parametrize("name,default", resident._REQUIRED + resident._PLAN)
def test_fast_context_rechecks_settings(monkeypatch, name, default):
    for key, _ in resident._REQUIRED:
        monkeypatch.setenv("FQ_STATEVECTOR_" + key, "1")
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(resident.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(resident, "cuda_stream_is_capturing", lambda device: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: 7)
    h = ResidentCutExecutor(None, fast_context=True)
    contexts = []

    def prepare(context):
        contexts.append(context)
        h._layers, h._context = object(), context

    monkeypatch.setattr(h, "_prepare", prepare)
    key = "FQ_STATEVECTOR_" + name
    monkeypatch.setenv(key, "  YeS  ")
    first = h._ready(defer=True)
    assert first is h._ready(defer=True)
    monkeypatch.setenv(key, "OFF")
    if (name, default) in resident._REQUIRED:
        with pytest.raises(RuntimeError, match="requires cached"):
            h._ready(defer=True)
    else:
        assert first is not h._ready(defer=True)
    monkeypatch.setenv(key, "TRUE")
    h._ready(defer=True)
    assert contexts[-1] == contexts[0]
    monkeypatch.setenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", " ALL ")
    with pytest.raises(RuntimeError, match="Unsupported"):
        h._ready(defer=True)


def test_flag_cache_falls_back_for_replaced_environ(monkeypatch):
    import os

    monkeypatch.setattr(os, "environ", dict(os.environ))
    assert resident._raw_flags() is None


def test_resident_defaults_enable_exact_product_graph(monkeypatch):
    for name, _ in resident._REQUIRED + resident._PLAN:
        monkeypatch.delenv("FQ_STATEVECTOR_" + name, raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", raising=False)
    monkeypatch.setattr(resident, "_ket_checkpoint_mode", lambda: "none")
    assert resident._parse_flags() == (True, True, True, True, True, True)
    monkeypatch.setenv("FQ_STATEVECTOR_PAIR_LAYERS", "0")
    assert resident._parse_flags() == (False, True, True, True, True, True)


@pytest.mark.parametrize("origin,fast", [(False, False), (False, True), (True, False)])
def test_reservation_requires_origin_and_fast(monkeypatch, origin, fast):
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(resident.dist, "get_backend", lambda: "nccl")
    with pytest.raises(ValueError, match="reserve_output"):
        ResidentCutExecutor(
            None, reserve_output=True, origin_replay=origin, fast_context=fast
        )


def test_reservation_is_consumed_once():
    from types import SimpleNamespace

    h = object.__new__(ResidentCutExecutor)
    h._shape = (1,)
    h._reserve_output = h._fast_context = True
    h._overlap_validation = False
    h._pending = None
    h._allocate = torch.empty
    h.replays = 0
    slot = torch.zeros((), dtype=torch.int64)
    h._ready = lambda **kw: SimpleNamespace(factor_graph=1, cut_destination=slot)
    calls = []
    h._launch = lambda graph, ptr, state: calls.append(state)
    h._result = lambda state: state
    first = h()
    pending = h._pending
    assert slot.item() == pending.data_ptr()
    second = h()
    assert calls[0] is first and calls[1] is None
    assert second is pending and first is not second
    assert h._pending is not pending and slot.item() == h._pending.data_ptr()

    def fail(*args):
        raise RuntimeError("failed replay")

    h._launch = fail
    with pytest.raises(RuntimeError, match="failed replay"):
        h()
    assert h._pending is None


@pytest.mark.parametrize("world", [8, 16])
def test_bound_result_is_independent(world):
    import weakref
    from dataclasses import fields

    from flagquantum import Circuit
    from flagquantum.runtime.executors.statevector.planning import (
        plan_distributed_statevector,
    )

    ir = Circuit(12).ry(0, 0.25).to_ir()
    plan = plan_distributed_statevector(ir, world_size=world, local_world_size=8)
    h = object.__new__(ResidentCutExecutor)
    h._rank = world - 1
    h._fields = {
        f.name: i
        for i, f in enumerate(fields(resident.TorchDistributedStatevectorResult))
        if f.name not in ("shard_state", "kernel_dispatch_evidence")
    }
    h._fields["plan"] = plan
    h._fields["persistent_inter_node_ket_checkpoints"] = ()
    h._decisions = {"example": 3}
    old = h._result(torch.zeros(1, 4096 // world, dtype=torch.complex64))
    ref = weakref.ref(old.shard_state.amplitudes)
    wrap = resident._result_factory(old)
    old.kernel_dispatch_evidence.decisions.clear()
    del old
    assert ref() is None
    first = wrap(torch.ones(1, 4096 // world, dtype=torch.complex64))
    first.shard_state.global_indices.resize_(5)
    first.kernel_dispatch_evidence.decisions.clear()
    state = torch.randn(1, 4096 // world, dtype=torch.complex64)
    second = wrap(state)
    reference = h._result(state)
    for name, value in h._fields.items():
        assert getattr(second, name) is getattr(reference, name)
    assert second.kernel_dispatch_evidence.decisions == h._decisions
    assert second.shard_state.amplitudes is state
    assert second.shard_state.shard is reference.shard_state.shard
    assert second.shard_state.rank == h._rank
    assert second.shard_state.global_indices.numel() == 0
    assert second.shard_state.global_indices.dtype == torch.long
    assert second.shard_state.global_indices.device == state.device


@pytest.mark.parametrize("enabled", [False, True])
def test_single_grad_mode_is_restored(enabled):
    h = object.__new__(ResidentCutExecutor)
    h._single = torch.is_grad_enabled
    with torch.set_grad_enabled(enabled):
        assert h() is False
        assert torch.is_grad_enabled() is enabled


def test_raw_stream_hit_and_miss(monkeypatch):
    from types import SimpleNamespace

    class Stream:
        cuda_stream = 71

    saved = Stream()
    current = Stream()
    current.cuda_stream = 72
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(resident.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(resident, "CUDAStream", Stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(resident, "cuda_stream_is_capturing", lambda device: False)
    monkeypatch.setattr(resident, "_parse_flags", lambda: ())
    h = ResidentCutExecutor(None, fast_context=True)

    def prepare(context):
        h._layers, h._context = SimpleNamespace(), context

    h._prepare = prepare
    calls = []
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda dev: calls.append(dev) or saved
    )
    h._ready(defer=True)
    monkeypatch.setattr(
        torch._C, "_cuda_getCurrentRawStream", lambda dev: 71, raising=False
    )
    h._ready(defer=True)
    assert len(calls) == 1 and h._context[0] is saved
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda dev: calls.append(dev) or current
    )
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda dev: 72)
    h._ready(defer=True)
    assert len(calls) == 2 and h._context[0] is current
    monkeypatch.delattr(torch._C, "_cuda_getCurrentRawStream")
    h._ready(defer=True)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "action", ["valid", "context", "input", "exception", "wrong_stream"]
)
def test_reserved_context_overlap(action):
    from types import SimpleNamespace

    h = object.__new__(ResidentCutExecutor)
    h._overlap_context = h._overlap_validation = h._reserve_output = h._fast_context = (
        True
    )
    h._shape, h._device = (4,), torch.device("cpu")
    h._allocate = lambda shape: torch.empty(shape, dtype=torch.complex64)
    h._pending = original = h._allocate(h._shape)
    h.replays = h.discarded_replays = 0

    def layers(value):
        return SimpleNamespace(
            factor_graph=value, cut_destination=torch.zeros((), dtype=torch.int64)
        )

    h._layers = layers(1)
    h._can_submit_reserved = lambda: action != "wrong_stream"
    events = []

    def ready(defer=False):
        events.append("check")
        if action == "exception":
            raise ValueError("invalid context")
        if action in ("context", "wrong_stream") or not defer:
            h._pending = None
            h._layers = layers(2)
        return h._layers

    def launch(graph, slot, state):
        events.append(graph)
        (original if state is None else state).fill_(graph)

    h._ready, h._launch = ready, launch
    h._matches = lambda current: action != "input"
    h._result = lambda state: state
    if action == "exception":
        with pytest.raises(ValueError, match="invalid context"):
            h()
        assert events == [1, "check"] and h._pending is None
        return
    out = h()
    assert (out is original) == (action == "valid")
    assert torch.all(out == (1 if action == "valid" else 2))
    assert events[:2] == (["check", 2] if action == "wrong_stream" else [1, "check"])
    assert h.discarded_replays == int(action in ("context", "input"))
    assert h.replays == 1


def test_bound_requires_overlap(monkeypatch):
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(resident.dist, "get_backend", lambda: "nccl")
    with pytest.raises(ValueError, match="bind_reserved"):
        ResidentCutExecutor(None, bind_reserved=True)
    with pytest.raises(ValueError, match="origin_workspace"):
        ResidentCutExecutor(None, origin_workspace=True)


@pytest.mark.parametrize(
    "action",
    [
        "valid",
        "group",
        "owner",
        "device",
        "stream",
        "capture",
        "autocast",
        "inference",
        "error",
        "missing",
    ],
)
@pytest.mark.parametrize("owned", [False, True])
def test_prebound_reservation(monkeypatch, action, owned):
    from types import SimpleNamespace

    class Stream:
        cuda_stream = 13

    h = object.__new__(ResidentCutExecutor)
    h._device = torch.device("cuda", 0)
    h._owner = object() if action == "owner" else resident.current_thread()
    h._group = object() if action == "group" else resident.dist.group.WORLD
    h._pending = pending = object()
    monkeypatch.setattr(resident, "CUDAStream", Stream)
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentRawStream",
        lambda d: 14 if action == "stream" else 13,
        raising=False,
    )
    monkeypatch.setattr(
        torch._C, "_cuda_getDevice", lambda: int(action == "device"), raising=False
    )
    if action == "missing":
        monkeypatch.delattr(torch._C, "_cuda_getDevice")
    monkeypatch.setattr(
        resident, "cuda_stream_is_capturing", lambda device: action == "capture"
    )
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda d: action == "autocast")
    monkeypatch.setattr(
        torch, "is_inference_mode_enabled", lambda: action == "inference"
    )
    events = []

    def replay():
        events.append("replay")
        if action == "error":
            raise RuntimeError("graph error")

    origin = Stream()
    event = SimpleNamespace(record=lambda stream: events.append(stream))
    runner = SimpleNamespace(
        graph=SimpleNamespace(replay=replay),
        stream=SimpleNamespace(wait_event=lambda e: events.append(e)),
    )
    h._layers = SimpleNamespace(
        factor_graph=runner, origin_scratch=(1, 2) if owned else None
    )
    bound = h._bind_launch((origin, False), event)
    if action == "missing":
        assert bound is None
    elif action == "error":
        with pytest.raises(RuntimeError, match="graph error"):
            bound(h)
    elif action == "valid":
        assert bound(h) is pending
    else:
        assert bound(h) is None
    if action in ("valid", "error"):
        assert events == (["replay"] if owned else ["replay", origin, event])
        assert h._pending is None
    else:
        assert not events and h._pending is pending


@pytest.mark.parametrize("enabled", [False, True])
def test_streaming_store_option(monkeypatch, enabled):
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(resident.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    options = {"streaming_store": True, "wide_rotations": True} if enabled else {}
    handle = ResidentCutExecutor(None, **options)
    assert handle._streaming_store is enabled
    assert handle._wide_rotations is enabled


def test_bindings_need_origin_workspace(monkeypatch):
    monkeypatch.setattr(resident.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(resident.dist, "get_backend", lambda: "nccl")
    with pytest.raises(ValueError, match="origin_workspace"):
        ResidentCutExecutor(None, cache_destinations=True)


def test_binding_hits_and_failed_eviction():
    class Slot:
        def __init__(self):
            self.writes = []

        def fill_(self, address):
            self.writes.append(address)
            if address < 0:
                raise RuntimeError("slot write failed")

    a, b = Slot(), Slot()
    cache = resident._DestinationBindings([(a, "a"), (b, "b")])
    assert cache.bind(1) == "b"
    assert cache.bind(2) == "a"
    assert cache.bind(1) == "b"
    assert cache.hits == 1 and b.writes == [1]
    with pytest.raises(RuntimeError, match="slot write failed"):
        cache.bind(-1)
    assert list(cache.bound) == [2]
    assert cache.bind(3) == "b"
    assert cache.bind(2) == "a"
    assert cache.bind(4) == "a"
    assert a.writes == [2, 4]
    assert b.writes == [1, -1, 3]


@pytest.mark.parametrize("overlap", [True, False])
def test_fallback_binds_the_actual_pending_tensor(overlap):
    from types import SimpleNamespace

    h = object.__new__(ResidentCutExecutor)
    h._pending = saved = torch.zeros(8, dtype=torch.complex64)
    h._overlap_validation = h._overlap_context = overlap
    h._reserve_output = True
    h._bindings = object()
    h._layers = SimpleNamespace(factor_graph=object(), cut_destination=object())
    h._ready = lambda defer: h._layers
    h._can_submit_reserved = lambda: True
    writes = []
    h._launch = lambda runner, slot, state: writes.append(state)
    h._finish_single = lambda layers, state, defer, reserve: state
    assert h._single() is saved
    assert len(writes) == 1 and writes[0] is saved
    assert h._pending is None
