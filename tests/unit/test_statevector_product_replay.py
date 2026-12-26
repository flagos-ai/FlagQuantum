"""Ordering and fallback checks for captured statevector product replays."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.statevector.sharding.execution import (
    product,
    product_graph,
)

pytestmark = pytest.mark.unit


class _Slot:
    def __init__(self, events, *, pointer=0x2000):
        self._pointer = pointer
        self.device = torch.device("cuda", 0)
        self.events = events

    def data_ptr(self):
        return self._pointer

    def fill_(self, value):
        self.events.append(("fill", value))


class _State:
    is_cuda = True
    device = torch.device("cuda", 0)

    def __init__(self, pointer=0x1234):
        self._pointer = pointer

    def data_ptr(self):
        return self._pointer


class _Event:
    def __init__(self, events):
        self.events = events

    def record(self, stream):
        self.events.append(("record", stream))


class _PrivateStream:
    def __init__(self, events):
        self.events = events

    def wait_event(self, event):
        self.events.append(("wait", event))


class _Graph:
    def __init__(self, events):
        self.events = events

    def replay(self):
        self.events.append("replay")


def _runner(events):
    return SimpleNamespace(
        graph=_Graph(events),
        stream=_PrivateStream(events),
    )


def _origin(runner, slot, stream, caller, event, pointer):
    return product_graph._CutOrigin(runner, slot, stream, caller, event, pointer)


def _guards(monkeypatch, *, capturing=False, device=0, stream=0x55):
    monkeypatch.setattr(
        product_graph,
        "cuda_replay_stream_state",
        lambda _: (device, capturing, stream),
    )


@pytest.mark.parametrize("written", [True, False])
def test_replay_full_rebinds_changed_pointer_on_saved_stream(monkeypatch, written):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    state = _State(pointer=0x1234)
    caller = object()
    event = _Event(events)
    layers = SimpleNamespace(
        product_policy=object(),
        cut_origin=_origin(runner, slot, 0x55, caller, event, 0x2000),
    )
    _guards(monkeypatch)
    monkeypatch.setattr(
        product_graph,
        "cuda_current_stream",
        lambda device: pytest.fail("hot replay must not construct a stream"),
    )
    writes = []

    def write(destination, pointer, handle):
        writes.append((destination, pointer, handle))
        return written

    monkeypatch.setattr(product_graph, "cuda_write_pointer_async", write)
    product_graph._replay_full(layers, runner, slot, state)
    assert writes == [(slot, 0x1234, 0x55)]
    expected = ["replay", ("record", caller), ("wait", event)]
    if not written:
        expected.insert(0, ("fill", 0x1234))
    assert events == expected
    assert layers.cut_origin is not None
    assert layers.cut_origin.runner is runner
    assert layers.cut_origin.slot is slot
    assert layers.cut_origin.stream == 0x55
    assert layers.cut_origin.caller is caller
    assert layers.cut_origin.event is event
    assert layers.cut_origin.pointer == 0x1234


def test_replay_full_skips_pointer_write_when_pointer_is_unchanged(monkeypatch):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    state = _State(pointer=0x2000)
    caller = object()
    event = _Event(events)
    origin = _origin(runner, slot, 0x55, caller, event, 0x2000)
    layers = SimpleNamespace(product_policy=object(), cut_origin=origin)
    _guards(monkeypatch)
    monkeypatch.setattr(
        product_graph,
        "cuda_write_pointer_async",
        lambda *args: pytest.fail("an unchanged pointer must not be rewritten"),
    )
    product_graph._replay_full(layers, runner, slot, state)
    assert events == ["replay", ("record", caller), ("wait", event)]
    assert layers.cut_origin is origin


def test_replay_full_invalidates_origin_when_pointer_write_raises(monkeypatch):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    state = _State(pointer=0x1234)
    caller = object()
    event = _Event(events)
    layers = SimpleNamespace(
        product_policy=object(),
        cut_origin=_origin(runner, slot, 0x55, caller, event, 0x2000),
    )
    _guards(monkeypatch)

    def write(destination, pointer, handle):
        raise RuntimeError("pointer write failed")

    monkeypatch.setattr(product_graph, "cuda_write_pointer_async", write)
    with pytest.raises(RuntimeError, match="pointer write failed"):
        product_graph._replay_full(layers, runner, slot, state)
    assert layers.cut_origin is None
    assert events == []


def test_replay_full_invalidates_origin_when_pointer_fill_raises(monkeypatch):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    state = _State(pointer=0x1234)
    caller = object()
    event = _Event(events)
    layers = SimpleNamespace(
        product_policy=object(),
        cut_origin=_origin(runner, slot, 0x55, caller, event, 0x2000),
    )
    _guards(monkeypatch)
    monkeypatch.setattr(product_graph, "cuda_write_pointer_async", lambda *args: False)

    def fill(value):
        raise RuntimeError("pointer fill failed")

    monkeypatch.setattr(slot, "fill_", fill)
    with pytest.raises(RuntimeError, match="pointer fill failed"):
        product_graph._replay_full(layers, runner, slot, state)
    assert layers.cut_origin is None
    assert events == []


def test_replay_full_records_raw_handle_after_first_launch(monkeypatch):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    state = _State()
    caller = SimpleNamespace(cuda_stream=0x77)
    event = _Event(events)
    layers = SimpleNamespace(product_policy=object(), cut_origin=None)
    _guards(monkeypatch)
    calls = []

    def replay_to(graph, destination, value):
        calls.append(("private", graph, destination, value))

    monkeypatch.setattr(product_graph, "_replay_to", replay_to)
    monkeypatch.setattr(
        product_graph,
        "cuda_current_stream",
        lambda device: calls.append(("stream", device)) or caller,
    )
    monkeypatch.setattr(
        product_graph.CUDAPlatformRuntime,
        "event",
        lambda self, device: calls.append(("event", device)) or event,
    )
    product_graph._replay_full(layers, runner, slot, state)
    assert calls == [
        ("private", runner, slot, state),
        ("stream", state.device),
        ("event", state.device),
    ]
    origin = layers.cut_origin
    assert isinstance(origin, product_graph._CutOrigin)
    assert origin.runner is runner
    assert origin.slot is slot
    assert origin.stream == 0x77
    assert origin.caller is caller
    assert origin.event is event
    assert origin.pointer == 0x1234


@pytest.mark.parametrize(
    "current_device,capturing",
    [(1, False), (0, True)],
)
def test_replay_full_private_path_clears_unusable_origin(
    monkeypatch, current_device, capturing
):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    caller = object()
    event = _Event(events)
    layers = SimpleNamespace(
        product_policy=object(),
        cut_origin=_origin(runner, slot, 0x55, caller, event, 0x2000),
    )
    monkeypatch.setattr(
        product_graph,
        "cuda_replay_stream_state",
        lambda _: (current_device, capturing, 0x55),
    )
    calls = []
    monkeypatch.setattr(
        product_graph,
        "_replay_to",
        lambda *args: calls.append(("private", *args)),
    )
    state = _State()
    product_graph._replay_full(layers, runner, slot, state)
    assert calls == [("private", runner, slot, state)]
    assert layers.cut_origin is None


def test_hot_replay_performs_one_guard_check_and_launch(monkeypatch):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    state = _State(pointer=0x2000)
    caller = object()
    event = _Event(events)
    layers = SimpleNamespace(
        product_policy=object(),
        cut_origin=_origin(runner, slot, 0x55, caller, event, 0x2000),
    )
    guard_calls = []
    monkeypatch.setattr(
        product_graph,
        "cuda_replay_stream_state",
        lambda device: guard_calls.append(device) or (0, False, 0x55),
    )
    pointer_calls = []
    original_pointer = state.data_ptr

    def pointer():
        pointer_calls.append("pointer")
        return original_pointer()

    state.data_ptr = pointer
    launch_calls = []
    original_replay = runner.graph.replay

    def replay():
        launch_calls.append("replay")
        original_replay()

    runner.graph.replay = replay
    product_graph._replay_full(layers, runner, slot, state)
    assert guard_calls == [state.device]
    assert pointer_calls == ["pointer"]
    assert launch_calls == ["replay"]
    assert events == ["replay", ("record", caller), ("wait", event)]


def test_execute_replays_promoted_writer_without_rediscovering_plan(monkeypatch):
    runner = object()
    slot = object()
    state = SimpleNamespace(
        shape=(1, 1 << 24),
        is_contiguous=lambda: True,
    )
    layers = SimpleNamespace(
        cut_fast_accounting=(runner, slot, 3, 17),
        product_policy=object(),
        factor_output=object(),
        cut_runs=((),),
        cut_replays=4,
    )
    sweep = SimpleNamespace(
        product_plan=object(),
        full_cut=True,
        cut_graph=True,
        factor_cache_enabled=True,
        layers=layers,
        shard_state=SimpleNamespace(amplitudes=state),
        ir=SimpleNamespace(n_wires=27),
        world_size=8,
    )
    replays = []
    monkeypatch.setattr(
        product_graph,
        "_replay_full",
        lambda *args: replays.append(args),
    )
    monkeypatch.setattr(
        product,
        "_saved_replay",
        lambda *args: pytest.fail("promoted writer must not rediscover its plan"),
    )

    assert product._execute(sweep) == (3, 17)
    assert replays == [(layers, runner, slot, state)]
    assert sweep.cut_runs is layers.cut_runs
    assert layers.cut_replays == 5


@pytest.mark.parametrize(
    "guard",
    ["full_cut", "cut_graph", "factor_cache_enabled"],
)
def test_execute_keeps_capture_guards_before_writer_fast_path(monkeypatch, guard):
    runner = object()
    layer_values = {
        "cut_fast_accounting": (runner, object(), 3, 17),
        "cut_accounting": None,
        "product_policy": object(),
        "factor_output": object(),
        "cut_runs": (),
        "cut_replays": 4,
    }
    layers = SimpleNamespace(**layer_values)
    sweep_values = {
        "product_plan": object(),
        "full_cut": True,
        "cut_graph": True,
        "factor_cache_enabled": True,
        "layers": layers,
        "shard_state": SimpleNamespace(amplitudes=object()),
        "ir": SimpleNamespace(n_wires=27),
        "world_size": 8,
    }
    sweep_values[guard] = False
    sweep = SimpleNamespace(**sweep_values)
    monkeypatch.setattr(
        product_graph,
        "_replay_full",
        lambda *args: pytest.fail("a disabled capture guard must block the fast path"),
    )
    monkeypatch.setattr(
        product,
        "_saved_replay",
        lambda *args: (_ for _ in ()).throw(RuntimeError("normal path")),
    )

    with pytest.raises(RuntimeError, match="normal path"):
        product._execute(sweep)
