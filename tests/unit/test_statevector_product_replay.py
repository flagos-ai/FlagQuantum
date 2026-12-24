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


def _guards(monkeypatch, *, capturing=False):
    monkeypatch.setattr(product_graph, "cuda_current_device", lambda: 0)
    monkeypatch.setattr(
        product_graph, "cuda_stream_is_capturing", lambda device: capturing
    )


@pytest.mark.parametrize("written", [True, False])
def test_replay_full_reuses_saved_stream_and_orders_failure_safely(
    monkeypatch, written
):
    events = []
    runner = _runner(events)
    slot = _Slot(events)
    state = _State()
    caller = object()
    event = _Event(events)
    layers = SimpleNamespace(
        product_policy=object(),
        cut_origin=(runner, slot, 0x55, caller, event),
    )
    _guards(monkeypatch)
    monkeypatch.setattr(product_graph, "cuda_current_stream_handle", lambda d: 0x55)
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
    assert layers.cut_origin == (runner, slot, 0x55, caller, event)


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
    assert layers.cut_origin == (runner, slot, 0x77, caller, event)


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
    layers = SimpleNamespace(
        product_policy=object(),
        cut_origin=(runner, slot, 0x55, object(), object()),
    )
    monkeypatch.setattr(product_graph, "cuda_current_device", lambda: current_device)
    monkeypatch.setattr(
        product_graph, "cuda_stream_is_capturing", lambda device: capturing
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
