"""Check the stream and storage ordering of full product graph launches."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.statevector.sharding.execution import (
    product_graph as graph,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def launch(monkeypatch):
    trace = []
    device = torch.device("cuda", 0)
    caller = SimpleNamespace(cuda_stream=0x55)
    event = SimpleNamespace(record=lambda stream: trace.append(("record", stream)))
    runner = SimpleNamespace(
        graph=SimpleNamespace(replay=lambda: trace.append("launch")),
        stream=SimpleNamespace(wait_event=lambda e: trace.append(("wait", e))),
    )
    layers = SimpleNamespace(product_policy=object(), cut_origin=None)
    slot = SimpleNamespace(device=device, fill_=lambda p: trace.append(("pointer", p)))
    state = SimpleNamespace(is_cuda=True, device=device, data_ptr=lambda: 23)
    monkeypatch.setattr(graph, "_replay_to", lambda *args: trace.append("private"))
    monkeypatch.setattr(graph, "cuda_current_stream", lambda _: caller)
    monkeypatch.setattr(
        graph, "cuda_replay_stream_state", lambda _: (0, False, caller.cuda_stream)
    )
    monkeypatch.setattr(
        graph, "cuda_write_pointer_async", lambda slot, pointer, handle: False
    )
    monkeypatch.setattr(graph.CUDAPlatformRuntime, "event", lambda self, _: event)
    graph._replay_full(layers, runner, slot, state)
    assert trace == ["private"]
    assert isinstance(layers.cut_origin, graph._CutOrigin)
    assert layers.cut_origin.pointer == 23
    assert layers.cut_origin.stream == caller.cuda_stream
    trace.clear()
    return layers, runner, slot, state, trace, caller, event


def test_replay_binds_fresh_output(launch):
    layers, runner, slot, state, trace, caller, event = launch
    for ptr in (31, 37):
        state.data_ptr = lambda ptr=ptr: ptr
        graph._replay_full(layers, runner, slot, state)
        assert trace == [
            ("pointer", ptr),
            "launch",
            ("record", caller),
            ("wait", event),
        ]
        assert layers.cut_origin.pointer == ptr
        trace.clear()


def test_replay_fences_failed_launch(launch):
    layers, runner, slot, state, trace, caller, event = launch
    state.data_ptr = lambda: 47

    def fail():
        raise RuntimeError("launch failed")

    runner.graph.replay = fail
    with pytest.raises(RuntimeError, match="launch failed"):
        graph._replay_full(layers, runner, slot, state)
    assert trace == [("pointer", 47), ("record", caller), ("wait", event)]


def test_replay_fences_failed_launch_without_pointer_write(launch):
    layers, runner, slot, state, trace, caller, event = launch

    def fail():
        raise RuntimeError("launch failed")

    runner.graph.replay = fail
    with pytest.raises(RuntimeError, match="launch failed"):
        graph._replay_full(layers, runner, slot, state)
    assert trace == [("record", caller), ("wait", event)]


@pytest.mark.parametrize(
    "case",
    ("slot", "runner", "stream", "device", "capture", "policy", "cpu", "slot_device"),
)
def test_replay_rechecks_ownership(launch, monkeypatch, case):
    layers, runner, slot, state, trace, _, _ = launch
    stream_state = (0, False, 0x55)
    if case == "slot":
        slot = SimpleNamespace(**vars(slot))
    elif case == "runner":
        runner = SimpleNamespace(**vars(runner))
    elif case == "stream":
        stream_state = (0, False, 0x66)
    elif case == "device":
        stream_state = (1, False, 0x55)
    elif case == "capture":
        stream_state = (0, True, 0)
    elif case == "policy":
        layers.product_policy = None
    elif case == "cpu":
        state.is_cuda = False
    else:
        slot.device = torch.device("cuda", 1)
    monkeypatch.setattr(graph, "cuda_replay_stream_state", lambda _: stream_state)
    graph._replay_full(layers, runner, slot, state)
    assert trace == ["private"]
    if case in ("slot", "runner", "stream"):
        assert isinstance(layers.cut_origin, graph._CutOrigin)
    else:
        assert layers.cut_origin is None


@pytest.mark.parametrize("case", ["policy", "cpu", "slot_device"])
def test_replay_skips_cuda_state_for_static_or_device_rejects(
    launch, monkeypatch, case
):
    layers, runner, slot, state, trace, _, _ = launch
    if case == "policy":
        del layers.product_policy
    elif case == "cpu":
        state.is_cuda = False
    else:
        slot.device = torch.device("cuda", 1)
    monkeypatch.setattr(
        graph,
        "cuda_replay_stream_state",
        lambda _: pytest.fail("rejected inputs must not query CUDA stream state"),
    )
    graph._replay_full(layers, runner, slot, state)
    assert trace == ["private"]
    assert layers.cut_origin is None
