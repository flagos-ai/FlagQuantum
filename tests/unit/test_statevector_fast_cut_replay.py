"""Semantic and fallback guards for the bound steady-state cut replay."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from flagquantum.compute.local import pytorch as platform
from flagquantum.runtime.executors.statevector import forward_sweep as fs
from flagquantum.runtime.executors.statevector.kernel_dispatch import (
    KernelDispatchEvidence,
)
from flagquantum.runtime.executors.statevector.sharding.execution import product
from flagquantum.runtime.executors.statevector.sharding.execution import (
    product_graph as graph,
)
from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
    LayerCache,
)

pytestmark = pytest.mark.unit


class ReplaySweep(fs._ShardedForwardSweep):
    """Exercise the real dispatch methods with only the replay state populated."""

    def __init__(self, **fields):
        self._literal_inference = False
        vars(self).update(fields)


class FakeState:
    def __init__(self, pointer: int = 100) -> None:
        self.device = torch.device("cuda", 0)
        self.shape = (1, 64)
        self.pointer = pointer
        self.is_cuda = True
        self.contiguous = True

    def is_contiguous(self) -> bool:
        return self.contiguous

    def data_ptr(self) -> int:
        return self.pointer


class FakeSlot:
    def __init__(self, trace: list) -> None:
        self.device = torch.device("cuda", 0)
        self.trace = trace

    def fill_(self, pointer: int) -> None:
        self.trace.append(("pointer", pointer))


class FakeGraph:
    def __init__(self, trace: list, behavior=None) -> None:
        self.trace = trace
        self.behavior = behavior

    def replay(self) -> None:
        if self.behavior is None:
            self.trace.append("launch")
        else:
            self.behavior()


@pytest.fixture
def env(monkeypatch):
    trace: list = []
    raw = {
        "device": 0,
        "capturing": False,
        "stream": 0x55,
        "fail_at": None,
        "error": None,
    }

    def query(name: str, value):
        if raw["fail_at"] == name and raw["error"] is not None:
            raise raw["error"]
        return value

    core = SimpleNamespace(
        _cuda_getDevice=lambda: query("device", raw["device"]),
        _cuda_isCurrentStreamCapturing=lambda: query("capturing", raw["capturing"]),
        _cuda_getCurrentRawStream=lambda _index: query("stream", raw["stream"]),
    )
    monkeypatch.setattr(platform, "torch", SimpleNamespace(_C=core))

    state = FakeState()
    slot = FakeSlot(trace)
    caller = SimpleNamespace(cuda_stream=0x55)
    event = SimpleNamespace(record=lambda stream: trace.append(("record", stream)))
    runner = SimpleNamespace(
        graph=FakeGraph(trace),
        stream=SimpleNamespace(wait_event=lambda item: trace.append(("wait", item))),
    )
    origin = graph._CutOrigin(runner, slot, 0x55, caller, event, state.pointer)
    accounting = (runner, slot, 3, 64)
    layers = LayerCache(
        product_policy=object(),
        factor_output=object(),
        factor_graph=runner,
        cut_fast_accounting=accounting,
        cut_origin=origin,
        cut_runs=(),
        cut_replays=0,
    )
    result = object()
    sweep = ReplaySweep(
        layers=layers,
        full_cut=True,
        cut_graph=True,
        factor_cache_enabled=True,
        shard_state=SimpleNamespace(amplitudes=state),
        product_plan=SimpleNamespace(tail=0),
        ir=SimpleNamespace(n_wires=9, instructions=(None, None, None)),
        world_size=8,
        rank=0,
        chain_directions=(),
        complex_cut=False,
        kernel_dispatch_evidence=KernelDispatchEvidence(),
        result=result,
        _result=lambda: result,
    )
    return SimpleNamespace(
        trace=trace,
        raw=raw,
        core=core,
        state=state,
        slot=slot,
        caller=caller,
        event=event,
        runner=runner,
        origin=origin,
        accounting=accounting,
        layers=layers,
        sweep=sweep,
        result=result,
    )


def bind(env):
    graph.bind_cut_replay(env.sweep)
    fast = env.sweep._fast_cut_replay
    assert isinstance(fast, graph._FastCutReplay)
    return fast


def next_sweep(env, pointer: int = 100):
    """Build the fresh sweep object used by the next steady-state call."""
    state = FakeState(pointer)
    result = object()
    sweep = ReplaySweep(**vars(env.sweep))
    sweep.shard_state = SimpleNamespace(amplitudes=state)
    sweep.result = result
    sweep._result = lambda: result
    return state, result, sweep


def test_bind_and_steady_replay(env):
    fast = bind(env)
    assert env.sweep.cut_runs is env.layers.cut_runs
    assert fast.run(env.sweep) == (3, 64)
    assert env.trace == ["launch", ("record", env.caller), ("wait", env.event)]
    assert env.layers.cut_replays == 1
    assert env.origin.pointer == 100

    env.trace.clear()
    assert fast.run(env.sweep) == (3, 64)
    assert env.trace == ["launch", ("record", env.caller), ("wait", env.event)]
    assert env.layers.cut_replays == 2


@pytest.mark.parametrize("literal", [False, True])
def test_fast_dispatch_reports_generic_counts(env, literal):
    env.sweep._literal_inference = literal
    bind(env)
    result = env.sweep.run()
    assert result is env.result
    assert env.layers.cut_replays == 1
    assert env.sweep.peak_scratch == 64
    assert env.sweep.local_count == env.sweep.index == 3
    assert sum(env.sweep.kernel_dispatch_evidence.decisions.values()) == 3


def test_independent_sweeps_share_layers_but_bind_their_own_shard(env):
    first = bind(env)
    assert first.run(env.sweep) == (3, 64)
    assert env.layers.cut_replays == 1
    env.trace.clear()

    state, result, sweep = next_sweep(env)
    assert sweep.layers is env.layers
    assert sweep.shard_state.amplitudes is state
    assert state is not env.state

    graph.bind_cut_replay(sweep)
    second = sweep._fast_cut_replay
    assert isinstance(second, graph._FastCutReplay)
    assert second is not first
    assert first.run(sweep) is None
    assert second.run(env.sweep) is None
    assert env.trace == []

    assert second.run(sweep) == (3, 64)
    assert sweep.cut_runs is env.layers.cut_runs
    assert env.layers.cut_replays == 2
    assert env.trace == ["launch", ("record", env.caller), ("wait", env.event)]

    env.trace.clear()
    assert sweep.run() is result
    assert sweep.peak_scratch == 64
    assert sweep.local_count == sweep.index == 3
    assert env.layers.cut_replays == 3
    assert env.trace == ["launch", ("record", env.caller), ("wait", env.event)]


def test_pointer_change_uses_async_writer(env, monkeypatch):
    bind(env)
    writes = []

    def write(slot, pointer, stream):
        writes.append((slot, pointer, stream))
        env.trace.append(("async_write", pointer, stream))
        return True

    monkeypatch.setattr(graph, "cuda_write_pointer_async", write)
    env.state.pointer = 200
    assert bind(env).run(env.sweep) == (3, 64)
    assert writes == [(env.slot, 200, 0x55)]
    assert env.origin.pointer == 200
    assert env.trace == [
        ("async_write", 200, 0x55),
        "launch",
        ("record", env.caller),
        ("wait", env.event),
    ]

    env.trace.clear()
    monkeypatch.setattr(graph, "cuda_write_pointer_async", lambda *args: False)
    env.state.pointer = 201
    assert bind(env).run(env.sweep) == (3, 64)
    assert env.trace == [
        ("pointer", 201),
        "launch",
        ("record", env.caller),
        ("wait", env.event),
    ]
    assert env.origin.pointer == 201


def test_failed_pointer_write_drops_origin_and_raises(env, monkeypatch):
    fast = bind(env)

    def fail(*args):
        raise RuntimeError("write failed")

    monkeypatch.setattr(graph, "cuda_write_pointer_async", fail)
    env.state.pointer = 300
    with pytest.raises(RuntimeError, match="write failed"):
        fast.run(env.sweep)
    assert env.layers.cut_origin is None
    assert env.origin.pointer == 100
    assert env.layers.cut_replays == 0
    assert fast.run(env.sweep) is None
    assert env.trace == []


def test_launch_exception_still_fences(env, monkeypatch):
    def fail():
        raise RuntimeError("launch failed")

    env.runner.graph.behavior = fail
    monkeypatch.setattr(graph, "cuda_write_pointer_async", lambda *args: True)
    fast = bind(env)
    env.state.pointer = 400
    with pytest.raises(RuntimeError, match="launch failed"):
        fast.run(env.sweep)
    assert env.origin.pointer == 400
    assert env.layers.cut_replays == 0
    assert env.trace == [("record", env.caller), ("wait", env.event)]


@pytest.mark.parametrize("missing", ("device", "capturing", "stream"))
def test_bind_requires_raw_cuda_queries(env, monkeypatch, missing):
    attrs = {
        "device": env.core._cuda_getDevice,
        "capturing": env.core._cuda_isCurrentStreamCapturing,
        "stream": env.core._cuda_getCurrentRawStream,
    }
    attrs.pop(missing)
    monkeypatch.setattr(platform, "torch", SimpleNamespace(_C=SimpleNamespace(**attrs)))
    graph.bind_cut_replay(env.sweep)
    assert env.sweep._fast_cut_replay is None


@pytest.mark.parametrize(
    "case",
    (
        "full_cut",
        "cut_graph",
        "factor_cache",
        "policy",
        "factor_output",
        "accounting",
        "origin",
        "cut_runs_missing",
        "runner_mismatch",
        "slot_mismatch",
        "graph_missing",
        "cpu",
        "slot_device",
        "shape",
        "noncontig",
    ),
)
def test_bind_rejects_ineligible_state(env, case):
    if case == "full_cut":
        env.sweep.full_cut = False
    elif case == "cut_graph":
        env.sweep.cut_graph = False
    elif case == "factor_cache":
        env.sweep.factor_cache_enabled = False
    elif case == "policy":
        env.layers.product_policy = None
    elif case == "factor_output":
        env.layers.factor_output = None
    elif case == "accounting":
        env.layers.cut_fast_accounting = None
    elif case == "origin":
        env.layers.cut_origin = None
    elif case == "cut_runs_missing":
        env.layers.cut_runs = None
    elif case == "runner_mismatch":
        env.origin.runner = SimpleNamespace(
            graph=env.runner.graph, stream=env.runner.stream
        )
    elif case == "slot_mismatch":
        env.origin.slot = FakeSlot(env.trace)
    elif case == "graph_missing":
        env.runner.graph = None
    elif case == "cpu":
        env.state.is_cuda = False
    elif case == "slot_device":
        env.slot.device = torch.device("cuda", 1)
    elif case == "shape":
        env.state.shape = (1, 32)
    else:
        env.state.contiguous = False
    graph.bind_cut_replay(env.sweep)
    assert env.sweep._fast_cut_replay is None


@pytest.mark.parametrize(
    "case",
    (
        "layers",
        "state",
        "plan",
        "full_cut",
        "cut_graph",
        "factor_cache",
        "policy",
        "factor_output",
        "accounting",
        "origin_none",
        "cut_runs",
        "graph",
        "cpu",
        "noncontig",
        "shape",
        "device",
        "capturing",
        "stream",
    ),
)
def test_per_call_guards_fall_back_without_launch(env, case):
    fast = bind(env)
    if case == "layers":
        env.sweep.layers = SimpleNamespace(**vars(env.layers))
    elif case == "state":
        env.sweep.shard_state.amplitudes = FakeState()
    elif case == "plan":
        env.sweep.product_plan = SimpleNamespace(tail=0)
    elif case == "full_cut":
        env.sweep.full_cut = False
    elif case == "cut_graph":
        env.sweep.cut_graph = False
    elif case == "factor_cache":
        env.sweep.factor_cache_enabled = False
    elif case == "policy":
        env.layers.product_policy = None
    elif case == "factor_output":
        env.layers.factor_output = None
    elif case == "accounting":
        env.layers.cut_fast_accounting = (env.runner, env.slot, 3, 64)
    elif case == "origin_none":
        env.layers.cut_origin = None
    elif case == "cut_runs":
        env.layers.cut_runs = (("step",),)
    elif case == "graph":
        env.runner.graph = FakeGraph(env.trace)
    elif case == "cpu":
        env.state.is_cuda = False
    elif case == "noncontig":
        env.state.contiguous = False
    elif case == "shape":
        env.state.shape = (1, 32)
    elif case == "device":
        env.raw["device"] = 1
    elif case == "capturing":
        env.raw["capturing"] = True
    else:
        env.raw["stream"] = 0x66
    assert fast.run(env.sweep) is None
    assert env.trace == []
    assert env.layers.cut_replays == 0


@pytest.mark.parametrize(
    ("fail_at", "error"),
    (
        ("device", RuntimeError("no device")),
        ("capturing", TypeError("bad capture query")),
        ("stream", AttributeError("no stream handle")),
    ),
)
def test_raw_query_errors_fall_back_instead_of_raising(env, fail_at, error):
    fast = bind(env)
    env.raw["fail_at"] = fail_at
    env.raw["error"] = error
    assert fast.run(env.sweep) is None
    assert env.trace == []
    env.raw["fail_at"] = None
    assert fast.run(env.sweep) == (3, 64)
    assert env.trace == ["launch", ("record", env.caller), ("wait", env.event)]


def test_transient_device_and_capture_state_recovers(env):
    fast = bind(env)
    env.raw["device"] = 1
    assert fast.run(env.sweep) is None
    env.raw["device"] = 0
    env.raw["capturing"] = True
    assert fast.run(env.sweep) is None
    env.raw["capturing"] = False
    assert fast.run(env.sweep) == (3, 64)
    assert env.layers.cut_replays == 1


def test_fallback_rebinds_after_generic_restores_origin(env, monkeypatch):
    fast = bind(env)
    calls = []

    def generic_run(sweep):
        calls.append(env.raw["capturing"])
        if env.raw["capturing"]:
            sweep.layers.cut_origin = None
        else:
            sweep.layers.cut_origin = graph._CutOrigin(
                env.runner,
                env.slot,
                0x55,
                env.caller,
                env.event,
                env.state.pointer,
            )

    monkeypatch.setattr(product, "run", generic_run)
    env.raw["capturing"] = True
    assert env.sweep.run() is env.result
    assert env.sweep._fast_cut_replay is fast
    assert env.layers.cut_origin is None

    env.raw["capturing"] = False
    assert env.sweep.run() is env.result
    assert env.sweep._fast_cut_replay is not fast
    rebound = env.sweep._fast_cut_replay
    assert isinstance(rebound, graph._FastCutReplay)

    env.trace.clear()
    assert env.sweep.run() is env.result
    assert env.trace == ["launch", ("record", env.caller), ("wait", env.event)]
    assert calls == [True, False]
