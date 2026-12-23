"""Graph replay must retain fresh outputs and accurate execution counters."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.statevector.sharding.execution import product
from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
    LayerCache,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def prepared(monkeypatch):
    layers = LayerCache()
    layers.factor_graph = object()
    layers.product_policy = object()
    layers.cut_destination = torch.tensor(0)
    layers.cut_runs = ()
    sweep = SimpleNamespace(
        product_plan=object(),
        full_cut=True,
        cut_graph=True,
        layers=layers,
        world_size=8,
        ir=SimpleNamespace(n_wires=10),
        shard_state=SimpleNamespace(amplitudes=torch.empty(1, 128)),
    )
    trace = []

    def bind(cache, runner, slot, state):
        assert cache is layers and runner is layers.factor_graph
        assert slot is layers.cut_destination
        trace.append(state)

    monkeypatch.setattr(product.product_graph, "_replay_full", bind)
    monkeypatch.setattr(product.product_graph, "execute_product", lambda _: (9, 112))
    assert product._execute(sweep) == (9, 112)
    monkeypatch.setattr(product.product_graph, "execute_product", lambda _: (10, 224))
    return sweep, trace


def test_replay_accounting(prepared):
    sweep, trace = prepared
    for i in range(2):
        output = torch.empty(1, 128)
        sweep.shard_state.amplitudes = output
        assert product._execute(sweep) == (9, 112)
        assert trace[i] is output
        assert sweep.layers.cut_replays == i + 1
    assert trace[0] is not trace[1]


@pytest.mark.parametrize("change", ["runner", "policy", "full", "graph", "slot"])
def test_changed_replay_context(prepared, change):
    sweep, trace = prepared
    if change == "runner":
        sweep.layers.factor_graph = object()
    elif change == "policy":
        sweep.layers.product_policy = None
    elif change == "full":
        sweep.full_cut = False
    elif change == "slot":
        sweep.layers.cut_destination = None
    else:
        sweep.cut_graph = False
    assert product._execute(sweep) == (10, 224)
    assert not trace and sweep.layers.cut_replays == 0


@pytest.mark.parametrize("state", [torch.empty(1, 64), torch.empty(1, 256)[:, ::2]])
def test_invalid_output_rejected_before_replay(prepared, state):
    sweep, trace = prepared
    sweep.shard_state.amplitudes = state
    with pytest.raises(AssertionError):
        product._execute(sweep)
    assert not trace and sweep.layers.cut_replays == 0
