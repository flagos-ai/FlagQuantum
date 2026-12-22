"""Test final-column routing for ordinary and explicitly configured graphs."""

from types import SimpleNamespace

import pytest
import torch

from flagquantum.runtime.executors.statevector.sharding.execution import product_graph
from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import Cut
from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
    LayerCache,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("world", (4, 8, 16))
@pytest.mark.parametrize("full", (False, True))
@pytest.mark.parametrize("paired", (False, True))
@pytest.mark.parametrize("enabled", (False, True))
def test_public_local_end(world, full, paired, enabled):
    sweep = SimpleNamespace(world_size=world, full_cut=full, pair_layers=enabled)
    assert product_graph._rank_local_end(sweep, paired) is (
        full and paired and enabled and world in (8, 16)
    )


@pytest.mark.parametrize("local", (True, False))
@pytest.mark.parametrize("compact", (True, False))
def test_explicit_local_end(local, compact):
    sweep = SimpleNamespace(
        world_size=8,
        full_cut=True,
        pair_layers=True,
        local_end=local,
        compact_columns=compact,
    )
    assert product_graph._rank_local_end(sweep, True) is (local and compact)


@pytest.mark.triton
@pytest.mark.parametrize("world", (8, 16))
@pytest.mark.parametrize("paths", (4, 16))
def test_local_end_call(monkeypatch, world, paths):
    pytest.importorskip("triton")
    from flagquantum.simulation.kernels.triton.statevector.sharding import (
        chain_cut,
        layer_pair,
    )

    stages = ((1, 0, 0, 0, 0),) * 4
    monkeypatch.setattr(layer_pair, "schedule", lambda *args: stages)
    calls = []

    def local(*args, **kwargs):
        calls.append((args, kwargs))
        return torch.empty(0)

    monkeypatch.setattr(chain_cut, "_local_product", local)
    layers = LayerCache(chain_coefficients=torch.ones((1, 4)))
    state = torch.empty((1, (1 << 20) // world), dtype=torch.complex64)
    sweep = SimpleNamespace(
        product_plan=Cut(10, paths, ()),
        shard_state=SimpleNamespace(amplitudes=state),
        layers=layers,
        ir=SimpleNamespace(n_wires=20),
        world_size=world,
        rank=world - 1,
        cut_graph=False,
        full_cut=True,
        pair_layers=True,
        cut_vector_write=paths == 4,
    )
    launches, _ = product_graph.execute_product(sweep)
    assert launches == 9 and layers.local_end and len(calls) == 1
    args, kwargs = calls[0]
    assert args[1] is stages
    assert args[3:9] == (paths, 1024, 1024, world - 1, world, paths == 4)
    assert args[9] is layers.cut_destination
    assert args[9].item() == state.data_ptr()
    assert kwargs == dict(scratch=None, streaming=True, wide=True)
