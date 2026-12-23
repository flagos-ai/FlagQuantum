"""Exercise the public sweep's preparation cache without allocating a GPU."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution import (
    auto_cut,
    cache,
    layers,
    product,
    product_policy,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def prepared(monkeypatch):
    for key in product_policy._KEYS:
        monkeypatch.delenv(key.decode(), raising=False)
    for key in ("AUTO_CUT", "CUT_GRAPH", "CUT_FULL_GRAPH", "PAIR_LAYERS"):
        monkeypatch.setenv("FQ_STATEVECTOR_" + key, "1")
    monkeypatch.setattr(cache, "cuda_current_stream", lambda _: 17)
    monkeypatch.setattr(cache, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(product, "recent", SimpleNamespace(entry=None))
    circuit = fq.Circuit(24)
    for q in range(24):
        circuit.ry(q, (q + 1) / 32)
    for q in range(23):
        circuit.cx(q, q + 1)
    ir = circuit.to_ir()

    def make():
        return SimpleNamespace(
            auto_layout=True,
            ir=ir,
            process_group=None,
            resolved_device=torch.device("cuda", 0),
            dtype=torch.complex64,
            world_size=16,
            local_world_size=8,
            rank=2,
            persistent_wire_layout=False,
            wire_layout="canonical",
        )

    with torch.no_grad():
        obj = make()
        key, fast, _ = product.configure(obj, True, False)
        assert key is not None and fast and obj.full_cut
        snapshot = auto_cut.ProductSnapshot.create(ir, obj.product_plan, key[0])
        assert snapshot is not None
        state = layers.LayerCache(cut_snapshot=snapshot)
        product.recent.entry = (key, SimpleNamespace(layers=state))
        assert product.configure(make(), True, False)[0] == key
        yield make, state


def test_portable_settings(monkeypatch, prepared):
    make, _ = prepared
    monkeypatch.setattr(os, "environ", dict(os.environ))
    assert product_policy.signature(make()) is None
    assert product.configure(make(), True, False) == product._configure(
        make(), True, False
    )


@pytest.mark.skipif(
    sys.implementation.name != "cpython" or os.name != "posix",
    reason="requires CPython POSIX",
)
@pytest.mark.parametrize(
    "key",
    [
        *[name.decode() for name in product_policy._KEYS],
        "stream",
        "input",
        "metadata",
        "rank",
        "capture",
    ],
)
def test_live_settings(monkeypatch, prepared, key):
    make, state = prepared
    assert state.product_policy is not None
    with patch.object(product, "_configure", wraps=product._configure) as parse:
        product.configure(make(), True, False)
        assert parse.call_count == 0
        obj = make()
        if key == "stream":
            monkeypatch.setattr(cache, "cuda_current_stream", lambda _: 18)
        elif key == "capture":
            monkeypatch.setattr(cache, "cuda_stream_is_capturing", lambda _: True)
        elif key == "rank":
            obj.rank = 3
        elif key == "input":
            monkeypatch.setitem(obj.ir.instructions[0].params, "theta", 1.125)
        elif key == "metadata":
            monkeypatch.setitem(obj.ir.metadata, "changed", True)
        elif key == "FQ_STATEVECTOR_HIERARCHICAL_CROSS_DTYPE":
            current = os.getenv(key)
            value = "bfloat16" if current == "float16" else "float16"
            monkeypatch.setenv(key, value)
        else:
            value = "0" if os.getenv(key) == "1" else "1"
            monkeypatch.setenv(key, value)
        actual = product.configure(obj, True, False)
        assert parse.call_count == 1
        other = make()
        other.rank = obj.rank
        assert actual == parse(other, True, False)
        assert vars(obj) == vars(other)


@pytest.mark.parametrize("value", ("NaN", "-1", "0"))
def test_bad_block_size_after_replay(monkeypatch, prepared, value):
    make, _ = prepared
    original = product.configure(make(), True, False)
    with monkeypatch.context() as m:
        m.setenv("FQ_STATEVECTOR_HIERARCHICAL_INT8_BLOCK_SIZE", value)
        with pytest.raises(ValueError, match="positive integer"):
            product.configure(make(), True, False)
    assert product.configure(make(), True, False) == original


@pytest.mark.parametrize(
    "change",
    (
        "different_ir",
        "process_group",
        "layout",
        "no_full_graph",
        "resident",
        "grad",
        "inference",
        "dtype",
        "world",
        "local_world",
        "device",
        "default_dtype",
        "runtime",
    ),
)
def test_context_change_matches_normal_preparation(monkeypatch, prepared, change):
    from contextlib import ExitStack
    from dataclasses import replace

    make, _ = prepared
    first = product.configure(make(), True, False)
    with ExitStack() as stack:
        m = stack.enter_context(monkeypatch.context())
        obj = make()
        if change == "different_ir":
            obj.ir = replace(obj.ir)
        elif change == "process_group":
            obj.process_group = object()
        elif change == "layout":
            obj.auto_layout = False
        elif change == "grad":
            stack.enter_context(torch.enable_grad())
        elif change == "inference":
            stack.enter_context(torch.inference_mode())
        elif change == "dtype":
            obj.dtype = torch.complex128
        elif change == "world":
            obj.world_size = 8
        elif change == "local_world":
            obj.local_world_size = 4
        elif change == "device":
            obj.resolved_device = torch.device("cuda", 1)
        elif change == "default_dtype":
            m.setattr(torch, "get_default_dtype", lambda: torch.float64)
        elif change == "runtime":
            runtime = object()
            m.setattr(cache, "get_runtime_config", lambda: runtime)
        args = (change != "no_full_graph", change == "resident")
        other = SimpleNamespace(**vars(obj))
        expected = product._configure(other, *args)
        with patch.object(product, "_configure", wraps=product._configure) as parse:
            actual = product.configure(obj, *args)
            assert parse.call_count == 1
        assert actual == expected
        assert vars(obj) == vars(other)
    assert product.configure(make(), True, False) == first
