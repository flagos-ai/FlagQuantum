"""Safety boundaries for reusing product-cut factors across sweeps."""

import sys
from types import ModuleType
from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution import (
    product_graph,
)
from flagquantum.runtime.executors.statevector.sharding.execution.product import (
    _execute,
    _saved_replay,
)


def _fake_writer(monkeypatch):
    calls = []
    module = ModuleType(
        "flagquantum.simulation.statevector.triton.sharding_execution"
    )
    module.write_product = lambda *args, **kwargs: calls.append((args, kwargs))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


def test_factor_cache_requires_explicit_opt_in(monkeypatch):
    sweep = SimpleNamespace(cut_graph=True, full_cut=True)
    monkeypatch.setenv("FQ_STATEVECTOR_CUT_CACHE_FACTORS", "1")
    assert product_graph._cache_factors(sweep)

    sweep.require_product_graph = True
    assert not product_graph._cache_factors(sweep)

    sweep.require_product_graph = False
    monkeypatch.setenv("FQ_STATEVECTOR_CUT_CACHE_FACTORS", "0")
    assert not product_graph._cache_factors(sweep)


def test_saved_replay_rejects_stale_cache_when_switch_is_disabled(monkeypatch):
    layers = SimpleNamespace(
        product_policy=object(),
        cut_destination=object(),
        cut_runs=(),
        factor_graph=None,
        factor_output=object(),
    )
    sweep = SimpleNamespace(
        layers=layers,
        full_cut=True,
        cut_graph=True,
        require_product_graph=False,
    )
    saved = (None, 7, 123)
    monkeypatch.setenv("FQ_STATEVECTOR_CUT_CACHE_FACTORS", "1")
    assert _saved_replay(sweep, saved) is True

    monkeypatch.setenv("FQ_STATEVECTOR_CUT_CACHE_FACTORS", "0")
    assert _saved_replay(sweep, saved) is None

    sweep.require_product_graph = True
    monkeypatch.setenv("FQ_STATEVECTOR_CUT_CACHE_FACTORS", "1")
    assert _saved_replay(sweep, saved) is None


def test_saved_replay_promotes_writer_graph_to_direct_replay():
    factor_output = object()
    writer = object()
    destination = object()
    layers = SimpleNamespace(
        product_policy=object(),
        cut_destination=destination,
        cut_runs=(),
        factor_graph=None,
        factor_output=factor_output,
        cut_writer_graph=writer,
        cut_replays=0,
    )
    sweep = SimpleNamespace(
        layers=layers,
        full_cut=True,
        cut_graph=True,
        require_product_graph=False,
        factor_cache_enabled=True,
        product_plan=object(),
        ir=SimpleNamespace(n_wires=3),
        world_size=1,
        shard_state=SimpleNamespace(
            amplitudes=torch.empty((1, 8), device="cpu", dtype=torch.complex64)
        ),
    )
    layers.cut_accounting = (writer, 7, 123)
    assert _saved_replay(sweep, layers.cut_accounting) is False

    # A completed replay must not rediscover the cache predicate or launch
    # count on every forward call.
    calls = []
    original = product_graph._replay_full
    product_graph._replay_full = lambda *args: calls.append(args)
    try:
        assert _execute(sweep) == (7, 123)
    finally:
        product_graph._replay_full = original
    assert calls == [(layers, writer, destination, sweep.shard_state.amplitudes)]
    assert layers.cut_replays == 1


def test_cached_product_writes_through_pointer_slot(monkeypatch):
    calls = _fake_writer(monkeypatch)
    storage = object()
    slot = object()
    storage_holder = SimpleNamespace(
        cut_destination=slot,
        local_end=False,
        window_sectors=(3, 5),
    )
    sweep = SimpleNamespace(
        product_plan=SimpleNamespace(split=3, paths=4, tail=1),
        world_size=8,
        rank=2,
        ir=SimpleNamespace(n_wires=8),
        layers=storage_holder,
        cut_vector_write=False,
        compact_columns=True,
        packed_complex=False,
        streaming_store=False,
    )
    assert product_graph._write_cached_product(sweep, storage) is storage
    assert calls == [
        (
            (
                storage,
                None,
                2,
                8,
                32,
                8,
                4,
                False,
                slot,
                1,
                False,
                True,
                (3, 5),
            ),
            {},
        )
    ]

    calls.clear()
    storage_holder.local_end = True
    assert product_graph._write_cached_product(sweep, storage) is storage
    assert calls == [
        (
            (storage, None, 0, 8, 4, 1, 4, False, slot),
            {"compact": True, "streaming": False},
        )
    ]


def test_cached_writer_does_not_capture_during_outer_capture(monkeypatch):
    calls = _fake_writer(monkeypatch)
    monkeypatch.setattr(product_graph, "cuda_stream_is_capturing", lambda _: True)
    layers = SimpleNamespace(
        cut_destination=object(),
        cut_writer_graph=None,
        cut_writer_capture_attempted=False,
        local_end=False,
        window_sectors=None,
    )
    sweep = SimpleNamespace(
        layers=layers,
        product_plan=SimpleNamespace(split=3, paths=4, tail=0),
        world_size=8,
        rank=2,
        ir=SimpleNamespace(n_wires=8),
        cut_vector_write=True,
        compact_columns=False,
        packed_complex=False,
        streaming_store=False,
    )
    state = SimpleNamespace(device=torch.device("cpu"))
    assert product_graph._replay_cached_product(sweep, object(), state) == 1
    assert len(calls) == 1
    assert layers.cut_writer_capture_attempted is False


def test_cached_writer_records_capture_refusal_and_falls_back(monkeypatch):
    captured = []
    calls = _fake_writer(monkeypatch)

    def refuse(device, inputs, execute, *, warmed):
        captured.append((device, inputs, execute, warmed))
        return None

    monkeypatch.setattr(product_graph, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(
        "flagquantum.compute.local.pytorch.capture_cuda_graph",
        refuse,
    )
    storage = object()
    slot = object()
    layers = SimpleNamespace(
        cut_destination=slot,
        cut_writer_graph=None,
        cut_writer_capture_attempted=False,
        local_end=False,
        window_sectors=None,
    )
    sweep = SimpleNamespace(
        layers=layers,
        product_plan=SimpleNamespace(split=3, paths=4, tail=0),
        world_size=8,
        rank=2,
        ir=SimpleNamespace(n_wires=8),
        cut_vector_write=True,
        compact_columns=True,
        packed_complex=False,
        streaming_store=False,
    )
    state = SimpleNamespace(device=torch.device("cpu"))
    assert product_graph._replay_cached_product(sweep, storage, state) == 2
    assert layers.cut_writer_capture_attempted is True
    assert layers.cut_writer_graph is None
    assert len(captured) == 1
    device, inputs, execute, warmed = captured[0]
    assert device == torch.device("cpu")
    assert inputs == (storage, slot)
    assert warmed is True
    assert execute() is storage
    assert len(calls) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("requires_graph", [False, True])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.gpu
@pytest.mark.triton
def test_cached_factors_replay_fresh_outputs_bitwise(
    monkeypatch, dtype, requires_graph
):
    from flagquantum.runtime.executors.statevector.sharding.execution.auto_cut import (
        _choose,
        fuse_steps,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.product_graph import (
        execute_product,
    )

    monkeypatch.setenv("FQ_STATEVECTOR_CUT_CACHE_FACTORS", "1")
    circuit = fq.Circuit(20, dtype=dtype)
    for wire in range(20):
        circuit.ry(wire, (wire + 1) / 9)
    for wire in range(2, 7):
        circuit.cx(wire, wire + 1)
    circuit.cx(2, 5)
    circuit.cx(18, 12)
    ir = circuit.to_ir()
    plan = _choose(20, tuple(gate.wires for gate in ir.instructions))
    scalar = torch.float64 if dtype == torch.complex128 else torch.float32
    matrices = []
    for gate in ir.instructions:
        if gate.name == "ry":
            angle = torch.tensor(gate.params["theta"] / 2, dtype=scalar)
            co, si = angle.cos(), angle.sin()
            matrices.append(
                torch.tensor(
                    [[co, -si], [si, co]],
                    device="cuda",
                    dtype=scalar,
                )
            )
        else:
            matrices.append(None)
    layers = SimpleNamespace(
        chain_coefficients=None,
        factor_graph=None,
        factor_output=None,
        cut_writer_graph=None,
        factor_capture_attempted=False,
        factor_warmed=False,
        cut_destination=None,
        cut_replays=0,
        product_policy=object(),
        cut_origin=None,
    )
    sweep = SimpleNamespace(
        ir=ir,
        matrices=matrices,
        product_plan=plan,
        world_size=16,
        layers=layers,
        full_cut=True,
        cut_runs=fuse_steps(plan.steps),
        cut_graph=True,
        cut_vector_write=True,
        pair_layers=False,
        require_product_graph=requires_graph,
        rank=0,
        shard_state=SimpleNamespace(),
    )
    sweep.shard_state.amplitudes = torch.empty(
        (1, (1 << 20) // 16), device="cuda", dtype=dtype
    )
    execute_product(sweep)
    reference = sweep.shard_state.amplitudes.clone()
    if requires_graph:
        assert layers.factor_output is None
        assert layers.factor_graph is None
    else:
        assert layers.factor_output is not None
        assert layers.factor_graph is None

    for _ in range(3):
        sweep.shard_state.amplitudes = torch.empty_like(reference)
        execute_product(sweep)
        torch.testing.assert_close(
            sweep.shard_state.amplitudes,
            reference,
            rtol=0,
            atol=0,
        )
    if requires_graph:
        assert layers.factor_graph is not None
        assert layers.factor_output is None
    else:
        assert layers.factor_graph is None
        assert layers.cut_writer_graph is not None
