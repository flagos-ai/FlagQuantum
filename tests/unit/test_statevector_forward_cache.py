"""The distributed sweep can only reuse preparations with identical semantics."""

from dataclasses import replace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector.sharding.execution import cache

pytestmark = pytest.mark.unit


def test_literal_key_tracks_mutable_ir_and_signed_zero():
    ir = fq.Circuit(3).ry(0, 0.0).cx(0, 2).to_ir()
    key = cache.static_program_key(ir)
    assert key is not None
    assert cache.static_program_key(fq.Circuit(3).ry(0, 0.0).cx(0, 2).to_ir()) == key
    assert cache.static_program_key(fq.Circuit(3).ry(0, 0.0).cx(0, 1).to_ir()) != key
    ir.instructions[0].params["theta"] = -0.0
    assert cache.static_program_key(ir) != key
    ir.instructions[0].params["theta"] = torch.tensor(0.0)
    assert cache.static_program_key(ir) is None
    assert (
        cache.static_program_key(
            replace(
                ir, instructions=(replace(ir.instructions[1], metadata={"tag": 1}),)
            )
        )
        is None
    )


@torch.no_grad()
def test_cache_checks_live_stream_layout_and_execution_mode(monkeypatch):
    ir = fq.Circuit(4).h(1).to_ir()
    monkeypatch.delenv("FQ_STATEVECTOR_PLAN_CACHE", raising=False)
    monkeypatch.setattr(cache, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(cache, "cuda_current_stream", lambda _: 1)

    def key(world=2, persistent=False, layout="canonical"):
        return cache.preparation_key(
            ir, torch.device("cuda:0"), torch.complex64, world, 2, persistent, layout
        )

    original = key()
    assert original is not None
    assert key(1) is None
    assert key(4) != original and key(persistent=True) != original
    assert key(layout="communication_aware") is None
    with torch.enable_grad():
        assert key() is None
    monkeypatch.setattr(cache, "cuda_current_stream", lambda _: 2)
    assert key() != original
    with monkeypatch.context() as changed:
        changed.setattr(cache, "cuda_stream_is_capturing", lambda _: True)
        assert key() is None
    monkeypatch.setenv("FQ_STATEVECTOR_PLAN_CACHE", "0")
    assert key() is None


@pytest.fixture
def cpu_sweep(monkeypatch):
    from flagquantum.runtime.executors.statevector import forward_sweep
    from flagquantum.simulation import matrices

    monkeypatch.delitem(vars(matrices), "GATE_MAT_DICT", raising=False)
    monkeypatch.delenv("FQ_STATEVECTOR_PLAN_CACHE", raising=False)
    monkeypatch.setattr(cache.recent, "cpu", None)
    monkeypatch.setattr(forward_sweep, "_collective_world_size", lambda group: 2)
    monkeypatch.setattr(forward_sweep, "_collective_rank", lambda group: 0)

    def prepare(ir, **kwargs):
        return forward_sweep._ShardedForwardSweep(
            ir, device="cpu", infer_literals=True, local_world_size=2, **kwargs
        )

    return prepare


def test_cpu_preparation_reuses_only_immutable_inputs(cpu_sweep):
    ir = fq.Circuit(5).ry(0, 0.31).ry(1, -0.61).cx(1, 0).to_ir()
    first = cpu_sweep(ir)
    saved = first.run().shard_state.amplitudes
    snapshot = saved.clone()
    again = cpu_sweep(ir, exchange_buffer_bytes=128, compact_index_threshold=1)
    assert first.matrices is again.matrices
    assert first.validation is again.validation
    assert first.exchange_workspace is not again.exchange_workspace
    assert saved.data_ptr() != again.shard_state.amplitudes.data_ptr()
    torch.testing.assert_close(again.run().shard_state.amplitudes, snapshot)
    ir.instructions[0].params["theta"] = 0.71
    changed = cpu_sweep(ir)
    assert changed.matrices is not first.matrices
    assert changed.plan is first.plan
    assert changed.validation is first.validation
    different = cpu_sweep(fq.Circuit(5).ry(2, 0.71).ry(1, -0.61).cx(1, 0).to_ir())
    assert different.plan is not first.plan
    assert different.validation is not first.validation
    expected = fq.Circuit(5).ry(0, 0.71).ry(1, -0.61).cx(1, 0).state()
    torch.testing.assert_close(changed.run().shard_state.amplitudes, expected[:, ::2])
    torch.testing.assert_close(saved, snapshot)
    assert cpu_sweep(ir, dtype=torch.complex128).matrices[0].dtype == torch.complex128
    assert cpu_sweep(ir).matrices is not changed.matrices


def test_cpu_cache_checks_topology_modes_and_registry(cpu_sweep, monkeypatch):
    from flagquantum.simulation import matrices
    from flagquantum.simulation.gate_matrix import _parameter_batch_window

    ir = fq.Circuit(5).ry(0, 0.31).ry(1, -0.61).to_ir()
    first = cpu_sweep(ir)

    def key(world=2, local=2):
        return cache.cpu_preparation_key(
            ir, torch.device("cpu"), torch.complex64, world, local
        )

    assert key() == cache.recent.cpu.key
    assert key() != key(4) != key(4, 4)
    assert key(1, 1) is None
    with torch.inference_mode():
        assert cpu_sweep(ir).matrices is not first.matrices
    with torch.autocast("cpu"), torch.no_grad():
        assert key() is None
    with _parameter_batch_window(0, 1, 2):
        assert key() is None
    with monkeypatch.context() as changed:
        changed.setenv("FQ_STATEVECTOR_PLAN_CACHE", "0")
        assert key() is None
    monkeypatch.setitem(vars(matrices), "GATE_MAT_DICT", {})
    assert key() is None


def test_cpu_cache_never_retains_tensor_angles_or_their_gradients(cpu_sweep):
    theta = torch.tensor(0.6, requires_grad=True)
    ir = fq.Circuit(4).ry(1, theta).to_ir()
    for value in (0.6, -0.2):
        with torch.no_grad():
            theta.fill_(value)
        result = cpu_sweep(ir).run().shard_state.amplitudes
        (grad,) = torch.autograd.grad(result[0, 0].real, theta)
        torch.testing.assert_close(grad, -0.5 * torch.sin(theta.detach() / 2))
        assert cache.recent.cpu is None


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_partial_refresh_replaces_whole_batches_and_keeps_old_results(cpu_sweep, dtype):
    def circuit(a, b):
        return (
            fq.Circuit(5, dtype=dtype)
            .ry(0, a)
            .rx(1, b)
            .ry(2, 0.24)
            .rx(0, -0.32)
            .gate("cry", (0, 2), theta=0.72)
            .rzz(2, 4, 0.31)
        )

    initial = cpu_sweep(circuit(0.1, 0.2).to_ir(), dtype=dtype)
    snapshot = tuple(matrix.clone() for matrix in initial.matrices)
    second = cpu_sweep(circuit(0.3, 0.2).to_ir(), dtype=dtype)
    assert [a is b for a, b in zip(initial.matrices, second.matrices, strict=True)] == [
        False,
        True,
        False,
        True,
        True,
        True,
    ]
    assert second.matrices[0].untyped_storage() is second.matrices[2].untyped_storage()
    assert (
        second.matrices[0].untyped_storage()
        is not initial.matrices[0].untyped_storage()
    )
    third = cpu_sweep(circuit(0.4, 0.7).to_ir(), dtype=dtype)
    assert [a is b for a, b in zip(second.matrices, third.matrices, strict=True)] == [
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    for executor, args in (
        (third, (0.4, 0.7)),
        (initial, (0.1, 0.2)),
        (second, (0.3, 0.2)),
    ):
        expected = circuit(*args).state()[:, ::2]
        torch.testing.assert_close(executor.run().shard_state.amplitudes, expected)
    torch.testing.assert_close(initial.matrices, snapshot, rtol=0, atol=0)


def test_partial_refresh_releases_superseded_batches(cpu_sweep):
    import gc
    import weakref

    ir = fq.Circuit(5).ry(0, 0.1).ry(2, 0.2).rx(1, 0.45).to_ir()
    old = []
    for step in range(32):
        ir.instructions[step % 2].params["theta"] = 0.11 * step
        current = cpu_sweep(ir)
        storage = current.matrices[0].untyped_storage()
        assert storage is current.matrices[1].untyped_storage()
        old.append(weakref.ref(storage))
    gc.collect()
    assert all(ref() is None for ref in old[:-1])
    assert old[-1]() is storage


def test_partial_refresh_cannot_cross_precision_or_mode_boundaries(cpu_sweep):
    ir = fq.Circuit(5).ry(0, 0.1).rx(1, 0.43).to_ir()
    first = cpu_sweep(ir)
    ir.instructions[0].params["theta"] = 0.33
    with torch.inference_mode():
        second = cpu_sweep(ir)
        assert second.matrices[1] is not first.matrices[1]
    third = cpu_sweep(ir, dtype=torch.complex128)
    assert all(m.dtype == torch.complex128 for m in third.matrices)


@torch.no_grad()
def test_prepared_literal_key_rechecks_source_and_mutable_inputs(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
        LayerCache,
    )

    monkeypatch.delenv("FQ_STATEVECTOR_PLAN_CACHE", raising=False)
    monkeypatch.setattr(cache, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(cache, "cuda_current_stream", lambda _: 1)
    monkeypatch.setattr(cache.recent, "entry", None)
    circuit = fq.Circuit(4).ry(0, 0.0).cx(0, 1)
    ir = circuit.to_ir()
    ir.metadata["nested"] = {"version": 1}

    def key(current=ir):
        return cache.preparation_key(
            current, torch.device("cuda:0"), torch.complex64, 2, 2, False, "canonical"
        )

    first = key()
    prepared = cache.PreparedForward(
        replace(ir),
        tuple(range(4)),
        None,
        None,
        None,
        (),
        LayerCache(),
        literals=cache.LiteralInputs.capture(ir),
    )
    cache.recent.entry = first, prepared
    assert cache.cached_ir(circuit) is ir
    assert cache.cached_ir(ir) is ir
    assert cache.cached_ir(replace(ir)) is None
    from flagquantum.core.ir.circuit import MeasurementNode

    wrapper = replace(ir)
    assert key(wrapper)[0] is first[0]
    assert key(replace(ir, dtype="complex128")) != first
    assert key(replace(ir, shape=(2, 16))) != first
    assert key(replace(ir, metadata={"other": True})) != first
    assert key(replace(ir, measurements=(MeasurementNode("sample", (0,)),))) is None
    assert key(replace(ir, instructions=ir.instructions[::-1])) != first
    assert key(replace(ir, instructions=ir.instructions[:1])) != first
    assert key()[0] is first[0]
    rotation, control = ir.instructions
    theta = rotation.params["theta"]
    rotation.params["theta"] = -0.0
    assert key(wrapper) != first
    assert key() != first
    rotation.params["theta"] = torch.tensor(0.0)
    assert key() is None
    rotation.params["theta"] = theta
    control.params["extra"] = 0
    assert key() != first
    control.params.clear()
    rotation.metadata["tag"] = True
    assert key() is None
    rotation.metadata.clear()
    ir.metadata["nested"]["version"] = 2
    assert key() != first
    ir.metadata["nested"]["version"] = float("nan")
    assert key() is None
    ir.metadata["nested"]["version"] = 1
    assert key()[0] is first[0]
    circuit.h(3)
    assert cache.cached_ir(circuit) is None


def test_literal_snapshot_does_not_retain_mutable_inputs():
    import gc
    import weakref

    ir = fq.Circuit(3).ry(0, 0.5).cx(0, 2).to_ir()
    snapshot = cache.LiteralInputs.capture(ir)
    assert snapshot is not None
    ir.instructions[0].params["theta"] = torch.tensor(0.5)
    tensor = weakref.ref(ir.instructions[0].params["theta"])
    assert not snapshot.matches(ir)
    del ir
    gc.collect()
    assert snapshot.source() is None and tensor() is None


def test_lowering_wrapper_can_expire_without_losing_shared_gate_identity():
    from flagquantum.compiler.lowering.pipeline import compile_for_execution

    ir = fq.Circuit(4).ry(0, 0.25).cx(0, 1).to_ir()
    first = compile_for_execution(ir, optimize=False)
    snapshot = cache.LiteralInputs.capture(first)
    assert snapshot is not None
    del first
    assert snapshot.source() is None
    second = compile_for_execution(ir, optimize=False)
    assert snapshot.matches(second)
    assert not snapshot.matches(
        replace(second, instructions=tuple(map(replace, second.instructions)))
    )
    second.instructions[0].metadata["tag"] = True
    assert not snapshot.matches(second)
