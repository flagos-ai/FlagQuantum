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
