"""Check automatic chain selection before any CUDA allocation."""

from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.statevector import forward_sweep as sweep
from flagquantum.runtime.executors.statevector.sharding.execution import auto_cut

pytestmark = pytest.mark.unit


class ReachedCacheError(Exception):
    """Stop at the first point after route selection."""


@pytest.mark.parametrize("world", (8, 16))
@pytest.mark.parametrize(
    ("disabled", "expected"),
    [
        (None, "product"),
        ("CUT_GRAPH", "chain"),
        ("cached_CUT_GRAPH", "chain"),
        ("cached_CUT_FULL_GRAPH", "chain"),
        ("cached_enabled", "product"),
        ("CUT_FULL_GRAPH", "chain"),
        ("CUT_FAST_PREP", "chain"),
        ("AUTO_CUT", "chain"),
        ("AUTO_LAYOUT", "ordinary"),
        ("no_plan", "chain"),
        ("grad", "ordinary"),
    ],
)
def test_public_graph_preference(
    monkeypatch, world: int, disabled: str | None, expected: str
) -> None:
    circuit = fq.Circuit(24)
    for wire in range(24):
        circuit.ry(wire, (wire + 1) / 32)
    for wire in range(23):
        circuit.cx(wire, wire + 1)
    ir = circuit.to_ir()
    entry = None
    if disabled and disabled.startswith("cached_"):
        from flagquantum.runtime.executors.statevector.sharding.execution.cache import (
            static_program_key,
        )

        plan = auto_cut.select(ir)
        program = static_program_key(ir)
        assert plan is not None and program is not None
        snapshot = auto_cut.ProductSnapshot.create(ir, plan, program)
        assert snapshot is not None and snapshot.matches(ir)
        entry = ((), SimpleNamespace(layers=SimpleNamespace(cut_snapshot=snapshot)))
        disabled = disabled.removeprefix("cached_")
    for key in (
        "CUT_GRAPH",
        "CUT_FULL_GRAPH",
        "CUT_FAST_PREP",
        "AUTO_CUT",
        "CHAIN_CUT",
        "AUTO_LAYOUT",
        "PERSISTENT_WIRE_LAYOUT",
    ):
        monkeypatch.setenv("FQ_STATEVECTOR_" + key, "0" if disabled == key else "1")
    if disabled == "no_plan":
        monkeypatch.setattr(auto_cut, "select", lambda *args, **kwargs: None)
    monkeypatch.setattr(sweep.product, "_ket_checkpoint_mode", lambda: "none")
    monkeypatch.setattr(sweep.product, "recent", SimpleNamespace(entry=entry))
    monkeypatch.setattr(
        sweep,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: True,
            get_world_size=lambda group: world,
            get_rank=lambda group: 0,
            get_backend=lambda group: "nccl",
        ),
    )

    def stop(*args, **kwargs):
        raise ReachedCacheError

    monkeypatch.setattr(sweep.product, "preparation_key", stop)
    obj = object.__new__(sweep._ShardedForwardSweep)
    with torch.set_grad_enabled(disabled == "grad"), pytest.raises(ReachedCacheError):
        obj.__init__(ir, device=torch.device("cuda", 0), local_world_size=8)
    assert bool(obj.product_plan) == (expected == "product")
    assert bool(obj.chain_directions) == (expected == "chain")
