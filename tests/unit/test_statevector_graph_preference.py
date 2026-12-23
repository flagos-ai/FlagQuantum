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


def test_auto_layout_accepts_complex128(monkeypatch) -> None:
    circuit = fq.Circuit(24, dtype=torch.complex128)
    for wire in range(24):
        circuit.ry(wire, (wire + 1) / 32)
    for wire in range(23):
        circuit.cx(wire, wire + 1)
    for key in (
        "AUTO_LAYOUT",
        "PERSISTENT_WIRE_LAYOUT",
        "AUTO_CUT",
        "CUT_GRAPH",
        "CUT_FULL_GRAPH",
        "CUT_FAST_PREP",
        "CUT_FUSION",
    ):
        monkeypatch.setenv("FQ_STATEVECTOR_" + key, "1")
    monkeypatch.setattr(
        sweep,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: True,
            get_world_size=lambda group: 16,
            get_rank=lambda group: 0,
            get_backend=lambda group: "nccl",
        ),
    )
    observed = {}

    def stop(self, *args, **kwargs):
        observed["auto_layout"] = self.auto_layout
        observed["dtype"] = self.dtype
        raise ReachedCacheError

    monkeypatch.setattr(sweep.product, "configure", stop)
    obj = object.__new__(sweep._ShardedForwardSweep)
    with torch.set_grad_enabled(False), pytest.raises(ReachedCacheError):
        obj.__init__(
            circuit.to_ir(),
            device=torch.device("cuda", 0),
            dtype=torch.complex128,
            local_world_size=8,
        )
    assert observed == {"auto_layout": True, "dtype": torch.complex128}


@pytest.mark.parametrize(
    ("dtype", "selected"),
    [(torch.complex64, True), (torch.complex128, True)],
)
def test_auto_cut_accepts_native_complex64_and_complex128(
    monkeypatch, dtype: torch.dtype, selected: bool
) -> None:
    circuit = fq.Circuit(24, dtype=dtype)
    for wire in range(24):
        circuit.ry(wire, (wire + 1) / 32)
    for wire in range(23):
        circuit.cx(wire, wire + 1)
    # Break the pure directional-chain pattern so AUTO_CUT must build a
    # product plan for both supported state dtypes.
    circuit.cx(0, 23)
    monkeypatch.setenv("FQ_STATEVECTOR_AUTO_CUT", "1")
    monkeypatch.setattr(sweep.product, "_ket_checkpoint_mode", lambda: "none")
    monkeypatch.setattr(sweep.product, "preparation_key", lambda *args, **kwargs: None)
    obj = SimpleNamespace(
        auto_layout=True,
        dtype=dtype,
        world_size=16,
        local_world_size=8,
        process_group=None,
        ir=circuit.to_ir(),
        resolved_device=torch.device("cuda", 0),
        persistent_wire_layout=False,
        wire_layout="canonical",
    )
    sweep.product._configure(obj, False, False)
    assert bool(obj.product_plan or obj.chain_directions) is selected
    if dtype == torch.complex128:
        assert obj.product_plan is not None
        assert not obj.product_plan.complex_path
        assert not obj.product_plan.tail
        assert not obj.cut_graph
        assert not obj.pair_layers


@pytest.mark.parametrize("world", (8, 16))
def test_pair_layers_separates_graph_keys(monkeypatch, world: int) -> None:
    circuit = fq.Circuit(28)
    for layer in range(4):
        for q in range(28):
            circuit.ry(q, (q + layer + 1) / 32)
        for q in range(27):
            if q != 13:
                circuit.cx(q, q + 1)
    for key in ("AUTO_CUT", "CUT_GRAPH", "CUT_FUSION", "CUT_FAST_PREP"):
        monkeypatch.setenv("FQ_STATEVECTOR_" + key, "1")
    monkeypatch.setattr(sweep.product, "_ket_checkpoint_mode", lambda: "none")
    monkeypatch.setattr(sweep.product, "recent", SimpleNamespace(entry=None))
    monkeypatch.setattr(sweep.product, "preparation_key", lambda *a, **kw: ("test",))
    obj = object.__new__(sweep._ShardedForwardSweep)
    obj.ir = circuit.to_ir()
    obj.world_size = world
    obj.rank = 0
    obj.process_group = None
    obj.resolved_device = torch.device("cuda", 0)
    obj.dtype = torch.complex64
    obj.local_world_size = 8
    obj.persistent_wire_layout = False
    obj.wire_layout = "canonical"
    keys = []
    for enabled in (False, True, False):
        obj.auto_layout = True
        monkeypatch.setenv("FQ_STATEVECTOR_PAIR_LAYERS", str(int(enabled)))
        key, _, _ = sweep.product.configure(obj, True, False)
        assert obj.pair_layers is enabled
        assert obj.bidirectional is enabled
        assert key is not None
        keys.append(key)
    assert keys[0] == keys[2] and keys[0] != keys[1]


@pytest.mark.triton
@pytest.mark.parametrize("paired", (False, True))
def test_replay_keeps_captured_schedule(monkeypatch, paired: bool) -> None:
    pytest.importorskip("triton")
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        product_graph,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution.layers import (
        LayerCache,
    )
    from flagquantum.simulation.kernels.triton.statevector.sharding import layer_pair

    def unexpected(*args, **kwargs):
        raise AssertionError("replay must not schedule layers again")

    monkeypatch.setattr(layer_pair, "schedule", unexpected)
    launches = []
    monkeypatch.setattr(
        product_graph, "_replay_to", lambda *args: launches.append(args)
    )
    graph = object()
    stages = ((1, 0, 0, 0, 0),) * 4 if paired else None
    layers = LayerCache(
        paired_stages=stages,
        factor_graph=graph,
        chain_coefficients=torch.ones((1, 4)),
        cut_destination=torch.empty((), dtype=torch.int64),
    )
    state = torch.empty((1, 1 << 17), dtype=torch.complex64)
    obj = SimpleNamespace(
        product_plan=auto_cut.Cut(10, 1, ()),
        shard_state=SimpleNamespace(amplitudes=state),
        layers=layers,
        ir=SimpleNamespace(n_wires=20),
        world_size=8,
        rank=0,
        cut_graph=True,
        full_cut=True,
        pair_layers=True,
    )
    product_graph.execute_product(obj)
    assert layers.paired_stages is stages
    assert layers.cut_replays == 1
    assert launches == [(graph, layers.cut_destination, state)]
