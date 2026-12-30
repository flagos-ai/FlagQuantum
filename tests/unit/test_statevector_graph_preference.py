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


_CUT_FLAGS = (
    "AUTO_CUT",
    "CUT_GRAPH",
    "CUT_FULL_GRAPH",
    "CUT_FAST_PREP",
    "CHAIN_CUT",
    "WINDOW_CUT",
    "COMPLEX_CUT",
    "CUT_FUSION",
    "CUT_VECTOR_WRITE",
    "PRODUCT_INIT",
    "PAIR_LAYERS",
    "AUTO_LAYOUT",
    "PERSISTENT_WIRE_LAYOUT",
)


def _clear_cut_flags(monkeypatch) -> None:
    for name in _CUT_FLAGS:
        monkeypatch.delenv("FQ_STATEVECTOR_" + name, raising=False)


def _patch_distributed(monkeypatch, *, world: int) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "nccl")


def _configure_product(
    monkeypatch,
    circuit: fq.Circuit,
    *,
    world: int = 8,
    flags: dict[str, bool] | None = None,
):
    _clear_cut_flags(monkeypatch)
    for name, enabled in (flags or {}).items():
        monkeypatch.setenv("FQ_STATEVECTOR_" + name, "1" if enabled else "0")
    monkeypatch.setattr(sweep.product, "_ket_checkpoint_mode", lambda: "none")
    monkeypatch.setattr(sweep.product, "recent", SimpleNamespace(entry=None))
    monkeypatch.setattr(sweep.product, "preparation_key", lambda *a, **kw: ("test",))
    obj = SimpleNamespace(
        auto_layout=True,
        dtype=torch.complex64,
        world_size=world,
        local_world_size=8,
        rank=0,
        process_group=None,
        ir=circuit.to_ir(),
        resolved_device=torch.device("cuda", 0),
        persistent_wire_layout=False,
        wire_layout="canonical",
    )
    key, fast, checked_program = sweep.product.configure(obj, True, False)
    return obj, key, fast, checked_program


def _wide_ladder(n: int, depth: int = 4) -> fq.Circuit:
    circuit = fq.Circuit(n)
    for layer in range(depth):
        for wire in range(n):
            circuit.ry(wire, 0.21 * (wire + layer))
        for wire in range(n - 1):
            if wire != n // 2 - 2:
                circuit.cx(wire, wire + 1)
        for wire in range(0, n // 2, 3):
            circuit.cx(wire, n - 1 - wire)
    return circuit


def test_defaults_enable_exact_product_graph(monkeypatch) -> None:
    circuit = fq.Circuit(24)
    for wire in range(24):
        circuit.ry(wire, (wire + 1) / 32)
    for wire in range(23):
        circuit.cx(wire, wire + 1)
    obj, key, fast, checked_program = _configure_product(monkeypatch, circuit)
    assert obj.product_plan is not None
    assert not obj.product_plan.complex_path
    assert obj.cut_graph is True
    assert obj.full_cut is True
    assert obj.cut_fusion is True
    assert obj.product_init is True
    assert obj.cut_vector_write is True
    assert obj.pair_layers is True
    assert obj.bidirectional is True
    assert key is not None
    assert fast is True
    assert checked_program is None


def test_pair_layers_can_be_disabled(monkeypatch) -> None:
    circuit = fq.Circuit(24)
    for wire in range(24):
        circuit.ry(wire, (wire + 1) / 32)
    for wire in range(23):
        circuit.cx(wire, wire + 1)
    obj, key, _, _ = _configure_product(
        monkeypatch, circuit, flags={"PAIR_LAYERS": False}
    )
    assert obj.cut_graph is True
    assert obj.pair_layers is False
    assert obj.bidirectional is False
    assert key is not None


def test_defaults_enable_wide_product_cut(monkeypatch) -> None:
    circuit = _wide_ladder(24)
    assert auto_cut.select(circuit.to_ir()) is None
    obj, key, _, _ = _configure_product(monkeypatch, circuit, world=16)
    assert obj.product_plan is not None
    assert obj.product_plan.tail >= 4
    assert obj.cut_graph is True
    assert obj.full_cut is True
    assert key is not None


def test_window_cut_can_be_disabled(monkeypatch) -> None:
    obj, _, _, _ = _configure_product(
        monkeypatch,
        _wide_ladder(24),
        world=16,
        flags={"WINDOW_CUT": False, "COMPLEX_CUT": False},
    )
    assert obj.product_plan is None
    assert obj.cut_graph is False
    assert obj.full_cut is False


@pytest.mark.parametrize("disabled", (None, "COMPLEX_CUT"))
def test_defaults_enable_complex_product_cut(monkeypatch, disabled: str | None) -> None:
    circuit = fq.Circuit(28)
    circuit.rx(1, 0.33)
    for wire in range(27):
        circuit.cx(wire, 27)
    flags = {disabled: False} if disabled else None
    obj, _, _, _ = _configure_product(monkeypatch, circuit, world=16, flags=flags)
    if disabled:
        assert obj.product_plan is None
        assert obj.cut_graph is False
        assert obj.full_cut is False
    else:
        assert obj.product_plan is not None
        assert obj.product_plan.complex_path is True
        assert obj.cut_graph is True
        assert obj.full_cut is True


def test_default_full_graph_reuses_cached_ir(monkeypatch) -> None:
    _clear_cut_flags(monkeypatch)
    circuit = fq.Circuit(24)
    for wire in range(24):
        circuit.ry(wire, (wire + 1) / 32)
    for wire in range(23):
        circuit.cx(wire, wire + 1)
    ir = circuit.to_ir()
    from flagquantum.runtime.executors.statevector.sharding.execution import cache

    plan = auto_cut.select(ir)
    program = cache.static_program_key(ir)
    assert plan is not None and program is not None
    snapshot = auto_cut.ProductSnapshot.create(ir, plan, program)
    assert snapshot is not None and snapshot.matches(ir)
    entry = ((), SimpleNamespace(layers=SimpleNamespace(cut_snapshot=snapshot)))
    monkeypatch.setattr(cache.recent, "entry", entry)
    _patch_distributed(monkeypatch, world=16)
    observed = {}

    def stop(self, full_requested, require_product_graph):
        observed["full_requested"] = full_requested
        observed["ir"] = self.ir
        raise ReachedCacheError

    monkeypatch.setattr(sweep.product, "configure", stop)
    obj = object.__new__(sweep._ShardedForwardSweep)
    with torch.set_grad_enabled(False), pytest.raises(ReachedCacheError):
        obj.__init__(ir, device=torch.device("cuda", 0), local_world_size=8)
    assert observed == {"full_requested": True, "ir": ir}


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
    _patch_distributed(monkeypatch, world=world)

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
    _patch_distributed(monkeypatch, world=16)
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
        assert obj.pair_layers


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


@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("kind", ["literal", "tensor", "trainable", "explicit", "off"])
def test_default_executor_scopes_literal_inference(monkeypatch, world, kind):
    from flagquantum.runtime.executors.statevector.forward_executor import (
        execute_torch_distributed_statevector,
    )

    _clear_cut_flags(monkeypatch)
    _patch_distributed(monkeypatch, world=world)
    if kind == "off":
        monkeypatch.setenv("FQ_STATEVECTOR_AUTO_LAYOUT", "0")
    angle = (
        torch.tensor(0.3, requires_grad=kind == "trainable")
        if kind in {"tensor", "trainable"}
        else 0.3
    )
    program = fq.Circuit(24).rx(0, angle).cx(0, 23)
    observed = []

    def stop(self, *args):
        observed.append((self.auto_layout, torch.is_grad_enabled()))
        raise ReachedCacheError

    monkeypatch.setattr(sweep.product, "configure", stop)
    with torch.enable_grad():
        with pytest.raises(ReachedCacheError):
            execute_torch_distributed_statevector(
                program,
                device="cuda:0",
                local_world_size=min(world, 8),
                persistent_qubit_layout=False if kind == "explicit" else None,
            )
        assert torch.is_grad_enabled()
    assert observed == [(kind == "literal", kind != "literal")]


@pytest.mark.parametrize(
    ("world", "local", "enabled"), [(16, 8, True), (8, 4, True), (8, 2, False)]
)
def test_native_default_layout_uses_launcher_topology_and_restores_grad(
    monkeypatch, world, local, enabled
):
    import flagquantum.runtime as fqr

    _clear_cut_flags(monkeypatch)
    _patch_distributed(monkeypatch, world=world)
    monkeypatch.setenv("WORLD_SIZE", str(world))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(local))
    monkeypatch.delenv("FQ_LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("FQ_DISTRIBUTED_PROFILE", raising=False)
    observed = []

    def initialize(self, full_requested):
        observed.append(
            (self.auto_layout, self.local_world_size, torch.is_grad_enabled())
        )

    def execute(self):
        observed.append(
            (self.auto_layout, self.local_world_size, torch.is_grad_enabled())
        )
        return "shard"

    monkeypatch.setattr(sweep._ShardedForwardSweep, "_initialize_execution", initialize)
    monkeypatch.setattr(sweep._ShardedForwardSweep, "_execute", execute)
    with torch.enable_grad():
        result = fqr.run_native(
            fq.Circuit(24).ry(0, 0.3).cx(0, 23),
            mode="distributed_statevector",
            device="cuda:0",
        )
        assert torch.is_grad_enabled()
    assert result == "shard"
    assert observed == [(enabled, local, not enabled)] * 2


@pytest.mark.parametrize(
    "width,world,local,dtype,kind,expected",
    [
        (32, 8, 4, torch.complex128, "literal", True),
        (33, 8, 4, torch.complex64, "literal", True),
        (33, 8, 4, torch.complex64, "tensor", False),
        (33, 8, 4, torch.complex64, "no_grad_tensor", False),
        (33, 8, 4, torch.complex64, "explicit", False),
        (33, 8, 4, torch.complex64, "disabled", False),
        (33, 8, 4, torch.complex64, "checkpoint", False),
        (33, 8, 4, torch.complex64, "low_memory", False),
        (33, 8, 4, torch.complex128, "literal", False),
        (33, 8, 8, torch.complex64, "literal", True),
        (33, 8, 8, torch.complex64, "low_memory", False),
        (33, 8, 8, torch.complex64, "tensor", False),
        (33, 16, 8, torch.complex64, "literal", True),
        (33, 16, 8, torch.complex64, "low_memory", False),
        (33, 16, 8, torch.complex64, "tensor", False),
        (34, 8, 4, torch.complex64, "literal", False),
    ],
)
def test_wide_shard_layout_boundary(
    monkeypatch, width, world, local, dtype, kind, expected
):
    from flagquantum.runtime.executors.statevector.forward_executor import (
        execute_torch_distributed_statevector,
    )
    from flagquantum.runtime.executors.statevector.sharding.execution import graph

    _clear_cut_flags(monkeypatch)
    _patch_distributed(monkeypatch, world=world)

    monkeypatch.setattr(graph, "wide_layout_fits", lambda *_: kind != "low_memory")
    if kind == "disabled":
        monkeypatch.setenv("FQ_STATEVECTOR_AUTO_LAYOUT", "0")
    monkeypatch.setattr(
        sweep, "_ket_checkpoint_mode", lambda: "all" if kind == "checkpoint" else "none"
    )
    angle = torch.tensor(0.3, requires_grad=True) if kind.endswith("tensor") else 0.3
    program = fq.Circuit(width, dtype=dtype).rx(0, angle).cx(0, width - 1)

    grad = kind != "no_grad_tensor"

    def inspect(self, full_requested):
        assert self.auto_layout is expected
        assert torch.is_grad_enabled() == (grad and not expected)
        raise ReachedCacheError

    monkeypatch.setattr(sweep._ShardedForwardSweep, "_initialize_execution", inspect)
    with torch.set_grad_enabled(grad), pytest.raises(ReachedCacheError):
        execute_torch_distributed_statevector(
            program,
            device="cuda:0",
            dtype=dtype,
            local_world_size=local,
            persistent_qubit_layout=False if kind == "explicit" else None,
        )


@pytest.mark.parametrize(
    "available,peer,expected",
    [
        (20 << 30, 1, True),
        ((20 << 30) - 1, 1, False),
        (80 << 30, 0, False),
        (None, 1, False),
    ],
)
def test_wide_layout_requires_capacity_on_every_rank(
    monkeypatch, available, peer, expected
):
    from flagquantum.runtime.executors.statevector.sharding.execution import graph

    selected = object()
    votes = []

    def memory(device):
        if available is None:
            raise RuntimeError("unavailable")
        return available

    def reduce(vote, op, group):
        assert group is selected and op == torch.distributed.ReduceOp.MIN
        votes.append(int(vote))
        vote.clamp_max_(peer)

    monkeypatch.setattr(graph, "cuda_free_bytes", memory)
    monkeypatch.setattr(graph, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(graph.dist, "all_reduce", reduce)
    assert graph.wide_layout_fits(torch.device("cpu"), selected) is expected
    assert votes == [int(available is not None and available >= 20 << 30)]


def test_wide_layout_skips_host_vote_during_capture(monkeypatch):
    from flagquantum.runtime.executors.statevector.sharding.execution import graph

    monkeypatch.setattr(graph, "cuda_stream_is_capturing", lambda _: True)
    monkeypatch.setattr(
        graph, "cuda_free_bytes", lambda _: pytest.fail("queried during capture")
    )
    assert not graph.wide_layout_fits(torch.device("cpu"), None)
