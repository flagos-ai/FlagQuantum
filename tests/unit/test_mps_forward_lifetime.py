from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
import flagquantum.runtime.executors.mps.forward as forward
from flagquantum.runtime.executors.mps import compiled_layers
from flagquantum.runtime.executors.mps.distribution import _balance_sweep_storage

pytestmark = pytest.mark.unit


class _DrainOnlyTransport:
    communication_primitive = "test.drain-only"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.drain_calls = 0

    def drain(self) -> None:
        self.drain_calls += 1
        if self.error is not None:
            raise self.error


def _configure_single_rank_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(forward.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(forward.dist, "get_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(forward.dist, "get_backend", lambda *args, **kwargs: "gloo")
    monkeypatch.setattr(forward._placement, "resolve_local_world_size", lambda _: 1)
    monkeypatch.setattr(forward.dist, "all_gather", lambda *args, **kwargs: None)
    monkeypatch.setattr(forward, "all_gather_json", lambda *args, **kwargs: [[]])
    monkeypatch.setattr(
        forward,
        "canonicalize_rank_owned_mps",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(forward, "_global_mps_layout", lambda _: ((), (0,)))


def test_successful_forward_drains_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_single_rank_forward(monkeypatch)
    transport = _DrainOnlyTransport()

    result = forward.execute_torch_distributed_mps_forward(
        fq.Circuit(1),
        rebalance_threshold=float("inf"),
        p2p_transport=transport,
    )

    assert result.point_to_point_transport == "test.drain-only"
    assert transport.drain_calls == 1


def test_forward_failure_preserves_primary_error_when_drain_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    transport = _DrainOnlyTransport()

    with pytest.raises(ValueError, match="global_error_budget"):
        forward.execute_torch_distributed_mps_forward(
            fq.Circuit(1),
            global_error_budget=-1.0,
            p2p_transport=transport,
        )

    assert transport.drain_calls == 1


def test_forward_failure_keeps_primary_error_and_notes_drain_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    transport = _DrainOnlyTransport(RuntimeError("cleanup failed"))

    with pytest.raises(ValueError, match="global_error_budget") as caught:
        forward.execute_torch_distributed_mps_forward(
            fq.Circuit(1),
            global_error_budget=-1.0,
            p2p_transport=transport,
        )

    assert transport.drain_calls == 1
    assert any(
        "cleanup failed" in note for note in getattr(caught.value, "__notes__", ())
    )


def test_successful_forward_propagates_drain_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_single_rank_forward(monkeypatch)
    transport = _DrainOnlyTransport(RuntimeError("cleanup failed"))

    with pytest.raises(RuntimeError, match="cleanup failed"):
        forward.execute_torch_distributed_mps_forward(
            fq.Circuit(1),
            rebalance_threshold=float("inf"),
            p2p_transport=transport,
        )

    assert transport.drain_calls == 1


def test_forward_validates_policy_before_tensor_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_allocation(*args, **kwargs):
        raise AssertionError("validation must precede tensor allocation")

    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(forward.torch, "zeros", reject_allocation)

    with pytest.raises(ValueError, match="global_error_budget"):
        forward.execute_torch_distributed_mps_forward(
            fq.Circuit(1), global_error_budget=-1.0
        )


@pytest.mark.parametrize("two_site", [False, True])
def test_forward_rejects_cache_entry_for_wrong_gate_width(
    monkeypatch: pytest.MonkeyPatch, two_site: bool
) -> None:
    circuit = fq.Circuit(2)
    if two_site:
        circuit.rxx(0, 1, theta=0.2)
        malformed_output = (torch.ones(1),)
    else:
        circuit.ry(0, theta=0.2)
        malformed_output = (torch.ones(1), torch.ones(1), {})
    ir = circuit.to_ir()
    layer = ((0, ir.instructions[0], ir.instructions[0].wires),)
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(forward.dist, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(forward.dist, "get_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(forward.dist, "get_backend", lambda *args, **kwargs: "gloo")
    monkeypatch.setattr(
        forward,
        "_prepare_compiled_layer",
        lambda *args, **kwargs: (layer, {0: malformed_output}, ()),
    )
    with pytest.raises(
        forward.MPSForwardLifetimeError, match="compiled MPS instruction"
    ):
        forward.execute_torch_distributed_mps_forward(
            ir, compile_site_kernels=True, rebalance_threshold=float("inf")
        )


def test_layer_cache_drain_invariant_rejects_retained_tensor() -> None:
    compiled_layers.require_layer_cache_drained(
        {}, layer_sequence=0, layer_start=2, layer_end=5
    )
    with pytest.raises(
        forward.MPSForwardLifetimeError,
        match=r"layer=3.*instructions=10:12.*retained=\(11,\)",
    ):
        compiled_layers.require_layer_cache_drained(
            {11: (torch.ones(1),)},
            layer_sequence=3,
            layer_start=10,
            layer_end=12,
        )


def test_forward_does_not_eagerly_materialize_all_gate_matrices(monkeypatch) -> None:
    source = inspect.getsource(forward.execute_torch_distributed_mps_forward)
    assert "matrices.append" not in source
    assert "zip(ir.instructions, matrices)" not in source
    _configure_single_rank_forward(monkeypatch)
    circuit = fq.Circuit(3)
    circuit.h(0).x(1).h(2)
    result = forward.execute_torch_distributed_mps_forward(
        circuit.to_ir(), device="cpu", p2p_transport=_DrainOnlyTransport()
    )
    assert result.gate_matrix_materialization == "per_instruction_last_use"


def test_cuda_memory_fields_are_json_metadata_on_cpu() -> None:
    fields = compiled_layers.device_memory_metadata(torch.device("cpu"))
    assert fields == {
        "allocated_memory_bytes": None,
        "reserved_memory_bytes": None,
        "peak_allocated_memory_bytes": None,
    }
    assert not any(isinstance(value, torch.Tensor) for value in fields.values())


def test_cuda_memory_fields_use_platform_snapshot(monkeypatch) -> None:
    memory = SimpleNamespace(allocated_bytes=10, reserved_bytes=20)
    platform = SimpleNamespace(memory_snapshot=lambda device: memory)
    monkeypatch.setattr(compiled_layers, "get_platform_runtime", lambda kind: platform)
    monkeypatch.setattr(
        compiled_layers.torch.cuda, "max_memory_allocated", lambda device: 30
    )

    assert compiled_layers.device_memory_metadata(torch.device("cuda:0")) == {
        "allocated_memory_bytes": 10,
        "reserved_memory_bytes": 20,
        "peak_allocated_memory_bytes": 30,
    }


def test_default_rotation_run_is_bounded_and_stops_at_barriers(monkeypatch):
    from dataclasses import replace

    from flagquantum.core.ir.circuit import Instruction

    _configure_single_rank_forward(monkeypatch)
    circuit = fq.Circuit(4)
    for i in range(260):
        circuit.ry(i % 4, 0.07)
    ir = circuit.to_ir()
    gates = list(ir.instructions)
    gates.extend(
        (
            Instruction("ry", (1,), params={"theta": 0.1}, metadata={"opaque": True}),
            *ir.instructions[:4],
            Instruction("rx", (1,), params={"theta": 0.2}, matrix=torch.eye(2)),
            *ir.instructions[:4],
            Instruction("rxx", (0, 1), params={"theta": 0.31}),
            *ir.instructions[:4],
        )
    )
    runs = []
    apply = forward.apply_local_rotation_run

    def capture(run, tensors, **kwargs):
        assert all(
            g.matrix is None and not g.metadata and len(g.wires) == 1 for g in run
        )
        runs.append(len(run))
        return apply(run, tensors, **kwargs)

    monkeypatch.setattr(forward, "apply_local_rotation_run", capture)
    result = forward.execute_torch_distributed_mps_forward(
        replace(ir, instructions=tuple(gates)),
        device="cpu",
        p2p_transport=_DrainOnlyTransport(),
    )
    assert runs == [256, 4, 4, 4, 4]
    assert result.local_gate_count == len(gates)
    assert result.gate_matrix_materialization == "bounded_local_rotation_columns"


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("mixed", [False, True])
def test_forward_reconstructs_product_records_in_reporting_order(
    monkeypatch, rank, mixed
):
    _configure_single_rank_forward(monkeypatch)
    monkeypatch.setattr(forward.dist, "get_world_size", lambda *args, **kwargs: 2)
    monkeypatch.setattr(forward.dist, "get_rank", lambda *args, **kwargs: rank)
    monkeypatch.setattr(forward._placement, "resolve_local_world_size", lambda _: 2)
    circuit = fq.Circuit(6)
    circuit.rxx(4, 5, 0.1).rxx(0, 1, 0.2)
    if mixed:
        circuit.rxx(0, 1, 0.3)
    circuit.rxx(2, 3, 0.4)
    payloads = []

    def gather(records):
        payloads.append(records)
        return (records if rank == 0 else [{"bond": 0, "discarded_weight": 0.0}], [])

    monkeypatch.setattr(forward, "all_gather_json", gather)
    result = forward.execute_torch_distributed_mps_forward(
        circuit,
        device="cpu",
        rebalance_threshold=100,
        p2p_transport=_DrainOnlyTransport(),
    )
    assert len(payloads) == int(mixed)
    if mixed:
        assert len(payloads[0]) == int(rank == 0)
        assert all(r["method"] != "pauli_product" for r in payloads[0])
    records = result.truncation_records
    assert [r["bond"] for r in records] == ([0, 0, 2, 4] if mixed else [0, 2, 4])
    assert records[-2]["source"] == "rank_boundary_gate"
    assert records[-1]["source"] == "rank_local_gate"
    assert records[-1]["rank"] == 2


def test_product_batches_stop_at_migration_and_shared_wires(monkeypatch):
    monkeypatch.setattr(forward, "_ROTATION_PLANS", forward.OrderedDict())
    _configure_single_rank_forward(monkeypatch)
    # A no-op target still defines a checkpoint after gate two.
    monkeypatch.setattr(
        forward, "_plan_mps_rebalance", lambda *args, **kwargs: (2, (tuple(range(10)),))
    )
    circuit = fq.Circuit(10)
    for i in (0, 2, 4, 6, 8, 1, 3):
        circuit.rxx(i, i + 1, 0.2)
    batches = []
    original = forward.apply_local_product_run

    def capture(instructions, sites, **kwargs):
        batches.append([min(g.wires) for g in instructions])
        return original(instructions, sites, **kwargs)

    monkeypatch.setattr(forward, "apply_local_product_run", capture)
    result = forward.execute_torch_distributed_mps_forward(
        circuit, device="cpu", p2p_transport=_DrainOnlyTransport()
    )
    assert batches == [[0, 2], [4, 6, 8, 1]]
    assert [r["bond"] for r in result.truncation_records] == [0, 2, 4, 6, 8, 1, 3]
    assert result.local_gate_count == 7


@pytest.mark.parametrize("src,bond", [(0, 3), (2, 7)])
def test_square_sweep_uses_local_bond_and_subgroup(monkeypatch, src, bond):
    from flagquantum.runtime.executors.mps import p2p_transport

    group = object()
    transport = p2p_transport._SquareTransferTransport(1, group)
    ref = torch.zeros(5, 3, 2, 7, dtype=torch.complex128)
    seen = []

    def observe(tensor, *, peer, sending, process_group):
        assert process_group is group
        assert tensor.is_contiguous()
        assert tensor.shape == (5, bond, bond, 1)
        assert tensor.dtype == ref.dtype
        seen.append((peer, sending))

    monkeypatch.setattr(p2p_transport, "_known_shape_p2p", observe)
    received = transport.receive(src=src, reference=ref)
    transport.send(received.transpose(1, 2), dst=src)
    assert seen == [(src, False), (src, True)]
    with pytest.raises(RuntimeError, match="square MPS transfer"):
        transport.send(ref, dst=src)


def test_rotation_plan_reuses_only_structure(monkeypatch):
    import gc
    import weakref

    _configure_single_rank_forward(monkeypatch)
    cache = forward.OrderedDict()
    monkeypatch.setattr(forward, "_ROTATION_PLANS", cache)
    calls = []
    original = forward._plan_mps_rebalance

    def trace(*args, **kwargs):
        calls.append(kwargs["threshold"])
        return original(*args, **kwargs)

    monkeypatch.setattr(forward, "_plan_mps_rebalance", trace)

    def run(value, gate, reverse, **kw):
        angle = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        circuit = fq.Circuit(4)
        getattr(circuit, gate)(*((1, 0) if reverse else (0, 1)), angle)
        result = forward.execute_torch_distributed_mps_forward(
            circuit, device="cpu", dtype=torch.complex128, **kw
        )
        left, right = (result.shard_state.local_tensors[q] for q in range(2))
        amplitude = (left[0, 0, 0] @ right[0, :, 0, 0]).real
        torch.testing.assert_close(amplitude, (angle / 2).cos())
        (grad,) = torch.autograd.grad(amplitude, angle)
        torch.testing.assert_close(grad, -0.5 * (angle / 2).sin())
        return weakref.ref(angle)

    ref = run(0.11, "rxx", False)
    run(0.87, "ryy", True)
    gc.collect()
    assert ref() is None
    assert len(cache) == len(calls) == 1
    run(0.25, "rxx", False, rebalance_threshold=1.1)
    assert len(cache) == len(calls) == 2
    lookup = forward.matrices.gate_entry
    monkeypatch.setattr(
        forward.matrices,
        "gate_entry",
        lambda name: (lambda x: lookup(name)(x)) if name == "rxx" else lookup(name),
    )
    run(0.41, "rxx", False)
    assert len(calls) == 3 and len(cache) == 2


def test_rotation_plan_bounds_and_partition_keys(monkeypatch):
    cache = forward.OrderedDict()
    monkeypatch.setattr(forward, "_ROTATION_PLANS", cache)
    gates = fq.Circuit(6).rxx(0, 1, 0.2).rxx(4, 5, 0.5).to_ir().instructions
    opts = dict(
        n_qubits=6,
        world_size=2,
        batch_size=1,
        element_size=8,
        max_bond=None,
        threshold=1.5,
        rotation_bonds=[(0, 0), (1, 4)],
    )
    original = forward._ordered_plan(gates, **opts)
    assert forward._ordered_plan(gates, **opts) is original
    with pytest.raises(TypeError):
        original[0][0] = 42
    for change in (
        {"n_qubits": 7},
        {"world_size": 3},
        {"batch_size": 2},
        {"element_size": 16},
        {"threshold": 1.2},
    ):
        assert forward._ordered_plan(gates, **{**opts, **change}) is not original
    assert len(cache) == 6
    for n in range(8, 21):
        forward._ordered_plan(gates, **{**opts, "n_qubits": n})
    assert len(cache) == 8
    assert forward._ordered_plan(gates, **opts) is not original


def test_capped_planning_reuses_only_matching_shape_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import weakref

    cache = forward.OrderedDict()
    monkeypatch.setattr(forward, "_ROTATION_PLANS", cache)
    opts = dict(
        n_qubits=6,
        world_size=2,
        batch_size=1,
        element_size=8,
        max_bond=4,
        threshold=1.5,
        rotation_bonds=None,
    )
    angle = torch.tensor(0.3, requires_grad=True)
    reference = weakref.ref(angle)
    gates = fq.Circuit(6).rxx(0, 1, angle).rxx(4, 5, 0.5).to_ir().instructions
    plan = forward._ordered_plan(gates, **opts)
    del gates, angle
    gc.collect()
    assert reference() is None
    other = fq.Circuit(6).ryy(1, 0, 0.7).rzz(4, 5, 0.2).to_ir().instructions
    assert forward._ordered_plan(other, **opts) is plan
    assert not plan[0] and not plan[2]
    assert forward._ordered_plan(other[::-1], **opts) is not plan
    for cap in (None, 1, 8):
        assert forward._ordered_plan(other, **{**opts, "max_bond": cap}) is not plan
    assert len(cache) == 4
    forward._ordered_plan(other * 2049, **opts)
    assert len(cache) == 4


@torch.no_grad()
def test_stationary_canonical_sweeps_respect_overrides(monkeypatch):
    _configure_single_rank_forward(monkeypatch)
    circuit = fq.Circuit(8)
    for layer in range(5):
        for q in range(8):
            circuit.rx(q, 0.21 * (q + 1))
        for q in range(7):
            circuit.rzz(q, q + 1, 0.17 + layer * 0.1)
    opts = dict(
        device="cpu", dtype=torch.complex128, max_bond=4, canonical_truncation=True
    )
    result = forward.execute_torch_distributed_mps_forward(circuit, **opts)
    assert result.instruction_schedule_policy == "stationary_canonical_sweeps"
    assert result.gate_matrix_materialization == "bounded_pair_rotations"
    assert not any(
        record["method"].startswith("identity") for record in result.truncation_records
    )
    assert result.rebalance_count == 0
    override = forward.execute_torch_distributed_mps_forward(
        circuit, rebalance_threshold=1.01, **opts
    )
    assert override.instruction_schedule_policy == "rebalance_ordered"
    default = forward.execute_torch_distributed_mps_forward(
        circuit, device="cpu", max_bond=4
    )
    assert default.instruction_schedule_policy == "rebalance_ordered"


@pytest.mark.parametrize("cap", [1, 3, 4, 13, 16, 32, 128])
@pytest.mark.parametrize("world", [2, 3, 4, 8])
def test_sweep_storage_preserves_cut_shapes(cap: int, world: int) -> None:
    sites = 32
    initial = forward.initial_mps_ownership(sites, world)
    balanced = _balance_sweep_storage(initial, cap)
    assert len(balanced) == world and all(balanced)
    assert [i for part in balanced for i in part] == list(range(sites))

    # Replay alternating sweeps independently of the closed-form site weights.
    bonds = [1] * (sites + 1)
    for layer in range(10):
        cuts = range(1, sites)
        for i in cuts if layer % 2 == 0 else reversed(cuts):
            bonds[i] = min(cap, 2 * min(bonds[i - 1], bonds[i + 1]))
        for old, new in zip(initial[1:], balanced[1:], strict=True):
            a, b = old[0], new[0]
            assert bonds[a - 1 : a + 2] == bonds[b - 1 : b + 2]

    def maximum(parts: tuple[tuple[int, ...], ...]) -> int:
        return max(sum(bonds[i] * bonds[i + 1] for i in part) for part in parts)

    if world == 4 and cap == 16:
        assert maximum(balanced) < maximum(initial)
    assert balanced is initial or maximum(balanced) < maximum(initial)


@pytest.mark.parametrize("cap", [128, 256])
@pytest.mark.parametrize("world, width", [(4, 2), (8, 1)])
def test_taper_shards_bound_saturated_storage(cap: int, world: int, width: int) -> None:
    edge = cap.bit_length() - 1
    sizes = (edge, *([width] * (world - 2)), edge)
    sites = sum(sizes)
    initial = forward.initial_mps_ownership(sites, world)
    result = _balance_sweep_storage(initial, cap)
    assert tuple(map(len, result)) == sizes
    assert [wire for part in result for wire in part] == list(range(sites))
    assert _balance_sweep_storage(result, cap) is result
    bonds = [min(cap, 2 ** min(i, sites - i)) for i in range(sites + 1)]
    storage = [sum(bonds[i] * bonds[i + 1] for i in part) for part in result]
    assert max(storage) == width * cap**2
