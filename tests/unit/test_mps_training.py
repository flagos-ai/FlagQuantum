"""Fail-closed public contracts for sharded MPS training."""

import ctypes
import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch

import flagquantum as fq
import flagquantum.experimental.distributed as fqxd
from flagquantum.runtime.distributed.context import TorchDistributedContext
from flagquantum.runtime.executors.mps.checkpointing import (
    _checkpoint_capacity_error,
    _checkpoint_start_policy_error,
    _load_checkpoint,
    _prune_checkpoint_generations,
    _save_checkpoint,
)
from flagquantum.runtime.executors.mps.distributed_state import (
    DistributedShardPlan,
    ShardedMPSState,
)
from flagquantum.runtime.executors.mps.errors import MPSTrainingError
from flagquantum.runtime.executors.mps.factorization import mps_qr_forward
from flagquantum.runtime.executors.mps.training_engine import (
    _broadcast_parameters,
    _initial_state_contract,
    _parameter_broadcast_buckets,
    _parameter_gradient_values,
    _resolve_compile_site_kernels,
)
from flagquantum.runtime.executors.mps.training_records import (
    MPSStepMetrics,
    ShardedMPSTrainingResult,
    _descriptor_digest,
)
from flagquantum.simulation.mps.state import MPSState

pytestmark = pytest.mark.unit


def _reference_bytes(tensor: torch.Tensor) -> bytes:
    """Read logical values in row-major order in the Torch-only CPU lane."""
    values = tensor.detach().resolve_conj().resolve_neg().contiguous()
    return bytes(values.view(torch.uint8).flatten().tolist())


@pytest.mark.parametrize("overlap", [False, True])
def test_descriptor_digest_numeric_order_and_chunk_boundaries(overlap: bool) -> None:
    first = {"shape": [1, 1, 2, 1], "initializer": 'a"β'}
    second = {"shape": [1, 2, 2, 2], "dtype": "torch.complex64"}
    end = 1027 if overlap else 1026
    gathered = ([[1026, 2079, second]], [], [[2, end, first]])
    expected = dict.fromkeys(range(1026, 2079), second)
    expected.update(dict.fromkeys(range(2, end), first))
    content = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    assert _descriptor_digest(gathered) == hashlib.sha256(content).hexdigest()
    short = [[[i, i + 2, first] for i in range(0, 64, 2)]]
    content = json.dumps(
        dict.fromkeys(range(64), first), sort_keys=True, separators=(",", ":")
    ).encode()
    assert _descriptor_digest(short) == hashlib.sha256(content).hexdigest()
    assert _descriptor_digest([[], []]) == hashlib.sha256(b"{}").hexdigest()


def test_initial_state_contract_hashes_reused_tensor_once(monkeypatch):
    tensor = torch.ones((1, 4, 2, 4), dtype=torch.complex64)
    initial = dict.fromkeys(range(10), tensor)
    ownership = (tuple(range(10)),)
    calls = 0
    original_bytes = ctypes.string_at

    def counted_bytes(pointer, size):
        nonlocal calls
        calls += 1
        return original_bytes(pointer, size)

    monkeypatch.setattr(ctypes, "string_at", counted_bytes)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(
        "flagquantum.runtime.executors.mps.training_engine.all_gather_json",
        lambda payload, **kwargs: (payload,),
    )
    fingerprint, shapes = _initial_state_contract(
        fq.Circuit(10).to_ir(), initial, 1, ownership
    )

    assert len(fingerprint) == 64
    assert len(shapes) == 10
    assert calls == 1


@pytest.mark.parametrize("generated", [False, True])
def test_initial_contract_keeps_checkpoint_bytes_across_shards(
    monkeypatch: pytest.MonkeyPatch, generated: bool
) -> None:
    from flagquantum.runtime.executors.mps import training_engine as engine

    ir = fq.Circuit(24).to_ir()
    owners = (tuple(range(12)), tuple(range(12, 24)))
    repeated = torch.ones(1, 2, 2, 2, dtype=torch.complex64)
    tensors = {
        q: (
            torch.ones(
                1, 1 if q == 0 else 2, 2, 1 if q == 23 else 2, dtype=torch.complex64
            )
            * q
            if q == 0 or q >= 12
            else repeated
        )
        for q in reversed(range(24))
    }
    legacy = {}
    for q, tensor in tensors.items():
        if generated:
            legacy[q] = dict(
                shape=tuple(tensor.shape), initializer="flagquantum_rank_owned_mps_v1"
            )
        else:
            # Encode the complex64 fixture independently of the runtime byte view.
            components = torch.view_as_real(tensor).flatten().tolist()
            raw = struct.pack(f"={len(components)}f", *components)
            legacy[q] = dict(
                shape=tuple(tensor.shape),
                dtype=str(tensor.dtype),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
    expected = hashlib.sha256(
        json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    messages: list[object] = []

    def gather(value: object, *, process_group: object) -> tuple[object, ...]:
        messages.append(json.loads(json.dumps(value, sort_keys=True)))
        return tuple(messages[:2])

    monkeypatch.setattr(engine, "all_gather_json", gather)
    for rank in (0, 1, 0):
        monkeypatch.setattr(
            torch.distributed, "get_rank", lambda group, rank=rank: rank
        )
        local = (
            None
            if generated
            else {q: t for q, t in tensors.items() if q in owners[rank]}
        )
        digest, shapes = _initial_state_contract(ir, local, 2, owners)
        if len(messages) >= 2:
            assert digest == expected
        assert shapes == {q: tuple(tensors[q].shape) for q in owners[rank]}
    assert isinstance(messages[0], list)
    assert isinstance(messages[1], list if generated else dict)


def test_single_owner_bucket_reuses_storage_and_translates_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.mps import training_engine as engine

    group = object()
    monkeypatch.setattr(engine, "_resolve_process_group", lambda: group)
    monkeypatch.setattr(engine, "_group_global_rank", lambda g, rank: rank + 3)
    values = torch.tensor([2.0, -1.0, 5.0])
    calls = []

    def broadcast(buffer: torch.Tensor, *, src: int, group: object) -> None:
        calls.append((src, group))
        if len(calls) == 1:
            assert torch.equal(buffer, values)
        else:
            buffer.copy_(values)

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    for rank in (1, 0):
        local = values.clone() if rank else torch.zeros_like(values)
        params = (local[:2], local[2])
        buckets = _parameter_broadcast_buckets(
            params, (1, 1), max_bucket_bytes=12, world_size=2, rank=rank
        )
        assert buckets[0].broadcast_owner == 1
        assert buckets[0].input_buffer is buckets[0].output_buffer
        assert _broadcast_parameters(params, buckets) == (1, 12)
        assert torch.equal(local, values)
    assert calls == [(4, group), (4, group)]


def test_parameter_tail_bucket_has_one_owner() -> None:
    params = tuple(torch.tensor(0.0) for _ in range(5))
    buckets = _parameter_broadcast_buckets(
        params, (0, 1, 0, 1, 0), max_bucket_bytes=8, world_size=2
    )
    assert [bucket.broadcast_owner for bucket in buckets] == [None, 0]


def test_parameter_broadcasts_are_bucketed_by_owner_and_dtype():
    parameters = tuple(torch.zeros((), dtype=torch.float64) for _ in range(1000))
    owners = tuple(index % 8 for index in range(len(parameters)))

    buckets = _parameter_broadcast_buckets(
        parameters, owners, max_bucket_bytes=25 * 1024 * 1024, world_size=8
    )

    assert len(buckets) == 1
    assert tuple(map(len, buckets[0].indices_by_owner)) == (125,) * 8
    assert buckets[0].input_buffer.numel() == 125
    assert buckets[0].output_buffer.numel() == 1000
    assert len(buckets[0].pack_targets) == 125
    assert len(buckets[0].unpack_targets) == 875
    assert buckets[0].payload_bytes == 8000


def _circuit():
    theta = torch.tensor(0.31, requires_grad=True)
    return fq.Circuit(3).ry(0, theta).rxx(0, 1, theta), theta


def _write_test_checkpoint(
    root: Path,
    parameter: torch.Tensor,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> Path:
    return _save_checkpoint(
        root,
        rank=0,
        world_size=1,
        step=3,
        owned_indices=(0,),
        parameters=(parameter,),
        optimizer=optimizer,
        contract={"test": "mps-checkpoint-integrity"},
        bond_layout={0: (1, 1, 2, 1)},
    )


def _load_test_checkpoint(
    root: Path,
    parameter: torch.Tensor,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> int:
    return _load_checkpoint(
        root,
        rank=0,
        world_size=1,
        owned_indices=(0,),
        parameters=(parameter,),
        optimizer=optimizer,
        contract={"test": "mps-checkpoint-integrity"},
        bond_layout={0: (1, 1, 2, 1)},
        checkpoint_path=root / "rank-0-step-3.pt",
    )


def test_mps_checkpoint_persists_integrity_metadata_and_restores(tmp_path):
    parameter = torch.tensor(0.31, requires_grad=True)
    path = _write_test_checkpoint(tmp_path, parameter)
    assert path.with_suffix(".pt.sha256").is_file()
    parameter.data.fill_(9.0)
    assert _load_test_checkpoint(tmp_path, parameter) == 3
    assert float(parameter.detach()) == pytest.approx(0.31)


def test_mps_checkpoint_rejects_missing_integrity_metadata(tmp_path):
    parameter = torch.tensor(0.31, requires_grad=True)
    path = _write_test_checkpoint(tmp_path, parameter)
    path.with_suffix(".pt.sha256").unlink()
    with pytest.raises(MPSTrainingError, match="integrity metadata missing"):
        _load_test_checkpoint(tmp_path, parameter)


def test_mps_checkpoint_rejects_corrupted_bytes_before_deserialization(tmp_path):
    parameter = torch.tensor(0.31, requires_grad=True)
    path = _write_test_checkpoint(tmp_path, parameter)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(data)
    with pytest.raises(MPSTrainingError, match="integrity mismatch"):
        _load_test_checkpoint(tmp_path, parameter)


def test_mps_checkpoint_rejects_non_tensor_pickle_even_with_matching_checksum(
    tmp_path,
):
    parameter = torch.tensor(0.31, requires_grad=True)
    path = _write_test_checkpoint(tmp_path, parameter)
    torch.save({"unsafe_custom_object": Path("not-allowlisted")}, path)
    path.with_suffix(".pt.sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "\n",
        encoding="ascii",
    )
    with pytest.raises(MPSTrainingError, match="deserialization failed"):
        _load_test_checkpoint(tmp_path, parameter)


def test_mps_checkpoint_validates_parameter_schema_before_live_state_mutation(
    tmp_path,
):
    parameter = torch.tensor(0.31, requires_grad=True)
    path = _write_test_checkpoint(tmp_path, parameter)
    payload = torch.load(path, weights_only=True)
    payload["parameters"][0] = torch.tensor([7.0, 8.0])
    torch.save(payload, path)
    path.with_suffix(".pt.sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "\n",
        encoding="ascii",
    )
    before = parameter.detach().clone()
    with pytest.raises(MPSTrainingError, match="shape or dtype mismatch"):
        _load_test_checkpoint(tmp_path, parameter)
    torch.testing.assert_close(parameter.detach(), before)


def test_checkpoint_retention_bounds_storage_and_preserves_committed_generation(
    tmp_path,
):
    for step in range(1, 6):
        path = tmp_path / f"rank-0-step-{step}.pt"
        path.write_bytes(str(step).encode())
        path.with_suffix(".pt.sha256").write_text("checksum\n")
    deleted = _prune_checkpoint_generations(
        tmp_path,
        rank=0,
        committed_step=4,
        keep_generations=2,
    )
    assert {path.name for path in tmp_path.glob("*.pt")} == {
        "rank-0-step-3.pt",
        "rank-0-step-4.pt",
    }
    assert len(deleted) == 6


def test_checkpoint_capacity_preflight_fails_before_allocation_with_audit_values():
    assert (
        _checkpoint_capacity_error(
            minimum_free_bytes=4096,
            estimated_generation_bytes=2048,
            reserve_bytes=1024,
        )
        is None
    )
    error = _checkpoint_capacity_error(
        minimum_free_bytes=2047,
        estimated_generation_bytes=1024,
        reserve_bytes=1024,
    )
    assert error is not None
    assert "minimum_free_bytes=2047" in error
    assert "required_bytes=2048" in error


def test_checkpoint_start_policy_requires_explicit_resume_or_overwrite():
    error = _checkpoint_start_policy_error(
        committed_manifest_exists=True,
        resume=False,
        allow_overwrite=False,
    )
    assert error is not None
    assert "resume=True" in error
    assert (
        _checkpoint_start_policy_error(
            committed_manifest_exists=True,
            resume=True,
            allow_overwrite=False,
        )
        is None
    )
    assert (
        _checkpoint_start_policy_error(
            committed_manifest_exists=True,
            resume=False,
            allow_overwrite=True,
        )
        is None
    )
    assert "requires a committed" in _checkpoint_start_policy_error(
        committed_manifest_exists=False,
        resume=True,
        allow_overwrite=False,
    )


def test_site_kernel_auto_policy_preserves_cpu_and_short_cuda_fast_paths():
    circuit, _ = _circuit()
    ir = circuit.to_ir()
    assert _resolve_compile_site_kernels(
        None, ir=ir, device=torch.device("cpu"), steps=100
    ) == (False, "auto_cpu_eager_fast_path")
    assert _resolve_compile_site_kernels(
        None, ir=ir, device=torch.device("cuda"), steps=2
    ) == (False, "auto_short_training_avoids_compile_warmup")
    assert _resolve_compile_site_kernels(
        None,
        ir=ir,
        device=torch.device("cuda"),
        steps=100,
        checkpointing=True,
    ) == (False, "auto_checkpoint_compatibility_uses_eager")


def test_site_kernel_auto_policy_compiles_repeated_compatible_cuda_training():
    circuit, _ = _circuit()
    assert _resolve_compile_site_kernels(
        None, ir=circuit.to_ir(), device=torch.device("cuda"), steps=3
    ) == (True, "auto_cuda_repeated_training")


def test_site_kernel_auto_policy_fails_open_to_eager_for_reversed_rotations():
    theta = torch.tensor(0.31, requires_grad=True)
    ir = fq.Circuit(2).rxx(1, 0, theta).to_ir()
    assert _resolve_compile_site_kernels(
        None, ir=ir, device=torch.device("cuda"), steps=3
    ) == (False, "auto_incompatible_wire_order_uses_eager")


def test_single_rank_sharded_mps_gather_avoids_object_collective(monkeypatch):
    mps = MPSState.zero(1)
    context = TorchDistributedContext(
        rank=0,
        world_size=1,
        local_rank=0,
        backend="gloo",
        device=torch.device("cpu"),
        initialized=True,
    )
    sharded = ShardedMPSState(
        n_qubits=1,
        bsz=1,
        config=mps.config,
        local_tensors={0: mps.tensors[0]},
        shards=(
            DistributedShardPlan(
                rank=0,
                world_size=1,
                qubits=(0,),
                left_boundary=None,
                right_boundary=None,
            ),
        ),
        context=context,
    )

    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda *_args, **_kwargs: pytest.fail("single rank must not gather objects"),
    )

    gathered = sharded.gather_tensors()

    assert tuple(gathered) == (0,)
    torch.testing.assert_close(gathered[0], mps.tensors[0])


@pytest.mark.parametrize("start_step", [None, -1, 0, 4, 5])
def test_adam_lbfgs_rejects_invalid_transition_before_execution(
    monkeypatch: pytest.MonkeyPatch, start_step: int | None
) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    circuit, _ = _circuit()
    with pytest.raises(ValueError, match="0 < lbfgs_start_step < steps"):
        fqxd.train_distributed_mps(
            circuit, steps=4, optimizer="adam_lbfgs", lbfgs_start_step=start_step
        )


def test_gradient_diagnostics_reject_missing_owned_gradient() -> None:
    parameters = (torch.tensor(1.0, requires_grad=True),)
    assert _parameter_gradient_values(parameters, ()) == ()
    with pytest.raises(
        MPSTrainingError, match="owned parameter 0: gradient is missing"
    ):
        _parameter_gradient_values(parameters, (0,))


def test_requires_explicit_distributed_lifecycle():
    circuit, _ = _circuit()
    with pytest.raises(MPSTrainingError, match="requires a live process group"):
        fqxd.train_distributed_mps(circuit, steps=1)


def test_result_never_promotes_execution_without_speedup_and_capacity_evidence():
    step = MPSStepMetrics(
        step=0,
        loss=0.1,
        forward_seconds=1.0,
        reverse_seconds=1.0,
        optimizer_seconds=0.1,
        end_to_end_seconds=2.1,
        training_compute_seconds=2.0,
        diagnostics_seconds=0.1,
        static_qr_metadata_records=2,
        dynamic_metadata_broadcasts=0,
        reverse_segment_cache_hit=True,
        gradient_bucket_cache_hit=True,
        layer_halo_message_count=1,
        layer_halo_payload_bytes=64,
        layer_halo_intra_node_bytes=64,
        layer_halo_inter_node_bytes=0,
        layer_halo_wait_seconds=0.01,
        owned_site_work=1,
        owned_bond_work=1,
        boundary_exchanges=1,
        svd_activity=1,
        qr_activity=1,
        peak_memory_bytes=128,
        useful_work_completed=True,
        gradient_bucket_count=2,
        gradient_bucket_fill_ratio=0.5,
        reverse_tape_segments=4,
        fused_reverse_segments=2,
        reverse_autograd_grad_invocations=3,
        reverse_python_dispatches=4,
        qr_factorization_count=1,
        svd_factorization_count=1,
    )
    summary = ShardedMPSTrainingResult(
        losses=(0.1,),
        completed_steps=1,
        start_step=0,
        rank=0,
        world_size=2,
        local_world_size=2,
        optimizer="adam",
        ownership=(),
        steps=(step,),
        checkpoint_files=(),
        memory_growth_bytes=0,
        suspected_memory_leak=False,
    ).summary()
    assert summary["distribution_semantics"] == "sharded_across_ranks"
    assert summary["correctness_gate_passed"] is True
    assert summary["speedup_gate_passed"] is False
    assert summary["capacity_gate_passed"] is False
    assert summary["scalability_claim_allowed"] is False
    assert summary["checkpoint_schema"] == "sharded_mps_training_checkpoint_v2"
    assert summary["checkpoint_integrity"] == "sha256_atomic_file_and_metadata"
    assert (
        summary["checkpoint_commit_protocol"]
        == "immutable_rank_shards_atomic_manifest_v1"
    )
    assert summary["checkpoint_retention_generations"] == 2
    assert summary["checkpoint_storage_semantics"] == "local_filesystem"
    assert summary["checkpoint_deserialization_policy"] == "torch_weights_only"
    assert summary["checkpoint_writer_lease"] == "exclusive_atomic_file_v1"
    assert summary["checkpoint_writer_lease_break_allowed"] is False
    assert summary["checkpoint_writer_lease_stale_seconds"] == 3600.0
    assert summary["checkpoint_writer_lease_heartbeat_count"] == 0
    step_summary = summary["step_metrics"][0]
    assert step_summary["gradient_bucket_count"] == 2
    assert step_summary["reverse_tape_segments"] == 4
    assert step_summary["reverse_autograd_grad_invocations"] == 3
    assert step_summary["qr_factorization_count"] == 1


def test_a_two_node_placement_is_reported_from_the_resolved_plan(monkeypatch):
    # `LOCAL_WORLD_SIZE` describes the world torchrun was handed, and this rank
    # was handed a single-host world. The placement the executor resolved says
    # otherwise, and the summary must follow the resolved answer rather than
    # re-deriving the topology from the environment.
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    summary = ShardedMPSTrainingResult(
        losses=(0.1,),
        completed_steps=1,
        start_step=0,
        rank=1,
        world_size=2,
        local_world_size=1,
        optimizer="sgd",
        ownership=(),
        steps=(),
        checkpoint_files=(),
        memory_growth_bytes=0,
        suspected_memory_leak=False,
    ).summary()

    assert summary["node_count"] == 2
    assert summary["world_size"] == 2
    assert summary["local_world_size"] == 1


def test_idle_rank_and_memory_growth_are_explicit_blockers():
    summary = ShardedMPSTrainingResult(
        losses=(),
        completed_steps=0,
        start_step=0,
        rank=1,
        world_size=2,
        local_world_size=2,
        optimizer="sgd",
        ownership=(),
        steps=(),
        checkpoint_files=(),
        memory_growth_bytes=1024,
        suspected_memory_leak=True,
    ).summary()
    assert "multi_step_memory_growth_suspected" in summary["blockers"]
    assert "rank_has_no_completed_site_or_bond_work" in summary["blockers"]
    assert summary["rank_useful_work"] is False


@pytest.mark.parametrize("right_dim", [1, 2, 3])
def test_mps_qr_forward_reconstructs_tiny_batched_factorization(right_dim):
    torch.manual_seed(52)
    left = torch.randn(7, 2, 2, right_dim, dtype=torch.complex64)
    right = torch.randn(7, right_dim, 2, 3, dtype=torch.complex64)

    q, updated_right = mps_qr_forward(left, right)

    expected = torch.einsum("blsm,bmtr->blstr", left, right)
    actual = torch.einsum("blsm,bmtr->blstr", q, updated_right)
    flat_q = q.reshape(7, 4, right_dim)
    gram = torch.einsum("bmi,bmj->bij", flat_q.conj(), flat_q)
    identity = torch.eye(right_dim, dtype=gram.dtype).expand_as(gram)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(gram, identity, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("completed_steps", (True, False, -1, 1.5, None))
def test_checkpoint_rejects_invalid_step_before_restoring_state(
    tmp_path: Path, completed_steps: object
) -> None:
    parameter = torch.tensor(0.31, requires_grad=True)
    path = _write_test_checkpoint(tmp_path, parameter)
    payload = torch.load(path, weights_only=True)
    payload["completed_steps"] = completed_steps
    payload["parameters"][0] = torch.tensor(7.0)
    torch.save(payload, path)
    path.with_suffix(".pt.sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "\n", encoding="ascii"
    )
    before_parameter = parameter.detach().clone()
    before_rng = torch.get_rng_state().clone()

    with pytest.raises(MPSTrainingError, match="completed step is invalid"):
        _load_test_checkpoint(tmp_path, parameter)

    torch.testing.assert_close(parameter.detach(), before_parameter)
    assert torch.equal(torch.get_rng_state(), before_rng)


@pytest.mark.parametrize(
    ("indices", "message"),
    (
        ((0, "0"), "parameter indices are duplicated"),
        ((0, "00"), "parameter indices are duplicated"),
        ((float("inf"),), "parameter indices are invalid"),
        ((float("-inf"),), "parameter indices are invalid"),
    ),
)
def test_checkpoint_rejects_invalid_parameter_indices_before_restoration(
    tmp_path: Path, indices: tuple[object, ...], message: str
) -> None:
    parameter = torch.tensor(0.31, requires_grad=True)
    path = _write_test_checkpoint(tmp_path, parameter)
    payload = torch.load(path, weights_only=True)
    payload["parameters"] = {index: torch.tensor(7.0) for index in indices}
    torch.save(payload, path)
    path.with_suffix(".pt.sha256").write_text(
        hashlib.sha256(path.read_bytes()).hexdigest() + "\n", encoding="ascii"
    )
    before_parameter = parameter.detach().clone()
    before_rng = torch.get_rng_state().clone()

    with pytest.raises(MPSTrainingError, match=message):
        _load_test_checkpoint(tmp_path, parameter)

    torch.testing.assert_close(parameter.detach(), before_parameter)
    assert torch.equal(torch.get_rng_state(), before_rng)


@pytest.mark.parametrize("optimizer_name", ("adam", "sgd"))
def test_checkpoint_restores_optimizer_for_identical_next_update(
    tmp_path: Path, optimizer_name: str
) -> None:
    parameter = torch.tensor(0.31, requires_grad=True)
    optimizer = (
        torch.optim.Adam((parameter,), lr=0.1)
        if optimizer_name == "adam"
        else torch.optim.SGD((parameter,), lr=0.1, momentum=0.9)
    )
    parameter.grad = 2 * parameter.detach()
    optimizer.step()
    saved_parameter = parameter.detach().clone()
    _write_test_checkpoint(tmp_path, parameter, optimizer=optimizer)

    parameter.grad = 2 * parameter.detach()
    optimizer.step()
    expected_next_parameter = parameter.detach().clone()
    optimizer.param_groups[0]["lr"] = 0.7

    assert _load_test_checkpoint(tmp_path, parameter, optimizer=optimizer) == 3
    torch.testing.assert_close(parameter.detach(), saved_parameter)
    assert optimizer.param_groups[0]["lr"] == 0.1
    parameter.grad = 2 * parameter.detach()
    optimizer.step()
    torch.testing.assert_close(parameter.detach(), expected_next_parameter)


@pytest.mark.parametrize(
    "bad_shape, message",
    [
        ([1, 2, 2], "must have shape"),
        ([1, 2, 3, 1], "must have shape"),
        ([2, 2, 2, 1], "batch"),
        ([1, 3, 2, 1], "bond 1"),
        ([1, 2, 2, 4], "edge bond"),
    ],
)
def test_contract_layout_validates_peer_shapes(
    bad_shape: list[int], message: str
) -> None:
    from flagquantum.runtime.executors.mps.errors import MPSReverseContractError
    from flagquantum.runtime.executors.mps.training_records import _contract_shapes

    local = [[0, 1, {"shape": [1, 1, 2, 2]}], [1, 2, {"shape": [1, 2, 2, 2]}]]
    with pytest.raises(MPSReverseContractError, match=message):
        _contract_shapes([local, {"2": {"shape": bad_shape}}], ((0, 1), (2,)))


def test_contract_layout_rejects_wrong_owner() -> None:
    from flagquantum.runtime.executors.mps.errors import MPSReverseContractError
    from flagquantum.runtime.executors.mps.training_records import _contract_shapes

    row = {"shape": [1, 1, 2, 1]}
    with pytest.raises(MPSReverseContractError, match="ownership"):
        _contract_shapes([{"1": row}, {"0": row}], ((0,), (1,)))


def test_training_layout_is_private_and_checked_on_every_step() -> None:
    from flagquantum.runtime.executors.mps.errors import MPSReverseContractError
    from flagquantum.runtime.executors.mps.state import (
        normalize_rank_owned_initial_tensors,
    )
    from flagquantum.runtime.executors.mps.training_records import _contract_shapes

    ownership = (tuple(range(11)), (11, 12))
    row = {"shape": [2, 1, 2, 1]}
    layout = _contract_shapes([[[0, 11, row]], {"11": row, "12": row}], ownership)
    assert layout == dict.fromkeys(range(13), (2, 1, 2, 1))
    value = torch.ones(2, 1, 2, 1, dtype=torch.complex64)

    def load(tensor: torch.Tensor) -> dict[int, tuple[int, int, int, int]]:
        _, _, working = normalize_rank_owned_initial_tensors(
            {11: tensor, 12: tensor},
            ownership=ownership,
            rank=1,
            world=2,
            n_qubits=13,
            device=value.device,
            dtype=value.dtype,
            _initial_shapes=layout,
        )
        return working

    first = load(value)
    first[11] = (2, 1, 2, 2)
    assert load(value)[11] == (2, 1, 2, 1)
    with pytest.raises(MPSReverseContractError, match="shape changed"):
        load(value[:1])


def test_rotation_cone_tracks_gate_order_and_shared_leaves() -> None:
    from flagquantum.core.ir.circuit import Instruction
    from flagquantum.runtime.executors.mps.training_records import (
        _outside_rotation_cone,
    )

    ops = [
        Instruction("ry", (0,), {"theta": 0.3}),
        Instruction("rxx", (0, 1), {"theta": 0.2}),
        Instruction("ry", (0,), {"theta": 0.2}),
        Instruction("ry", (2,), {"theta": 0.3}),
    ]
    indices = [(0,), (1,), (2,), (0,)]
    assert _outside_rotation_cone(ops, indices, {1: "z"}) == {2}
    assert _outside_rotation_cone(ops, indices, {0: "z"}) == set()
    assert _outside_rotation_cone(ops, indices, {2: "z"}) == {1, 2}
    ops[-1] = Instruction("ry", (2,), {"theta": 0.3}, matrix=torch.eye(2))
    assert not _outside_rotation_cone(ops, indices, {1: "z"})


def test_disagreeing_zero_proofs_keep_gradients_and_checkpoint_identity() -> None:
    from flagquantum.runtime.executors.mps.records import _StaticTapeCache
    from flagquantum.runtime.executors.mps.training_records import (
        _training_descriptor_digest,
        _training_descriptor_payload,
    )

    cache = _StaticTapeCache()
    cache.zero_gradients = frozenset({1})
    first = {0: {"shape": [1, 1, 2, 1]}}
    second = {1: {"shape": [1, 1, 2, 1]}}
    payload = _training_descriptor_payload(first, None, 2, cache)
    assert _training_descriptor_digest(
        (payload, second), ((0,), (1,)), cache
    ) == _descriptor_digest((first, second))
    assert not cache.zero_gradients


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_small_gloo_owner_rows_preserve_padding_and_group(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    from flagquantum.runtime.executors.mps import training_engine as engine

    group = object()
    monkeypatch.setattr(engine, "_resolve_process_group", lambda: group)
    monkeypatch.setattr(engine.dist, "get_backend", lambda g: "gloo")
    expected = torch.tensor([1.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0], dtype=dtype)
    calls = []

    def exchange(rows: torch.Tensor, sent: torch.Tensor, **kwargs: object) -> None:
        assert kwargs == {"group": group}
        assert sent.dtype == rows.dtype == dtype
        calls.append(sent.clone())
        rows.copy_(expected)

    monkeypatch.setattr(engine.dist, "all_to_all_single", exchange)
    for rank in range(4):
        params = tuple(
            torch.tensor(v if owner == rank else -1.0, dtype=dtype)
            for v, owner in zip((1.0, 2.0, 3.0), (0, 0, 2), strict=True)
        )
        buckets = _parameter_broadcast_buckets(
            params, (0, 0, 2), max_bucket_bytes=1024, world_size=4, rank=rank
        )
        assert _broadcast_parameters(params, buckets) == (
            1,
            3 * expected.element_size(),
        )
        assert torch.equal(calls[rank], expected.view(4, 2)[rank].repeat(4))
        assert torch.equal(torch.stack(params), expected[[0, 1, 4]])
    assert len(calls) == 4


@pytest.mark.parametrize("dtype,width", [(torch.float16, 1), (torch.float64, 16385)])
def test_owner_rows_fall_back_for_other_types_and_large_byte_counts(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, width: int
) -> None:
    from flagquantum.runtime.executors.mps import metadata_transport as transport

    group = torch.distributed.ProcessGroup(1, 4)
    value = torch.ones(width, dtype=dtype)
    rows = torch.empty(4 * width, dtype=dtype)
    calls = []

    def gather(out: torch.Tensor, sent: torch.Tensor, **kwargs: object) -> None:
        assert out is rows and sent is value
        calls.append(kwargs["group"])

    monkeypatch.setattr(transport.dist, "get_backend", lambda g: "gloo")
    monkeypatch.setattr(transport.dist, "all_gather_single", gather, raising=False)
    transport._gather_equal_rows(rows, value, group, 4)
    assert calls == [group]


def _reference_bytes(value: torch.Tensor) -> bytes:
    """Read logical CPU bytes without NumPy or the production storage helpers."""
    flat = value.detach().resolve_conj().resolve_neg().contiguous().flatten()
    return bytes(flat.view(torch.uint8).tolist())


@pytest.mark.parametrize("mixed", [False, True])
def test_distinct_tensor_runs_preserve_checkpoint_and_shapes(mixed: bool) -> None:
    from flagquantum.runtime.executors.mps.records import _StaticTapeCache
    from flagquantum.runtime.executors.mps.training_records import (
        _training_descriptor_digest,
        _training_descriptor_payload,
    )

    # Exercise numeric site ordering, a run over the digest chunk boundary,
    # and an independently encoded neighbor with the same interior bond.
    owners = (tuple(range(1030)), tuple(range(1030, 1062)))
    initial = {
        q: torch.full(
            (1, 1 if q == 0 else 2, 2, 1 if q == 1061 else 2),
            float(q),
            dtype=torch.complex64 if q < 1028 else torch.complex128,
        )
        for q in reversed(range(1062))
    }
    descriptors = {
        q: {
            "shape": tuple(t.shape),
            "dtype": str(t.dtype),
            "sha256": hashlib.sha256(_reference_bytes(t)).hexdigest(),
        }
        for q, t in initial.items()
    }
    cache = _StaticTapeCache()
    messages = []
    for rank, sites in enumerate(owners):
        local = {q: descriptors[q] for q in reversed(sites)}
        payload = _training_descriptor_payload(
            local,
            {q: initial[q] for q in sites},
            2,
            None if mixed and rank else cache,
        )
        if rank == 0:
            assert len(json.dumps(payload)) < 0.6 * len(json.dumps(local))
        messages.append(json.loads(json.dumps(payload, sort_keys=True)))
    expected = hashlib.sha256(
        json.dumps(descriptors, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert _training_descriptor_digest(tuple(messages), owners, cache) == expected
    if mixed:
        assert cache.initial_shapes is None
    else:
        assert cache.initial_shapes == {q: tuple(t.shape) for q, t in initial.items()}


def test_shape_run_fallback_keeps_irregular_layout_and_overwrite_order() -> None:
    from flagquantum.runtime.executors.mps.training_records import _group_tensor_digests

    descriptors = {
        q: {"dtype": "torch.complex64", "shape": [1, 2, 2, 2], "sha256": f"{q:064x}"}
        for q in range(64)
    }
    runs = _group_tensor_digests(descriptors)
    assert isinstance(runs, list) and len(runs) == 1
    overwritten = {**descriptors, 10: descriptors[0]}
    assert _descriptor_digest((runs, [[10, 11, descriptors[0]]])) == _descriptor_digest(
        (overwritten,)
    )
    irregular = {
        q: {**desc, "shape": [1, q + 1, 2, q + 2]} for q, desc in descriptors.items()
    }
    assert _group_tensor_digests(irregular) is irregular


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_cpu_site_digest_respects_offset_flags_and_version(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flagquantum.runtime.executors.mps import training_records as records

    storage = torch.randn(6, 2, 2, 3, dtype=dtype)
    site = storage[2:4]
    assert site.is_contiguous() and site.storage_offset() > 0
    cache: dict[tuple[int, int], str] = {}
    original = records._logical_tensor_digest
    fallback = []

    def slow(value: torch.Tensor, chunk_bytes: int) -> str:
        fallback.append(id(value))
        return original(value, chunk_bytes)

    monkeypatch.setattr(records, "_logical_tensor_digest", slow)
    before = records._tensor_digest(site, cache)
    assert before == hashlib.sha256(_reference_bytes(site)).hexdigest()
    site.add_(1)
    after = records._tensor_digest(site, cache)
    assert (
        after != before and after == hashlib.sha256(_reference_bytes(site)).hexdigest()
    )
    assert not fallback
    views = [site.conj(), torch._neg_view(site), site.transpose(1, 3)]
    for view in views:
        expected = _reference_bytes(view)
        assert (
            records._tensor_digest(view, cache) == hashlib.sha256(expected).hexdigest()
        )
    assert fallback == [id(view) for view in views]


def test_single_rank_digest_groups_shapes_without_static_vote() -> None:
    from flagquantum.runtime.executors.mps.records import _StaticTapeCache
    from flagquantum.runtime.executors.mps.training_records import (
        _training_descriptor_digest,
        _training_descriptor_payload,
    )

    initial = {i: torch.full((1, 1, 2, 1), i, dtype=torch.complex64) for i in range(64)}
    descriptors = {
        i: {
            "shape": list(t.shape),
            "dtype": str(t.dtype),
            "sha256": hashlib.sha256(_reference_bytes(t)).hexdigest(),
        }
        for i, t in initial.items()
    }
    cache = _StaticTapeCache()
    payload = _training_descriptor_payload(descriptors, initial, 1, cache)
    assert isinstance(payload, list) and len(payload) == 1
    received = json.loads(json.dumps(payload))
    assert _training_descriptor_digest(
        (received,), (tuple(initial),), cache
    ) == _descriptor_digest((descriptors,))
    assert cache.initial_shapes is None


def test_cpu_site_digest_materializes_storage_free_zeros() -> None:
    from flagquantum.runtime.executors.mps.training_records import _tensor_digest

    make_zero = getattr(torch, "_efficientzerotensor", None)
    if make_zero is None:
        pytest.skip("This PyTorch build does not expose storage-free zeros")
    value = make_zero((1, 4, 2, 4), dtype=torch.complex64, device="cpu")
    assert _tensor_digest(value, {}) == hashlib.sha256(bytes(value.nbytes)).hexdigest()


@pytest.mark.parametrize("total", [1, 2, 3, 37])
@pytest.mark.parametrize("bond", [1, 4])
def test_generated_runs_match_per_site_checkpoint(total: int, bond: int) -> None:
    from flagquantum.runtime.executors.mps.training_records import (
        _descriptor_digest,
        _generated_descriptors,
    )

    descriptors = {
        q: {
            "shape": (3, 1 if q == 0 else bond, 2, 1 if q == total - 1 else bond),
            "initializer": "flagquantum_rank_owned_mps_v1",
        }
        for q in range(total)
    }
    expected = hashlib.sha256(
        json.dumps(descriptors, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    for width in {1, 2, total, max(total - 1, 1)}:
        payloads = []
        for start in range(0, total, width):
            sites = tuple(range(start, min(total, start + width)))
            shapes, runs = _generated_descriptors(sites, total, 3, bond)
            assert shapes == {q: descriptors[q]["shape"] for q in sites}
            assert len(runs) <= (1 if bond == 1 else 3)
            assert {q: desc for a, b, desc in runs for q in range(a, b)} == {
                q: descriptors[q] for q in sites
            }
            payloads.append(json.loads(json.dumps(runs)))
        assert _descriptor_digest(payloads) == expected


def test_generated_digest_hits_still_process_votes_and_remote_changes() -> None:
    from flagquantum.runtime.executors.mps.records import _StaticTapeCache
    from flagquantum.runtime.executors.mps.training_records import (
        _generated_descriptors,
        _generated_digest,
        _training_descriptor_digest,
        _with_zero_signature,
    )

    owners = (tuple(range(512)), tuple(range(512, 1024)))
    cache = _StaticTapeCache()
    cache.zero_gradients = frozenset({2})
    left, right = (_generated_descriptors(sites, 1024, 2, 4)[1] for sites in owners)
    voted = _with_zero_signature(left, cache)
    expected = _descriptor_digest((left, right))
    _generated_digest.cache_clear()
    try:
        assert (
            _training_descriptor_digest(
                (voted, _with_zero_signature(right, cache)), owners, cache
            )
            == expected
        )
        assert cache.zero_gradients
        assert _training_descriptor_digest((voted, right), owners, cache) == expected
        assert not cache.zero_gradients
        assert _generated_digest.cache_info().hits == 1
        for batch in range(3, 22):
            right[0][2]["shape"] = [batch, 4, 2, 4]
            actual = _training_descriptor_digest((left, right), owners, None)
            assert actual == _descriptor_digest((left, right))
            assert actual != expected
        assert _generated_digest.cache_info().currsize == 16
        assert _generated_digest.cache_info().misses == 20
    finally:
        _generated_digest.cache_clear()


def test_generated_digest_excludes_explicit_and_noninteger_shapes() -> None:
    from flagquantum.runtime.executors.mps.training_records import (
        _generated_descriptors,
        _generated_digest,
        _training_descriptor_digest,
    )

    owners = (tuple(range(1024)),)
    _, runs = _generated_descriptors(owners[0], 1024, 1, 1)
    before = _generated_digest.cache_info()
    for descriptor in (
        {**runs[0][2], "shape": [1.0, 1, 2, 1]},
        {**runs[0][2], "extra": "v2"},
        {"shape": [1, 1, 2, 1], "dtype": "torch.complex64", "sha256": "a" * 64},
    ):
        rows = ([(0, 1024, descriptor)],)
        assert _training_descriptor_digest(rows, owners, None) == _descriptor_digest(
            rows
        )
    assert _generated_digest.cache_info() == before


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_staged_site_bytes(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    from flagquantum.runtime.executors.mps import training_records as records

    rows = torch.arange(261 * 4).to(dtype).reshape(261, 2, 1, 2, 1)
    rows.imag.copy_(-rows.real)
    rows[1].real.fill_(-0.0)
    rows[2].imag.fill_(float("nan"))
    rows.requires_grad_()
    sites = dict(enumerate(rows[1:].unbind()))
    sites[500] = sites[0]
    sites[501] = sites[1].conj()
    sites[502] = sites[2].transpose(0, 2)
    cache: dict[tuple[int, int], str] = {}
    sizes = []
    read = records._cpu_chunk_bytes

    def count(chunk: torch.Tensor) -> bytes:
        assert not chunk.requires_grad
        sizes.append(chunk.nbytes)
        return read(chunk)

    with monkeypatch.context() as scoped:
        scoped.setattr(records, "_cpu_chunk_bytes", count)
        records._prefill_site_digests(sites, cache)
    assert sizes == [128 * sites[0].nbytes] * 2
    assert len(cache) == 256
    for site in sites.values():
        expected = hashlib.sha256(_reference_bytes(site)).hexdigest()
        assert records._tensor_digest(site, cache) == expected


def test_staging_capacity_and_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flagquantum.runtime.executors.mps import training_records as records

    rows = torch.zeros(16, 1, 64, 2, 64, dtype=torch.complex128)
    sites = dict(enumerate(rows.unbind()))
    cache: dict[tuple[int, int], str] = {}
    stack = torch.stack
    calls = 0

    def limited(block: tuple[torch.Tensor, ...]) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert len(block) == 8
        if calls == 2:
            raise torch.OutOfMemoryError("staging failed")
        return stack(block)

    monkeypatch.setattr(torch, "stack", limited)
    records._prefill_site_digests(sites, cache)
    assert calls == 2 and len(cache) == 8
    rows[0].add_(1)
    for site in sites.values():
        assert (
            records._tensor_digest(site, cache)
            == hashlib.sha256(_reference_bytes(site)).hexdigest()
        )
