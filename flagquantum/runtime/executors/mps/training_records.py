"""Result records for owner-sharded MPS training."""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import torch

from flagquantum.runtime.distributed import placement as _placement

from ....core.ir.circuit import Instruction
from ....simulation import matrices
from .errors import MPSReverseContractError
from .records import MPSReverseTapeRecord, _StaticTapeCache
from .reverse_observables import _standard_identity
from .state import _expand_shape_runs


@dataclass(frozen=True)
class _ParameterAllGatherBucket:
    indices_by_owner: tuple[tuple[int, ...], ...]
    input_buffer: torch.Tensor
    output_buffer: torch.Tensor
    pack_targets: tuple[torch.Tensor, ...]
    pack_sources: tuple[torch.Tensor, ...]
    unpack_targets: tuple[torch.Tensor, ...]
    unpack_sources: tuple[torch.Tensor, ...]
    payload_bytes: int
    broadcast_owner: int | None


def _outside_rotation_cone(
    instructions: Sequence[Instruction],
    indices: Sequence[tuple[int, ...]],
    observable: Mapping[int, str] | None,
) -> frozenset[int]:
    """Identify leaves whose every use cancels in a single Pauli expectation."""
    if observable is not None and type(observable) is not dict:
        return frozenset()
    support = set(observable or {0: "z"})
    if not _standard_identity(matrices.gate_entry("i")):
        return frozenset()
    outside: set[int] = set()
    active: set[int] = set()
    for gate, leaves in zip(reversed(instructions), reversed(indices), strict=True):
        if (
            gate.name not in {"rx", "ry", "rz", "rxx", "ryy", "rzz"}
            or gate.matrix is not None
            or matrices.gate_entry(gate.name)
            is not getattr(matrices, gate.name + "_mat")
        ):
            return frozenset()
        # A disjoint unitary cancels against its adjoint for any input,
        # including an entangled MPS. Keep every use of a shared leaf if
        # even one of its operations can influence the observable.
        if support.isdisjoint(gate.wires):
            outside.update(leaves)
        else:
            active.update(leaves)
            support.update(gate.wires)
    return frozenset(outside - active)


def _generated_descriptors(
    sites: tuple[int, ...], total: int, batch: int, bond: int
) -> tuple[dict[int, tuple[int, ...]], list[tuple[int, int, dict[str, Any]]]]:
    """Build at most three shape runs for a validated contiguous shard."""
    interior = (batch, bond, 2, bond)
    shapes: dict[int, tuple[int, ...]] = dict.fromkeys(sites, interior)
    start, stop = sites[0], sites[-1] + 1
    cuts = [start]
    if bond != 1:
        if start == 0:
            shapes[0] = (batch, 1, 2, bond if total > 1 else 1)
            if stop > 1:
                cuts.append(1)
        if stop == total and total > 1:
            shapes[stop - 1] = (batch, bond, 2, 1)
            if cuts[-1] < stop - 1:
                cuts.append(stop - 1)
    cuts.append(stop)
    return shapes, [
        (a, b, {"shape": shapes[a], "initializer": "flagquantum_rank_owned_mps_v1"})
        for a, b in pairwise(cuts)
    ]


def _training_descriptor_payload(
    local_descriptors: Mapping[int, Mapping[str, Any]],
    initial_mps_tensors: Mapping[int, torch.Tensor] | None,
    world: int,
    tape_cache: _StaticTapeCache | None,
) -> Any:
    # Share the reuse decision in the same exchange. Custom mappings
    # can supply different tensors on each read, even on just one rank.
    payload: Any = _compact_descriptors(local_descriptors)
    if (
        tape_cache is not None
        and type(initial_mps_tensors) is dict
        and all(type(t) is torch.Tensor for t in initial_mps_tensors.values())
    ):
        if isinstance(payload, dict) and len(payload) >= 32:
            payload = _group_tensor_digests(local_descriptors)
        # One rank still builds the same numeric-key checkpoint digest,
        # but has no peer with which to negotiate shape reuse.
        if world > 1:
            payload = {"static": payload}
    return _with_zero_signature(payload, tape_cache)


def _with_zero_signature(payload: Any, tape_cache: _StaticTapeCache | None) -> Any:
    if tape_cache is not None and tape_cache.zero_gradients:
        payload = {"zeros": _zero_signature(tape_cache), "data": payload}
    return payload


def _zero_signature(cache: _StaticTapeCache) -> str:
    # Bound the vote even when the circuit has many independent leaves.
    return hashlib.sha256(json.dumps(sorted(cache.zero_gradients)).encode()).hexdigest()


def _training_descriptor_digest(
    gathered: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    cache: _StaticTapeCache | None,
) -> str:
    if any(isinstance(row, dict) and "zeros" in row for row in gathered):
        # Local observable dictionaries may differ. Only use a proof
        # shared by every participant, without an extra collective.
        signature = _zero_signature(cache) if cache is not None else None
        if cache is not None and not all(
            isinstance(row, dict) and row.get("zeros") == signature for row in gathered
        ):
            cache.zero_gradients = frozenset()
        gathered = tuple(
            row["data"] if isinstance(row, dict) and "zeros" in row else row
            for row in gathered
        )
    if any(isinstance(row, dict) and "static" in row for row in gathered):
        descriptors = tuple(
            row.get("static", row) if isinstance(row, dict) else row for row in gathered
        )
        if cache is not None and all(
            isinstance(row, dict) and "static" in row for row in gathered
        ):
            cache.initial_shapes = _contract_shapes(descriptors, ownership)
        gathered = descriptors
    # Reuse only the pure expansion after all collective votes. For short
    # chains the extra key construction can cost as much as the digest.
    if ownership[-1][-1] >= 1023 and len(gathered) <= 64:
        runs = []
        for row in gathered:
            if not isinstance(row, list) or not 1 <= len(row) <= 3:
                return _descriptor_digest(gathered)
            for start, stop, desc in row:
                shape = desc.get("shape")
                if (
                    len(desc) != 2
                    or desc.get("initializer") != "flagquantum_rank_owned_mps_v1"
                    or not isinstance(shape, (tuple, list))
                    or len(shape) != 4
                    or any(type(dim) is not int for dim in shape)
                ):
                    return _descriptor_digest(gathered)
                runs.append((start, stop, tuple(shape)))
        return _generated_digest(tuple(runs))
    return _descriptor_digest(gathered)


@lru_cache(maxsize=16)
def _generated_digest(runs: tuple[tuple[int, int, tuple[int, ...]], ...]) -> str:
    """Cache immutable shape runs in rank order, never tensors or training state."""
    return _descriptor_digest(
        [
            [
                (
                    start,
                    stop,
                    {"shape": shape, "initializer": "flagquantum_rank_owned_mps_v1"},
                )
                for start, stop, shape in runs
            ]
        ]
    )


def _prefill_site_digests(
    sites: dict[int, torch.Tensor], cache: dict[tuple[int, int], str]
) -> None:
    """Stage small, dense initial sites together for one host copy per block."""
    if len(sites) < 8:
        return
    device = next(iter(sites.values())).device
    pending: dict[tuple[int, int], torch.Tensor] = {}

    def flush() -> None:
        if len(pending) >= 8:
            with torch.no_grad():
                host = torch.stack(tuple(pending.values())).cpu().contiguous()
            raw = memoryview(_cpu_chunk_bytes(host))
            width = len(raw) // len(pending)
            for i, key in enumerate(pending):
                cache[key] = hashlib.sha256(
                    raw[i * width : (i + 1) * width]
                ).hexdigest()
        pending.clear()

    try:
        previous = None
        for tensor in sites.values():
            if tensor is previous:
                continue
            previous = tensor
            if (
                type(tensor) is not torch.Tensor
                or tensor.device != device
                or tensor.layout != torch.strided
                or tensor.dtype not in (torch.complex64, torch.complex128)
                or tensor.ndim != 4
                or tensor.is_nested
                or any(getattr(tensor, "names", ()))
                or not tensor.is_contiguous()
                or tensor.is_conj()
                or tensor.is_neg()
                or not 0 < tensor.nbytes <= 128 * 1024
            ):
                continue
            key = (id(tensor), int(tensor._version))
            if key in cache or key in pending:
                continue
            if pending:
                first = next(iter(pending.values()))
                if first.shape != tensor.shape or first.dtype != tensor.dtype:
                    flush()
            pending[key] = tensor
            if len(pending) >= min(128, (1 << 20) // tensor.nbytes):
                flush()
        flush()
    except torch.OutOfMemoryError:
        # Completed rows remain valid. Missing versions use the original
        # per-site reader, which requires no device staging allocation.
        return


def _tensor_digest(
    tensor: torch.Tensor, digest_cache: dict[tuple[int, int], str]
) -> str:
    cache_key = (id(tensor), int(tensor._version))
    cached = digest_cache.get(cache_key)
    if cached is not None:
        return cached
    chunk_bytes = 8 * 1024 * 1024
    if (
        type(tensor) is torch.Tensor
        and tensor.device.type == "cpu"
        and tensor.layout == torch.strided
        and tensor.dtype in (torch.complex64, torch.complex128)
        and tensor.is_contiguous()
        and not tensor.is_conj()
        and not tensor.is_neg()
        and 0 < tensor.nbytes <= chunk_bytes
    ):
        # data_ptr starts at the logical storage offset. For a dense CPU
        # site with no lazy flags its bytes already have the checkpoint order.
        raw_bytes = _cpu_chunk_bytes(tensor)
        result = hashlib.sha256(raw_bytes).hexdigest()
    else:
        result = _logical_tensor_digest(tensor, chunk_bytes)
    digest_cache[cache_key] = result
    return result


def _cpu_chunk_bytes(chunk: torch.Tensor) -> bytes:
    """Read a nonempty contiguous CPU chunk, materializing storage if needed."""
    pointer = chunk.data_ptr()
    if not pointer:
        # PyTorch can represent a nonempty zero tensor without backing memory.
        chunk = chunk.clone()
        pointer = chunk.data_ptr()
        if not pointer:
            raise MPSReverseContractError("initial MPS tensor has no readable storage")
    return ctypes.string_at(pointer, chunk.nbytes)


def _logical_tensor_digest(tensor: torch.Tensor, chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    value = tensor.detach().resolve_conj().resolve_neg().contiguous()
    # PyTorch 2.13 rejects a direct complex-to-byte view for some otherwise
    # contiguous MPS layouts because the complex element stride is not a
    # byte stride.  Expose real/imag channels first so checkpoint identity
    # remains a byte-exact digest for both real and complex tensors.
    if value.is_complex():
        value = torch.view_as_real(value)
    raw = value.contiguous().view(torch.uint8).reshape(-1)
    for start in range(0, raw.numel(), chunk_bytes):
        chunk = raw[start : start + chunk_bytes].cpu()
        digest.update(_cpu_chunk_bytes(chunk))
    return digest.hexdigest()


def _contract_shapes(
    descriptors: Sequence[Any], ownership: tuple[tuple[int, ...], ...]
) -> dict[int, tuple[int, int, int, int]]:
    """Recover the global layout from the existing checkpoint exchange."""

    def runs() -> Iterator[tuple[int, int, int, int, int]]:
        for payload, sites in zip(descriptors, ownership, strict=True):
            # The JSON gather sorts integer keys before encoding them.
            rows = (
                ((int(q), int(q) + 1, desc) for q, desc in payload.items())
                if isinstance(payload, dict)
                else payload
            )
            expected = sites[0]
            for start, stop, desc in rows:
                if start != expected or not start < stop <= sites[-1] + 1:
                    raise MPSReverseContractError(
                        "initial MPS qubits differ from ownership"
                    )
                shape = desc["shape"]
                if len(shape) != 4 or shape[2] != 2:
                    raise MPSReverseContractError(
                        f"initial MPS tensor {start} must have shape [batch,left,2,right]"
                    )
                yield start, stop, shape[0], shape[1], shape[3]
                expected = stop
            if expected != sites[-1] + 1:
                raise MPSReverseContractError(
                    "initial MPS qubits differ from ownership"
                )

    return _expand_shape_runs(runs(), ownership[-1][-1] + 1)


def _compact_descriptors(
    descriptors: Mapping[int, Mapping[str, Any]],
) -> Mapping[int, Mapping[str, Any]] | list[tuple[int, int, Mapping[str, Any]]]:
    """Coalesce consecutive sites with identical checkpoint metadata."""
    runs: list[tuple[int, int, Mapping[str, Any]]] = []
    for site in sorted(descriptors):
        descriptor = descriptors[site]
        if runs and runs[-1][1] == site and runs[-1][2] == descriptor:
            runs[-1] = (runs[-1][0], site + 1, descriptor)
        else:
            # Avoid sending two endpoints for each distinct site. Each
            # rank can fall back independently within the same collective.
            if len(runs) >= len(descriptors) // 2:
                return descriptors
            runs.append((site, site + 1, descriptor))
    return runs


def _group_tensor_digests(
    descriptors: Mapping[int, Mapping[str, Any]],
) -> Mapping[int, Mapping[str, Any]] | list[tuple[int, int, dict[str, Any]]]:
    """Send one shape and dtype for adjacent sites with distinct tensor bytes."""
    runs: list[tuple[int, int, dict[str, Any]]] = []
    for site in sorted(descriptors):
        item = descriptors[site]
        if runs:
            start, stop, previous = runs[-1]
            if (
                stop == site
                and previous["shape"] == item["shape"]
                and previous["dtype"] == item["dtype"]
            ):
                previous["sha256"].append(item["sha256"])
                runs[-1] = (start, site + 1, previous)
                continue
        if len(runs) >= len(descriptors) // 6:
            return descriptors
        runs.append((site, site + 1, {**item, "sha256": [item["sha256"]]}))
    return runs


def _descriptor_digest(gathered: Sequence[Any]) -> str:
    """Hash the original numeric-key JSON without expanding repeated descriptors."""
    if all(isinstance(payload, list) for payload in gathered):
        runs = sorted(
            (run for payload in gathered for run in payload), key=lambda run: run[0]
        )
        # Per-run JSON calls cost more than bulk encoding on short runs.
        sites = sum(stop - start for start, stop, _ in runs)
        if sites >= 6 * len(runs) and all(
            left[1] <= right[0] for left, right in pairwise(runs)
        ):
            digest = hashlib.sha256(b"{")
            separator = b""
            for start, stop, descriptor in runs:
                hashes = descriptor.get("sha256")
                if isinstance(hashes, list):
                    # Recreate the same sorted JSON as individual descriptors.
                    # Each SHA-256 hex string is already safe inside JSON quotes.
                    prefix, suffix = (
                        json.dumps(
                            {**descriptor, "sha256": ""},
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        .encode()
                        .split(b'"sha256":""')
                    )
                    prefix = b'":' + prefix + b'"sha256":"'
                    suffix = b'"' + suffix
                else:
                    suffix = (
                        b'":'
                        + json.dumps(
                            descriptor, sort_keys=True, separators=(",", ":")
                        ).encode()
                    )
                # Bound scratch storage even for a single very long run.
                for first in range(start, stop, 1024):
                    sites_in_chunk = range(first, min(first + 1024, stop))
                    digest.update(separator)
                    if isinstance(hashes, list):
                        digest.update(
                            b",".join(
                                b'"%d' % site
                                + prefix
                                + hashes[site - start].encode()
                                + suffix
                                for site in sites_in_chunk
                            )
                        )
                    else:
                        digest.update(
                            b",".join(b'"%d' % site + suffix for site in sites_in_chunk)
                        )
                    separator = b","
            digest.update(b"}")
            return digest.hexdigest()

    # Mixed representations or overlapping sites retain rank-order overwrite semantics.
    global_descriptors: dict[int, Any] = {}
    for payload in gathered:
        if isinstance(payload, dict):
            global_descriptors.update(
                (int(site), desc) for site, desc in payload.items()
            )
        else:
            for start, stop, descriptor in payload:
                hashes = descriptor.get("sha256")
                if isinstance(hashes, list):
                    for site, value in zip(range(start, stop), hashes, strict=True):
                        global_descriptors[site] = {**descriptor, "sha256": value}
                else:
                    global_descriptors.update(
                        dict.fromkeys(range(start, stop), descriptor)
                    )
    content = json.dumps(global_descriptors, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def summarize_owned_reverse_work(
    records: Sequence[MPSReverseTapeRecord], rank: int
) -> tuple[int, int, int, int, float, int, int]:
    owned_site = 0
    owned_bond = 0
    two_site_splits = 0
    truncated_splits = 0
    discarded_weight = 0.0
    qr_activity = 0
    largest_realized_bond = 1
    for record in records:
        if record.compute_owner != rank:
            continue
        if record.kind == "one_site":
            owned_site += 1
        else:
            owned_bond += 1
        if record.kind == "two_site":
            two_site_splits += 1
            discarded_weight += record.discarded_weight
            if record.kept_rank is not None:
                largest_realized_bond = max(largest_realized_bond, record.kept_rank)
                if (
                    record.original_rank is not None
                    and record.kept_rank < record.original_rank
                ):
                    truncated_splits += 1
        if record.kind.startswith("canonicalize"):
            qr_activity += 1
    return (
        owned_site,
        owned_bond,
        two_site_splits,
        truncated_splits,
        discarded_weight,
        qr_activity,
        largest_realized_bond,
    )


def summarize_boundary_reverse_work(
    records: Sequence[MPSReverseTapeRecord], rank: int, element_size: int
) -> tuple[int, int, tuple[dict[str, Any], ...]]:
    boundaries = 0
    boundary_bytes = 0
    bond_updates = []
    for record in records:
        if record.communication_peer is None or rank not in record.owner_ranks:
            continue
        boundaries += 1
        record_bytes = sum(
            math.prod(shape) * element_size
            for shape in record.input_shapes + record.output_shapes
        )
        boundary_bytes += record_bytes
        if record.kind != "two_site":
            continue
        bond_updates.append(
            {
                "operation_id": record.operation_id,
                "bond": min(record.wires),
                "owner_ranks": record.owner_ranks,
                "compute_owner": record.compute_owner,
                "original_rank": record.original_rank,
                "kept_rank": record.kept_rank,
                "discarded_weight": record.discarded_weight,
                "communication_peer": record.communication_peer,
                "communication_sequence": record.communication_sequence,
                "input_shapes": record.input_shapes,
                "output_shapes": record.output_shapes,
                "payload_bytes": record_bytes,
                "forward_transport": "batched_isend_irecv",
                "reverse_transport": "batched_isend_irecv",
            }
        )
    return boundaries, boundary_bytes, tuple(bond_updates)


@dataclass(frozen=True)
class MPSOptimizerOwnership:
    parameter_index: int
    owner_rank: int
    optimizer_state_local: bool
    gradient_route: str
    update_route: str


@dataclass(frozen=True)
class MPSStepMetrics:
    step: int
    loss: float
    forward_seconds: float
    reverse_seconds: float
    optimizer_seconds: float
    end_to_end_seconds: float
    training_compute_seconds: float
    diagnostics_seconds: float
    static_qr_metadata_records: int
    dynamic_metadata_broadcasts: int
    reverse_segment_cache_hit: bool
    gradient_bucket_cache_hit: bool
    layer_halo_message_count: int
    layer_halo_payload_bytes: int
    layer_halo_intra_node_bytes: int
    layer_halo_inter_node_bytes: int
    layer_halo_wait_seconds: float
    owned_site_work: int
    owned_bond_work: int
    boundary_exchanges: int
    svd_activity: int
    qr_activity: int
    peak_memory_bytes: int
    useful_work_completed: bool
    two_site_splits: int = 0
    truncated_splits: int = 0
    discarded_weight: float = 0.0
    boundary_forward_exchanges: int = 0
    boundary_reverse_exchanges: int = 0
    boundary_bytes: int = 0
    bond_updates: tuple[dict[str, Any], ...] = ()
    allocated_memory_bytes: int = 0
    reserved_memory_bytes: int = 0
    tape_memory_bytes: int = 0
    optimizer_memory_bytes: int = 0
    communication_buffer_bytes: int = 0
    gradient_collective_count: int = 0
    gradient_collective_bytes: int = 0
    gradient_bucket_count: int = 0
    gradient_bucket_fill_ratio: float = 0.0
    reverse_tape_segments: int = 0
    fused_reverse_segments: int = 0
    reverse_autograd_grad_invocations: int = 0
    reverse_python_dispatches: int = 0
    qr_factorization_count: int = 0
    svd_factorization_count: int = 0
    objective_scan_pairs: int = 0
    objective_scan_forward_messages: int = 0
    objective_scan_reverse_messages: int = 0
    objective_execution: str = "single_observable_scan"
    learning_rate: float = 0.0
    largest_realized_bond: int = 1
    forward_peak_memory_bytes: int = 0
    reverse_peak_memory_bytes: int = 0
    optimizer_stage: str = "sgd"
    objective_evaluations: int = 1
    parameter_gradients: tuple[tuple[int, float], ...] = ()
    parameter_values: tuple[tuple[int, float], ...] = ()
    optimizer_collective_count: int = 0
    optimizer_collective_bytes: int = 0
    lbfgs_history_length: int = 0
    adjoint_tensor_bytes: int = 0
    forward_tensor_bytes: int = 0
    boundary_gradient_buffer_bytes: int = 0
    canonicalization_temporary_bytes: int = 0
    truncation_temporary_bytes: int = 0


@dataclass(frozen=True)
class ShardedMPSTrainingResult:
    losses: tuple[float, ...]
    completed_steps: int
    start_step: int
    rank: int
    world_size: int
    local_world_size: int
    optimizer: str
    ownership: tuple[MPSOptimizerOwnership, ...]
    steps: tuple[MPSStepMetrics, ...]
    checkpoint_files: tuple[str, ...]
    memory_growth_bytes: int
    suspected_memory_leak: bool
    checkpoint_contract_fingerprint: str = ""
    memory_warmup_steps: int = 0
    communication_setup_seconds: float = 0.0
    site_kernel_execution: str = "eager"
    site_kernel_selection_reason: str = "explicit_eager"
    site_ownership: tuple[tuple[int, ...], ...] = ()
    site_ownership_policy: str = "balanced"
    checkpoint_retention_generations: int | None = 2
    checkpoint_pruned_files: tuple[str, ...] = ()
    checkpoint_write_seconds: float = 0.0
    checkpoint_commit_seconds: float = 0.0
    checkpoint_prune_seconds: float = 0.0
    checkpoint_bytes_written: int = 0
    checkpoint_retained_bytes: int = 0
    checkpoint_free_space_reserve_bytes: int = 1 << 30
    checkpoint_min_free_bytes_observed: int = 0
    checkpoint_estimated_generation_bytes: int = 0
    checkpoint_storage_semantics: str = "local_filesystem"
    checkpoint_storage_probe_seconds: float = 0.0
    checkpoint_overwrite_allowed: bool = False
    checkpoint_deserialization_policy: str = "torch_weights_only"
    checkpoint_writer_lease: str = "exclusive_atomic_file_v1"
    checkpoint_writer_lease_break_allowed: bool = False
    checkpoint_writer_lease_stale_seconds: float = 3600.0
    checkpoint_writer_lease_heartbeat_count: int = 0
    checkpoint_writer_lease_heartbeat_seconds: float = 0.0

    def summary(self) -> dict[str, Any]:
        sharded = self.world_size > 1
        work = tuple(asdict(item) for item in self.steps)
        idle = not any(item.useful_work_completed for item in self.steps)
        blockers = [
            "release_speedup_evidence_not_attached",
            "release_capacity_evidence_not_attached",
            "multi_gpu_scaling_report_not_attached",
        ]
        if idle:
            blockers.append("rank_has_no_completed_site_or_bond_work")
        if self.suspected_memory_leak:
            blockers.append("multi_step_memory_growth_suspected")
        return {
            "executor": "pytorch_native_sharded_mps_training_v1",
            "distribution_semantics": (
                "sharded_across_ranks" if sharded else "single_device_fast_path"
            ),
            "rank": self.rank,
            "world_size": self.world_size,
            "local_world_size": self.local_world_size,
            "node_count": _placement.resolve_node_count(
                self.world_size, self.local_world_size
            ),
            "optimizer": self.optimizer,
            "completed_steps": self.completed_steps,
            "start_step": self.start_step,
            "losses": self.losses,
            "optimizer_state_ownership_semantics": (
                "sharded_across_ranks" if sharded else "single_device_fast_path"
            ),
            "optimizer_ownership": tuple(asdict(item) for item in self.ownership),
            "step_metrics": work,
            "memory_growth_bytes": self.memory_growth_bytes,
            "suspected_memory_leak": self.suspected_memory_leak,
            "checkpoint_files": self.checkpoint_files,
            "checkpoint_schema": "sharded_mps_training_checkpoint_v2",
            "checkpoint_integrity": "sha256_atomic_file_and_metadata",
            "checkpoint_commit_protocol": "immutable_rank_shards_atomic_manifest_v1",
            "checkpoint_retention_generations": self.checkpoint_retention_generations,
            "checkpoint_pruned_files": self.checkpoint_pruned_files,
            "checkpoint_write_seconds": self.checkpoint_write_seconds,
            "checkpoint_commit_seconds": self.checkpoint_commit_seconds,
            "checkpoint_prune_seconds": self.checkpoint_prune_seconds,
            "checkpoint_bytes_written": self.checkpoint_bytes_written,
            "checkpoint_retained_bytes": self.checkpoint_retained_bytes,
            "checkpoint_free_space_reserve_bytes": (
                self.checkpoint_free_space_reserve_bytes
            ),
            "checkpoint_min_free_bytes_observed": (
                self.checkpoint_min_free_bytes_observed
            ),
            "checkpoint_estimated_generation_bytes": (
                self.checkpoint_estimated_generation_bytes
            ),
            "checkpoint_storage_semantics": self.checkpoint_storage_semantics,
            "checkpoint_storage_probe_seconds": self.checkpoint_storage_probe_seconds,
            "checkpoint_overwrite_allowed": self.checkpoint_overwrite_allowed,
            "checkpoint_deserialization_policy": (
                self.checkpoint_deserialization_policy
            ),
            "checkpoint_writer_lease": self.checkpoint_writer_lease,
            "checkpoint_writer_lease_break_allowed": (
                self.checkpoint_writer_lease_break_allowed
            ),
            "checkpoint_writer_lease_stale_seconds": (
                self.checkpoint_writer_lease_stale_seconds
            ),
            "checkpoint_writer_lease_heartbeat_count": (
                self.checkpoint_writer_lease_heartbeat_count
            ),
            "checkpoint_writer_lease_heartbeat_seconds": (
                self.checkpoint_writer_lease_heartbeat_seconds
            ),
            "checkpoint_contract_fingerprint": self.checkpoint_contract_fingerprint,
            "memory_warmup_steps": self.memory_warmup_steps,
            "communication_setup_seconds": self.communication_setup_seconds,
            "site_kernel_execution": self.site_kernel_execution,
            "site_kernel_selection_reason": self.site_kernel_selection_reason,
            "site_ownership": self.site_ownership,
            "site_ownership_policy": self.site_ownership_policy,
            "communication_protocol": "batched_isend_irecv_packed_multi_tensor_envelope",
            "communication_stream": "dedicated_cuda_stream",
            "rank_useful_work": not idle,
            "full_mps_materialization": False,
            "speedup_gate_passed": False,
            "capacity_gate_passed": False,
            "correctness_gate_passed": self.completed_steps > 0 and not idle,
            "scalability_claim_allowed": False,
            "release_gate_allowed": False,
            "blockers": tuple(blockers),
        }


__all__ = (
    "MPSOptimizerOwnership",
    "MPSStepMetrics",
    "ShardedMPSTrainingResult",
)
