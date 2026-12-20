"""PyTorch-native rank-owned MPS forward executor."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement

from ....simulation.mps.local import (
    _StaticMatrixCache,
    _cached_local_gate_matrix,
    _matrix_cache_for_program,
)
from ....simulation.mps.models import MPSConfig
from ....simulation.mps.rank_local import (
    apply_rank_local_mps_instruction as _apply_rank_local_instruction,
)
from ....simulation.mps.rank_local import (
    instruction_matrix_for_mps,
    tensor_nbytes,
)
from ....simulation.mps.state import MPSState
from .canonicalization import canonicalize_rank_owned_mps
from .compiled_layers import (
    _PreparedMPSOutput,
    device_memory_metadata,
    prepare_compiled_mps_layer,
    require_layer_cache_drained,
)
from .distribution import (
    MPSRebalanceController,
    MPSRebalancePolicy,
    MPS_REBALANCE_DEFAULT_MAX_INTERVAL,
    apply_rank_boundary_gate,
    global_mps_bond_dimensions,
    observe_mps_rebalance,
)
from .errors import (
    MPSForwardLifetimeError,
    MPSFullMaterializationError,
    NonlocalMPSCompilationError,
)
from .factorization import (
    FactorizationWorkspacePolicy,
    MemoryProvider,
    cuda_factorization_memory_snapshot,
)
from .metadata_transport import all_gather_json
from .records import TorchDistributedMPSForwardResult
from .state import (
    MPSPartition,
    RankOwnedMPSState,
    _owner,
    initial_mps_ownership,
)
from .transport import (
    ForwardTransportPlan,
    _commit_forward_transport_plan,
    _record_forward_transport_plan_lookup,
    _reject_forward_transport_plan,
)

_prepare_compiled_layer = prepare_compiled_mps_layer


def _forward_transport_signature(
    *,
    n_qubits: int,
    bsz: int,
    device: torch.device,
    dtype: torch.dtype,
    max_bond: int | None,
    cutoff: float,
    world_size: int,
    backend: str,
    rebalance_threshold: float,
    rebalance_interval: int,
    rebalance_policy_version: str,
    compile_site_kernels: bool,
    instruction_count: int,
) -> tuple[Any, ...]:
    return (
        "distributed_forward_transport",
        int(n_qubits),
        int(bsz),
        str(device),
        str(dtype),
        max_bond,
        float(cutoff),
        int(world_size),
        str(backend),
        float(rebalance_threshold),
        int(rebalance_interval),
        str(rebalance_policy_version),
        bool(compile_site_kernels),
        int(instruction_count),
    )


def _gate_matrix_for_forward(
    instruction: Any,
    *,
    bsz: int,
    device: torch.device,
    dtype: torch.dtype,
    parameter_bindings: tuple[torch.Tensor, ...] | None,
    matrix_cache: _StaticMatrixCache | None,
) -> torch.Tensor:
    matrix = None
    if matrix_cache is not None:
        matrix = _cached_local_gate_matrix(
            instruction,
            bsz=bsz,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
            matrix_cache=matrix_cache,
        )
    if matrix is None:
        matrix = instruction_matrix_for_mps(
            instruction,
            bsz=bsz,
            device=device,
            dtype=dtype,
            parameter_bindings=parameter_bindings,
        )
    return matrix


def execute_torch_distributed_mps_forward(
    circuit_or_ir: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    rebalance_threshold: float = 1.5,
    rebalance_interval: int = 1,
    canonical_center: int | None = None,
    global_error_budget: float | None = None,
    error_budget_policy: str = "enforce",
    truncation_gradient_policy: str = "unsupported",
    compile_site_kernels: bool = False,
    layer_lifecycle_callback: Callable[[dict[str, Any]], None] | None = None,
    factorization_workspace_policy: FactorizationWorkspacePolicy | None = None,
    factorization_memory_provider: MemoryProvider = cuda_factorization_memory_snapshot,
) -> TorchDistributedMPSForwardResult:
    """Execute adjacent-gate IR while retaining only rank-owned MPS sites."""

    if not dist.is_initialized():
        raise RuntimeError("rank-owned MPS execution requires torch.distributed")
    ir = ensure_circuit_ir(circuit_or_ir)
    if global_error_budget is not None and global_error_budget < 0:
        raise ValueError("global_error_budget must be non-negative")
    if error_budget_policy not in {"enforce", "report_only"}:
        raise ValueError("error_budget_policy must be enforce or report_only")
    if truncation_gradient_policy not in {"exact", "approximate", "unsupported"}:
        raise ValueError(
            "truncation_gradient_policy must be exact, approximate, or unsupported"
        )
    if (
        isinstance(rebalance_interval, bool)
        or not isinstance(rebalance_interval, int)
        or rebalance_interval <= 0
    ):
        raise ValueError("rebalance_interval must be a positive integer")
    if compile_site_kernels and rebalance_threshold != float("inf"):
        raise ValueError("compiled site buckets require rebalance_threshold=inf")
    rebalance_policy = MPSRebalancePolicy(
        threshold=rebalance_threshold,
        minimum_interval=rebalance_interval,
        maximum_interval=max(
            MPS_REBALANCE_DEFAULT_MAX_INTERVAL,
            rebalance_interval,
        ),
    )
    rebalance_controller = MPSRebalanceController(rebalance_policy)
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    backend = str(dist.get_backend())
    local_world_size = _placement.resolve_local_world_size(world_size)
    resolved_device = torch.device(device or "cpu")
    resolved_dtype = dtype or getattr(torch, ir.dtype)
    bsz = int(ir.metadata.get("batch_size", 1))
    binding_source = getattr(circuit_or_ir, "_parameter_bindings", None)
    parameter_bindings = (
        None if binding_source is None else tuple(binding_source.values())
    )
    program_cache = getattr(circuit_or_ir, "_backend_programs", None)
    if parameter_bindings is None:
        cache_signature = (
            "distributed_forward",
            int(ir.n_wires),
            bsz,
            str(resolved_device),
            resolved_dtype,
            max_bond,
            float(cutoff),
        )
        matrix_cache = (
            _matrix_cache_for_program(program_cache, cache_signature)
            if isinstance(program_cache, dict)
            else _StaticMatrixCache()
        )
    else:
        matrix_cache = None
    transport_cache_key: tuple[Any, ...] | None = None
    transport_signature: tuple[Any, ...] | None = None
    transport_plan: ForwardTransportPlan | None = None
    cold_transport_observations: list[dict[str, Any]] | None = None
    transport_plan_invalidated = False
    if parameter_bindings is None and isinstance(program_cache, dict):
        transport_signature = _forward_transport_signature(
            n_qubits=ir.n_wires,
            bsz=bsz,
            device=resolved_device,
            dtype=resolved_dtype,
            max_bond=max_bond,
            cutoff=cutoff,
            world_size=world_size,
            backend=backend,
            rebalance_threshold=rebalance_threshold,
            rebalance_interval=rebalance_interval,
            rebalance_policy_version=rebalance_policy.version,
            compile_site_kernels=compile_site_kernels,
            instruction_count=len(ir.instructions),
        )
        transport_cache_key = (
            "mps_forward_transport_plans",
            transport_signature,
        )
        cached_transport_plan = program_cache.get(transport_cache_key)
        if cached_transport_plan is not None:
            if (
                isinstance(cached_transport_plan, ForwardTransportPlan)
                and cached_transport_plan.signature == transport_signature
            ):
                transport_plan = cached_transport_plan
            else:
                _reject_forward_transport_plan(
                    program_cache, transport_cache_key
                )
        if transport_plan is None:
            cold_transport_observations = []
    two_site_gate_count = 0
    for index, instruction in enumerate(ir.instructions):
        wires = tuple(int(wire) for wire in instruction.wires)
        if (
            compile_site_kernels
            and instruction.name in {"rxx", "ryy", "rzz"}
            and wires != tuple(sorted(wires))
        ):
            raise NonlocalMPSCompilationError(
                "compiled site-sharded two-site rotations require ascending adjacent wire order"
            )
        if (
            instruction.metadata.get("is_channel")
            or len(wires) not in {1, 2}
            or (len(wires) == 2 and abs(wires[0] - wires[1]) != 1)
        ):
            raise NonlocalMPSCompilationError(
                f"instruction {index}:{instruction.name} on wires {wires} is "
                "not one-site or adjacent two-site; route it before MPS execution"
            )
    ownership = initial_mps_ownership(ir.n_wires, world_size)
    # |0> is written as a device-side comparison rather than by assigning the
    # integer 1 into a slice: assigning a host scalar lifts one fresh device
    # scalar per owned site, which a profiler records as a host-to-device copy
    # per site in the measured region, while a comparison produces the same
    # amplitude on the device without staging anything through the host.
    zero_state = (torch.arange(2, device=resolved_device) == 0).to(resolved_dtype)
    local_tensors = {}
    for wire in ownership[rank]:
        tensor = torch.zeros(
            (bsz, 1, 2, 1), dtype=resolved_dtype, device=resolved_device
        )
        tensor[:, :, 0, :] = zero_state[0]
        local_tensors[wire] = tensor
    state = RankOwnedMPSState(
        n_qubits=ir.n_wires,
        bsz=bsz,
        rank=rank,
        world_size=world_size,
        config=MPSConfig(
            max_bond=max_bond,
            cutoff=cutoff,
            # The policy this executor already declares authorizes the rule: a
            # split that discarded weight cannot serve an exact gradient, so
            # `approximate` must be the only value that lets one through.
            truncated_gradient=(
                "projected_stop_subspace"
                if truncation_gradient_policy == "approximate"
                else "refuse"
            ),
        ),
        local_tensors=local_tensors,
        ownership=ownership,
    )
    factorization_workspace_policy = (
        factorization_workspace_policy or FactorizationWorkspacePolicy()
    )
    local_count = boundary_count = messages = byte_count = rebalances = 0
    rebalance_messages = rebalance_bytes = 0
    rebalance_events: list[dict[str, Any]] = []
    local_truncation_records: list[dict[str, Any]] = []
    history = [ownership]
    precomputed: dict[int, _PreparedMPSOutput] = {}
    prepared: set[int] = set()
    layer_ends: dict[int, tuple[int, int, str, int]] = {}
    layer_lifecycle_records: list[dict[str, Any]] = []
    factorization_records: list[dict[str, Any]] = []
    layer_sequence = 0
    outputs: tuple[torch.Tensor, ...]
    split_info: Mapping[str, Any] | None
    for instruction_index, instruction in enumerate(ir.instructions):
        if (
            compile_site_kernels
            and instruction.name in {"ry", "rxx", "ryy", "rzz"}
            and instruction_index not in prepared
        ):
            layer, prepared_outputs, layer_factorization_records = (
                _prepare_compiled_layer(
                    ir.instructions,
                    layer_start=instruction_index,
                    state=state,
                    bsz=bsz,
                    device=resolved_device,
                    dtype=resolved_dtype,
                    factorization_workspace_policy=factorization_workspace_policy,
                    factorization_memory_provider=factorization_memory_provider,
                )
            )
            factorization_records.extend(layer_factorization_records)
            if precomputed:
                raise MPSForwardLifetimeError(
                    "new compiled MPS layer began before the previous cache drained"
                )
            precomputed.update(prepared_outputs)
            prepared.update(index for index, _, _ in layer)
            layer_end = layer[-1][0]
            layer_ends[layer_end] = (
                layer_sequence,
                instruction_index,
                instruction.name,
                len(prepared_outputs),
            )
            layer_sequence += 1
        wires = tuple(int(wire) for wire in instruction.wires)
        owners = {_owner(state.ownership, wire) for wire in wires}
        if len(wires) == 1:
            if rank in owners:
                if instruction_index in precomputed:
                    cached_output = precomputed.pop(instruction_index)
                    if len(cached_output) != 1:
                        raise MPSForwardLifetimeError(
                            "one-site compiled MPS instruction requires one cached tensor"
                        )
                    outputs = cached_output
                else:
                    matrix = _gate_matrix_for_forward(
                        instruction,
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                        parameter_bindings=parameter_bindings,
                        matrix_cache=matrix_cache,
                    )
                    outputs, _ = _apply_rank_local_instruction(
                        instruction,
                        (state.local_tensors[wires[0]],),
                        state.config,
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                        matrix=matrix,
                    )
                state.local_tensors[wires[0]] = outputs[0]
                local_count += 1
        elif len(owners) == 1:
            owner = next(iter(owners))
            if rank == owner:
                left = min(wires)
                if instruction_index in precomputed:
                    cached_output = precomputed.pop(instruction_index)
                    if len(cached_output) != 3:
                        raise MPSForwardLifetimeError(
                            "two-site compiled MPS instruction requires two cached "
                            "tensors and split metadata"
                        )
                    updated_left, updated_right, split_info = cached_output
                else:
                    matrix = _gate_matrix_for_forward(
                        instruction,
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                        parameter_bindings=parameter_bindings,
                        matrix_cache=matrix_cache,
                    )
                    outputs, split_info = _apply_rank_local_instruction(
                        instruction,
                        (
                            state.local_tensors[left],
                            state.local_tensors[left + 1],
                        ),
                        state.config,
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                        matrix=matrix,
                    )
                    updated_left, updated_right = outputs
                    assert split_info is not None
                state.local_tensors[left] = updated_left
                state.local_tensors[left + 1] = updated_right
                local_truncation_records.append(
                    {**dict(split_info), "bond": left, "source": "rank_local_gate"}
                )
                local_count += 1
        else:
            matrix = _gate_matrix_for_forward(
                instruction,
                bsz=bsz,
                device=resolved_device,
                dtype=resolved_dtype,
                parameter_bindings=parameter_bindings,
                matrix_cache=matrix_cache,
            )
            active_transport_entry = None
            if transport_plan is not None:
                active_transport_entry = transport_plan.entry_for(
                    instruction_index
                )
                if active_transport_entry is None:
                    if (
                        transport_cache_key is not None
                        and isinstance(program_cache, dict)
                    ):
                        _reject_forward_transport_plan(
                            program_cache, transport_cache_key
                        )
                    transport_plan = None
                    transport_plan_invalidated = True
                    raise RuntimeError(
                        "MPS forward transport plan is missing boundary "
                        f"instruction {instruction_index}; refusing to fall "
                        "back to stale ownership"
                    )
                _record_forward_transport_plan_lookup(hit=True)
            elif transport_cache_key is not None:
                _record_forward_transport_plan_lookup(hit=False)
            try:
                event_messages, event_bytes, record = (
                    apply_rank_boundary_gate(
                        state,
                        instruction,
                        matrix,
                        instruction_index=instruction_index,
                        transport_plan_entry=active_transport_entry,
                        transport_observations=cold_transport_observations,
                    )
                )
            except Exception:
                if (
                    transport_plan is not None
                    and transport_cache_key is not None
                    and isinstance(program_cache, dict)
                ):
                    _reject_forward_transport_plan(
                        program_cache, transport_cache_key
                    )
                raise
            del matrix
            boundary_count += 1
            messages += event_messages
            byte_count += event_bytes
            if record is not None:
                local_truncation_records.append(record)
        if len(wires) == 2:
            two_site_gate_count += 1
            if rebalance_controller.should_check(two_site_gate_count):
                rebalanced, event_messages, event_bytes = observe_mps_rebalance(
                    state,
                    rebalance_controller,
                    two_site_gate_count,
                    event_log=rebalance_events,
                )
                rebalance_messages += event_messages
                rebalance_bytes += event_bytes
                if rebalanced:
                    rebalances += 1
                    history.append(state.ownership)
                    transport_plan_invalidated = True
                    cold_transport_observations = None
                    if transport_plan is not None:
                        transport_plan = None
                        if (
                            transport_cache_key is not None
                            and isinstance(program_cache, dict)
                        ):
                            _reject_forward_transport_plan(
                                program_cache, transport_cache_key
                            )
        if instruction_index in layer_ends:
            sequence, layer_start, kind, prepared_entries = layer_ends.pop(
                instruction_index
            )
            require_layer_cache_drained(
                precomputed,
                layer_sequence=sequence,
                layer_start=layer_start,
                layer_end=instruction_index,
            )
            lifecycle_record: dict[str, Any] = {
                "layer_sequence": sequence,
                "kind": kind,
                "instruction_start": layer_start,
                "instruction_end": instruction_index,
                "instruction_count": instruction_index - layer_start + 1,
                "prepared_entry_count": prepared_entries,
                "remaining_precomputed_entries": 0,
                "local_tensor_bytes": sum(
                    tensor_nbytes(tensor) for tensor in state.local_tensors.values()
                ),
                "last_operation": f"{instruction_index}:{instruction.name}",
                **device_memory_metadata(resolved_device),
            }
            layer_lifecycle_records.append(lifecycle_record)
            if layer_lifecycle_callback is not None:
                layer_lifecycle_callback(dict(lifecycle_record))
    require_layer_cache_drained(
        precomputed,
        layer_sequence=layer_sequence,
        layer_start=len(ir.instructions),
        layer_end=len(ir.instructions),
    )
    canonicalization = canonicalize_rank_owned_mps(state, center=canonical_center)
    bond_dimensions = global_mps_bond_dimensions(state)
    gathered_records = all_gather_json(local_truncation_records)
    truncation_records = tuple(
        record for rank_records in gathered_records for record in rank_records
    )
    truncation_error = sum(
        float(record["discarded_weight"]) for record in truncation_records
    )
    # `nan` compares false against every bound, so the plain
    # `truncation_error > global_error_budget` reading let a total that was
    # never measured pass the policy that exists to stop the run on overspend.
    # A non-finite total is a violation, not a comfortable margin, so the
    # negated comparison fails closed on it -- the polarity
    # `TorchDistributedMPSForwardResult.summary` already reports
    # `error_budget_satisfied` with.
    if (
        global_error_budget is not None
        and not truncation_error <= global_error_budget
        and error_budget_policy == "enforce"
    ):
        # The refused run states which boundary it failed, and `nan > budget` is
        # not a true statement about the value that was read, so the non-finite
        # case says what it is instead of asserting the inequality.
        detail = (
            f"{truncation_error} > {global_error_budget}"
            if math.isfinite(truncation_error)
            else f"{truncation_error} is not a finite truncation error"
        )
        raise RuntimeError(
            "distributed MPS truncation error exceeded global_error_budget: "
            f"{detail}"
        )
    # The same reading applies to the exact-gradient policy: `nan > 0` is false,
    # so an unmeasured weight used to satisfy a policy that cannot describe a
    # truncated forward. Only a measured zero is compatible with it.
    if truncation_gradient_policy == "exact" and any(
        not float(record["discarded_weight"]) <= 0 for record in truncation_records
    ):
        raise RuntimeError(
            "exact truncation-gradient policy cannot describe a truncated forward"
        )
    # The footprint is a host-known integer, so it is scaled onto the device
    # rather than written into a device vector element by element: writing it
    # would lift one fresh device scalar inside the region the caller may be
    # timing, and the exchange below is the only interchange this accounting
    # needs. The gathered vector is read back once, not once per rank.
    footprint = sum(tensor_nbytes(tensor) for tensor in state.local_tensors.values())
    local_bytes = torch.ones((), dtype=torch.int64, device=resolved_device) * footprint
    gathered_bytes = [torch.zeros_like(local_bytes) for _ in range(world_size)]
    dist.all_gather(gathered_bytes, local_bytes)
    rank_tensor_bytes = tuple(
        int(value) for value in torch.stack(gathered_bytes).tolist()
    )
    if (
        transport_cache_key is not None
        and transport_signature is not None
        and cold_transport_observations is not None
        and not transport_plan_invalidated
        and isinstance(program_cache, dict)
    ):
        rank_transport_observations = all_gather_json(
            cold_transport_observations
        )
        _commit_forward_transport_plan(
            program_cache,
            transport_cache_key,
            signature=transport_signature,
            rank_observations=rank_transport_observations,
            world_size=world_size,
            n_qubits=ir.n_wires,
            rebalanced=rebalances > 0,
        )
    return TorchDistributedMPSForwardResult(
        shard_state=state,
        local_gate_count=local_count,
        boundary_gate_count=boundary_count,
        boundary_messages=messages,
        boundary_bytes=byte_count,
        rebalance_messages=rebalance_messages,
        rebalance_bytes=rebalance_bytes,
        rebalance_count=rebalances,
        rebalance_check_count=rebalance_controller.check_count,
        rebalance_policy=rebalance_policy,
        rebalance_events=tuple(rebalance_events),
        partition_history=tuple(history),
        bond_dimensions=bond_dimensions,
        rank_tensor_bytes=rank_tensor_bytes,
        canonicalization=canonicalization,
        truncation_records=truncation_records,
        global_error_budget=global_error_budget,
        error_budget_policy=error_budget_policy,
        truncation_gradient_policy=truncation_gradient_policy,
        backend=backend,
        local_world_size=local_world_size,
        layer_lifecycle_records=tuple(layer_lifecycle_records),
        factorization_records=tuple(factorization_records),
        layer_cache_empty_at_return=True,
        gate_matrix_materialization="per_instruction_last_use",
    )


def gather_mps_for_validation(
    result: TorchDistributedMPSForwardResult, *, destination_rank: int = 0
) -> MPSState | None:
    """Explicit test-only rank gather; never called by the production executor.

    The sites are exchanged in one all-gather rather than in a chain of
    point-to-point transfers. A rank that had finished sending its own sites
    would otherwise be free to join the next collective while the destination
    was still receiving, and two phases would then drive one communicator at
    once; an all-gather posts every rank's contribution before any of them
    returns, so there is no such window. Every rank materializes the whole
    state, which is acceptable here and nowhere else: this is validation, the
    production executor never calls it, and that executor reports
    `full_mps_reconstruction_count` so a real reconstruction cannot pass
    unnoticed.
    """

    state = result.shard_state
    owned = tuple(sorted(state.local_tensors))
    if not owned:
        raise RuntimeError(f"rank {state.rank} owns no MPS site to gather")
    tables = all_gather_json(
        [
            (wire, tuple(int(dim) for dim in state.local_tensors[wire].shape))
            for wire in owned
        ]
    )
    width = max(
        (sum(int(math.prod(shape)) for _, shape in table) for table in tables),
        default=0,
    )
    reference = state.local_tensors[owned[0]]
    flat = torch.cat([state.local_tensors[wire].reshape(-1) for wire in owned])
    if flat.dtype != reference.dtype:
        raise RuntimeError(
            "the owned MPS sites do not share one dtype: "
            f"{[str(state.local_tensors[wire].dtype) for wire in owned]}"
        )
    padded = flat.new_zeros(width)
    padded[: flat.numel()] = flat
    buffers = [torch.empty_like(padded) for _ in range(dist.get_world_size())]
    dist.all_gather(buffers, padded)
    if state.rank != destination_rank:
        return None
    tensors: dict[int, torch.Tensor] = {}
    for table, buffer in zip(tables, buffers, strict=True):
        offset = 0
        for wire, shape in table:
            count = int(math.prod(shape))
            tensors[wire] = buffer[offset : offset + count].reshape(shape)
            offset += count
    if sorted(tensors) != list(range(state.n_qubits)):
        raise RuntimeError(
            "the gathered MPS is missing sites: "
            f"present={sorted(tensors)} expected={list(range(state.n_qubits))}"
        )
    return MPSState(
        [tensors[wire] for wire in range(state.n_qubits)],
        config=state.config,
    )


__all__ = [
    "MPSFullMaterializationError",
    "MPSForwardLifetimeError",
    "MPSPartition",
    "NonlocalMPSCompilationError",
    "RankOwnedMPSState",
    "TorchDistributedMPSForwardResult",
    "execute_torch_distributed_mps_forward",
    "gather_mps_for_validation",
]
