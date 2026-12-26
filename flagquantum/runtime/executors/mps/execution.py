"""Distributed MPS execution plans.

This module provides FlagQuantum-native distributed result objects without
depending on an external graph or tensor-network package. Development backends
must preserve the same rank ownership and communication semantics as production
backends, while production backends are expected to execute one logical workload
across rank-local shards instead of replicating the full circuit per rank.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import Instruction, ensure_circuit_ir

from ....simulation.mps.entrypoints import run_mps
from ....simulation.mps.models import (
    MPSAdaptiveBondPlan,
    MPSConfig,
    MPSTruncationRecord,
    TruncatedGradient,
)
from ....simulation.mps.rank_local import (
    apply_one_mps_tensor as _apply_one_mps_tensor,
)
from ....simulation.mps.rank_local import (
    apply_two_mps_tensors_with_info as _apply_two_mps_tensors_with_info,
)
from ....simulation.mps.rank_local import (
    instruction_matrix_for_mps as _instruction_matrix_for_mps,
)
from ....simulation.mps.rank_local import (
    tensor_nbytes as _tensor_nbytes,
)
from ....simulation.mps.state import MPSState
from ...distributed.backend_policy import (
    _resolve_backend_policy,
    _should_use_torch_distributed,
)
from ...distributed.context import (
    TorchDistributedContext,
    destroy_torch_distributed,
    init_torch_distributed,
    torch_distributed_is_available,
)
from ...distributed.identity import (
    DistributedIdentity,
    DistributedIdentityError,
    backend_uses_accelerator_tensors,
    require_verified_flagcx,
)
from ...distributed.scope_state import _group_global_rank
from .distributed_state import (
    DistributedBoundaryProtocol,
    DistributedBoundarySync,
    DistributedMPSState,
    DistributedShardPlan,
    ShardedMPSState,
    _broadcast_mps_site_tensor,
    _mps_shards,
)
from .metadata_transport import all_gather_json
from .planning import (
    _boundary_sync_record,
    _instruction_is_boundary_local,
    _instruction_is_site_local,
    _instruction_owner,
)
from .transport import (
    _recv_tensor_async_p2p,
    _recv_tensor_p2p,
    _send_tensor_async_p2p,
    _send_tensor_p2p,
)

_PARAM_ALIASES = {
    "rx": ("theta",),
    "ry": ("theta",),
    "rz": ("theta",),
    "phase": ("theta",),
    "p": ("theta",),
    "u1": ("theta",),
    "u2": ("phi", "lbd"),
    "u3": ("theta", "phi", "lbd"),
}


class _MPSSynchronizationStats(TypedDict):
    """Counters and boundary records shared by MPS execution paths."""

    owned_instruction_count: int
    sharded_kernel_count: int
    tensor_sync_count: int
    boundary_sync_count: int
    full_sync_count: int
    sync_bytes: int
    boundary_transfer_bytes: int
    boundary_syncs: tuple[DistributedBoundarySync, ...]
    boundary_protocols: tuple[DistributedBoundaryProtocol, ...]


class _MPSExecutionStats(_MPSSynchronizationStats, total=False):
    """Execution statistics with optional local simulation evidence."""

    local_simulation: bool
    development_sharded_states: tuple[ShardedMPSState, ...]
    full_mps_reconstruction_count: int
    unsupported_instruction_count: int


def _run_mps_once(
    circuit_or_ir: Any,
    *,
    context: TorchDistributedContext | None,
    world_size: int,
    strict_sharded: bool,
    use_local_shards: bool,
    options: Mapping[str, Any],
) -> tuple[MPSState, _MPSExecutionStats]:
    if context is not None and context.initialized:
        return _run_mps_site_sharded_sync(
            circuit_or_ir,
            context=context,
            world_size=world_size,
            strict_sharded=strict_sharded,
            **dict(options),
        )
    if world_size > 1 and use_local_shards:
        return _run_mps_site_sharded_local(
            circuit_or_ir,
            world_size=world_size,
            strict_sharded=strict_sharded,
            **dict(options),
        )
    return run_mps(circuit_or_ir, **_mps_run_options(options)), _replicated_mps_stats(
        circuit_or_ir
    )


def run_distributed_mps(
    circuit_or_ir: Any,
    *,
    world_size: int = 1,
    distributed_executor: str = "auto",
    backend: str | None = None,
    init_method: str = "env://",
    rank: int | None = None,
    local_rank: int | None = None,
    **options: Any,
) -> DistributedMPSState:
    """Run MPS with torch.distributed rank-shard orchestration."""

    adaptive = bool(options.pop("adaptive", False))
    global_error_budget = options.pop("global_error_budget", None)
    initial_max_bond = options.pop("initial_max_bond", None)
    max_bond_cap = options.pop("max_bond_cap", None)
    growth_factor = float(options.pop("growth_factor", 2.0))
    if adaptive and initial_max_bond is not None:
        options["max_bond"] = int(initial_max_bond)
    gradient_fastpath = bool(options.pop("gradient_fastpath", False))
    strict_sharded = bool(options.pop("strict_sharded", False))
    backend_policy = _resolve_backend_policy(options)

    context = None
    use_torch = _should_use_torch_distributed(
        distributed_executor,
        backend_policy,
        world_size=world_size,
    )
    if use_torch:
        context = init_torch_distributed(
            backend=backend,
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            device=options.get("device"),
            force_initialize=distributed_executor == "torch",
        )
        world_size = context.world_size
        options["device"] = context.device

    autograd_state = None
    needs_autograd_replay = (
        context is not None
        and context.initialized
        and _program_requires_grad(circuit_or_ir)
    )
    if needs_autograd_replay and gradient_fastpath:
        autograd_state = run_mps(circuit_or_ir, **_mps_run_options(options))
        local = autograd_state
        mps_stats = _replicated_mps_stats(circuit_or_ir)
    else:
        local, mps_stats = _run_mps_once(
            circuit_or_ir,
            context=context,
            world_size=world_size,
            strict_sharded=strict_sharded,
            use_local_shards=backend_policy.torch_backend == "local_tensor",
            options=options,
        )
    if needs_autograd_replay and autograd_state is None:
        autograd_state = run_mps(circuit_or_ir, **_mps_run_options(options))
    adaptive_initial_plan = None
    adaptive_final_plan = None
    adaptive_rerun = False
    if adaptive:
        budget = 0.0 if global_error_budget is None else float(global_error_budget)
        adaptive_initial_plan = local.adaptive_bond_plan(
            global_error_budget=budget,
            growth_factor=growth_factor,
        )
        adaptive_initial_plan = _allreduce_adaptive_plan(
            adaptive_initial_plan, context=context
        )
        adaptive_final_plan = adaptive_initial_plan
        if not adaptive_initial_plan.budget_satisfied:
            suggested = int(adaptive_initial_plan.suggested_max_bond)
            if max_bond_cap is not None:
                suggested = min(int(max_bond_cap), suggested)
            rerun_options = dict(options)
            rerun_options["max_bond"] = suggested
            local, mps_stats = _run_mps_once(
                circuit_or_ir,
                context=context,
                world_size=world_size,
                strict_sharded=strict_sharded,
                use_local_shards=backend_policy.torch_backend == "local_tensor",
                options=rerun_options,
            )
            adaptive_final_plan = local.adaptive_bond_plan(
                global_error_budget=budget,
                growth_factor=growth_factor,
            )
            adaptive_final_plan = _allreduce_adaptive_plan(
                adaptive_final_plan, context=context
            )
            adaptive_rerun = True
    shards = _mps_shards(local.n_qubits, world_size)
    active_rank = context.rank if context is not None else 0
    local_shard_tensors = {
        qubit: local.tensors[qubit]
        for shard in shards
        if shard.rank == active_rank
        for qubit in shard.qubits
    }
    sharded_state = ShardedMPSState(
        n_qubits=local.n_qubits,
        bsz=local.bsz,
        config=local.config,
        local_tensors=local_shard_tensors,
        shards=shards,
        context=context,
    )
    return DistributedMPSState(
        local,
        world_size=world_size,
        shards=shards,
        context=context,
        local_shard_tensors=local_shard_tensors,
        sharded_state=sharded_state,
        owned_instruction_count=mps_stats["owned_instruction_count"],
        sharded_kernel_count=mps_stats["sharded_kernel_count"],
        tensor_sync_count=mps_stats["tensor_sync_count"],
        boundary_sync_count=mps_stats["boundary_sync_count"],
        full_sync_count=mps_stats["full_sync_count"],
        sync_bytes=mps_stats["sync_bytes"],
        boundary_transfer_bytes=mps_stats["boundary_transfer_bytes"],
        boundary_syncs=mps_stats["boundary_syncs"],
        boundary_protocols=mps_stats["boundary_protocols"],
        adaptive_initial_plan=adaptive_initial_plan,
        adaptive_final_plan=adaptive_final_plan,
        adaptive_rerun=adaptive_rerun,
        autograd_state=autograd_state,
        backend_policy=backend_policy,
        local_simulation=bool(mps_stats.get("local_simulation", False)),
        development_sharded_states=mps_stats.get("development_sharded_states", ()),
        full_mps_reconstruction_count=int(
            mps_stats.get("full_mps_reconstruction_count", 0)
        ),
        unsupported_instruction_count=int(
            mps_stats.get("unsupported_instruction_count", 0)
        ),
        strict_sharded=strict_sharded,
    )


def _value_requires_grad(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.requires_grad)
    if isinstance(value, Mapping):
        return any(_value_requires_grad(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_value_requires_grad(item) for item in value)
    return False


def _program_requires_grad(program: Any) -> bool:
    ir = ensure_circuit_ir(program)
    return any(
        _value_requires_grad(instruction.params)
        or _value_requires_grad(instruction.matrix)
        for instruction in ir
    )


def _mps_run_options(options: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {
        "bsz",
        "device",
        "dtype",
        "max_bond",
        "cutoff",
        "fuse_single_qubit",
        "dense_observable_qubits",
    }
    return {key: value for key, value in options.items() if key in allowed}


def _replicated_mps_stats(circuit_or_ir: Any) -> _MPSExecutionStats:
    return {
        "owned_instruction_count": len(tuple(ensure_circuit_ir(circuit_or_ir))),
        "sharded_kernel_count": 0,
        "tensor_sync_count": 0,
        "boundary_sync_count": 0,
        "full_sync_count": 0,
        "sync_bytes": 0,
        "boundary_transfer_bytes": 0,
        "boundary_syncs": (),
        "boundary_protocols": (),
        "local_simulation": False,
        "development_sharded_states": (),
        "full_mps_reconstruction_count": 0,
        "unsupported_instruction_count": 0,
    }


def _initial_mps(
    circuit_or_ir: Any,
    *,
    bsz: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    truncated_gradient: TruncatedGradient = "refuse",
) -> MPSState:
    ir = ensure_circuit_ir(circuit_or_ir)
    config = MPSConfig(
        max_bond=max_bond,
        cutoff=cutoff,
        truncated_gradient=truncated_gradient,
    )
    if (
        hasattr(circuit_or_ir, "initial_state")
        and getattr(circuit_or_ir, "_inputs", None) is not None
    ):
        return MPSState.from_statevector(
            circuit_or_ir.initial_state().to(device=device), ir.n_wires, config=config
        )
    return MPSState.zero(
        ir.n_wires,
        bsz=getattr(circuit_or_ir, "bsz", bsz),
        device=device,
        dtype=getattr(circuit_or_ir, "dtype", dtype),
        config=config,
    )


def _allreduce_adaptive_plan(
    plan: MPSAdaptiveBondPlan,
    *,
    context: TorchDistributedContext | None,
) -> MPSAdaptiveBondPlan:
    """Merge the rank-local adaptive plans into the plan every rank acts on.

    A rank measures only the bonds it owns, so its local plan describes that
    rank rather than the run. Merging the observed error alone is not enough:
    a rank that measured nothing reports "no bond needs to grow", and each rank
    then reruns at its own bond limit. Hot bonds merge by union and suggestions
    by maximum, so the rerun limit covers every rank's measurement.
    """
    if context is None or not context.initialized or context.world_size <= 1:
        return plan
    value = torch.tensor(
        [plan.observed_error], dtype=torch.float64, device=context.device
    )
    dist.all_reduce(value, op=dist.ReduceOp.MAX, group=context.process_group)
    observed = float(value.item())
    # `all_reduce` with MAX propagates NaN, so a single rank that never measured
    # its discarded weight makes `observed` NaN and the comparison below false.
    # Check for it explicitly rather than relying on that accident.
    budget_satisfied = math.isfinite(observed) and (
        observed <= float(plan.global_error_budget)
        if plan.global_error_budget is not None
        else observed == 0.0
    )
    gathered = all_gather_json(
        {
            "hot_bonds": [int(bond) for bond in plan.hot_bonds],
            "unmeasured_bonds": [int(bond) for bond in plan.unmeasured_bonds],
            "per_bond_suggestions": [
                [int(bond), int(bound)] for bond, bound in plan.per_bond_suggestions
            ],
        },
        process_group=context.process_group,
    )
    hot_bonds = tuple(sorted({bond for item in gathered for bond in item["hot_bonds"]}))
    unmeasured_bonds = tuple(
        sorted({bond for item in gathered for bond in item["unmeasured_bonds"]})
    )
    merged: dict[int, int] = {}
    for item in gathered:
        for bond, bound in item["per_bond_suggestions"]:
            merged[int(bond)] = max(merged.get(int(bond), 0), int(bound))
    suggestions = tuple(sorted(merged.items()))
    return MPSAdaptiveBondPlan(
        current_max_bond=plan.current_max_bond,
        suggested_max_bond=int(
            max((bound for _, bound in suggestions), default=plan.current_max_bond)
        ),
        global_error_budget=plan.global_error_budget,
        observed_error=observed,
        budget_satisfied=budget_satisfied,
        hot_bonds=hot_bonds,
        per_bond_suggestions=suggestions,
        unmeasured_bonds=unmeasured_bonds,
    )


def _is_one_qubit_unitary(instruction: Instruction) -> bool:
    return len(instruction.wires) == 1 and not instruction.metadata.get("is_channel")


def _truncation_record_from_split_info(
    split_info: Mapping[str, Any],
    *,
    bond: int,
    config: MPSConfig,
) -> MPSTruncationRecord | None:
    if split_info.get("method") != "svd":
        return None
    return MPSTruncationRecord(
        bond=int(bond),
        kept_rank=int(split_info["rank"]),
        original_rank=int(split_info["original_rank"]),
        discarded_weight=float(split_info["discarded_weight"]),
        max_bond=config.max_bond,
        cutoff=config.cutoff,
        source="distributed_two_site",
    )


def _refresh_sharded_from_mps(sharded: ShardedMPSState, mps: MPSState) -> None:
    for qubit in tuple(sharded.local_tensors):
        sharded.local_tensors[qubit] = mps.tensors[qubit]


def _mps_tensors_nbytes(mps: MPSState, qubits: Sequence[int]) -> int:
    return sum(_tensor_nbytes(mps.tensors[int(qubit)]) for qubit in qubits)


def _boundary_protocol_record(
    mps: MPSState,
    record: DistributedBoundarySync,
    *,
    transport: str = "auto",
) -> DistributedBoundaryProtocol:
    tensor_bytes = _tensor_nbytes(mps.tensors[record.left_qubit]) + _tensor_nbytes(
        mps.tensors[record.right_qubit]
    )
    recipients = tuple(sorted({record.left_rank, record.right_rank}))
    normalized_transport = _resolve_boundary_transport(transport)
    if normalized_transport in {"async_p2p", "p2p"}:
        send_stage = (
            "isend_boundary_to_owner"
            if normalized_transport == "async_p2p"
            else "send_boundary_to_owner"
        )
        update_stage = (
            "isend_updated_boundary_shards"
            if normalized_transport == "async_p2p"
            else "send_updated_boundary_shards"
        )
        stages = (send_stage, "apply_two_site_update", update_stage)
        estimated_transfer_bytes = tensor_bytes * 2
        point_to_point_messages = 2
        collective_messages = 0
    else:
        stages = ("gather_boundary", "apply_two_site_update", "scatter_boundary_shards")
        estimated_transfer_bytes = tensor_bytes * max(1, len(recipients))
        point_to_point_messages = 0
        collective_messages = 2
    return DistributedBoundaryProtocol(
        sync=record,
        stages=stages,
        tensor_bytes=tensor_bytes,
        recipient_ranks=recipients,
        transport=normalized_transport,
        estimated_transfer_bytes=estimated_transfer_bytes,
        point_to_point_messages=point_to_point_messages,
        collective_messages=collective_messages,
    )


def _resolve_boundary_transport(boundary_transport: str) -> str:
    transport = str(boundary_transport).lower()
    if transport in {"auto", "async", "async_p2p", "isend_irecv"}:
        return "async_p2p"
    if transport == "p2p":
        return "p2p"
    if transport in {"broadcast", "object_broadcast"}:
        return "broadcast"
    raise ValueError(
        "boundary_transport must be 'auto', 'async_p2p', 'p2p', or 'broadcast'."
    )


def _site_local_touched_wires(instruction: Instruction) -> tuple[int, ...]:
    qubits = tuple(int(qubit) for qubit in instruction.wires)
    if len(qubits) == 1:
        return qubits
    return tuple(sorted(qubits))


def _boundary_touched_wires(instruction: Instruction) -> tuple[int, ...]:
    return tuple(sorted(int(qubit) for qubit in instruction.wires))


def _mps_payload(mps: MPSState) -> dict[str, Any]:
    return {
        "local_swap_count": mps.local_swap_count,
        "truncation_errors": tuple(mps.truncation_errors),
        "truncation_records": tuple(
            record.summary() for record in mps.truncation_records
        ),
        "orthogonality_center": mps.orthogonality_center,
    }


def _load_mps_payload(mps: MPSState, payload: Mapping[str, Any]) -> None:
    mps.local_swap_count = int(payload["local_swap_count"])
    mps.truncation_errors = [float(value) for value in payload["truncation_errors"]]
    mps.truncation_records = [
        MPSTruncationRecord(**record)
        for record in payload.get("truncation_records", ())
    ]
    mps.orthogonality_center = payload.get("orthogonality_center")


def _broadcast_mps_metadata(
    payload: Mapping[str, Any] | None,
    *,
    src: int,
    context: TorchDistributedContext,
) -> Mapping[str, Any]:
    """Broadcast MPS metadata without pickle or NumPy-backed object collectives."""
    transport_device = (
        context.device
        if backend_uses_accelerator_tensors(context.backend)
        else torch.device("cpu")
    )
    encoded = (
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if context.rank == src
        else b""
    )
    length = torch.tensor(
        [len(encoded)],
        dtype=torch.int64,
        device=transport_device,
    )
    dist.broadcast(
        length,
        src=_group_global_rank(context.process_group, src),
        group=context.process_group,
    )
    byte_count = int(length.item())
    if context.rank == src:
        buffer = torch.tensor(
            list(encoded),
            dtype=torch.uint8,
            device=transport_device,
        )
    else:
        buffer = torch.empty(
            byte_count,
            dtype=torch.uint8,
            device=transport_device,
        )
    dist.broadcast(
        buffer,
        src=_group_global_rank(context.process_group, src),
        group=context.process_group,
    )
    decoded = json.loads(bytes(buffer.cpu().tolist()).decode("utf-8"))
    if not isinstance(decoded, dict):
        raise RuntimeError("Distributed MPS metadata must decode to a mapping.")
    return decoded


def _broadcast_mps(
    mps: MPSState, *, src: int, context: TorchDistributedContext
) -> None:
    payload = _broadcast_mps_metadata(
        _mps_payload(mps) if context.rank == src else None,
        src=src,
        context=context,
    )
    if context.rank != src:
        _load_mps_payload(mps, payload)
    mps.tensors = [
        _broadcast_mps_site_tensor(
            tensor if context.rank == src else None,
            src=src,
            context=context,
            qubit=qubit,
        ).to(device=context.device)
        for qubit, tensor in enumerate(mps.tensors)
    ]


def _broadcast_mps_tensors(
    mps: MPSState,
    qubits: Sequence[int],
    *,
    src: int,
    context: TorchDistributedContext,
) -> None:
    qubit_tuple = tuple(dict.fromkeys(int(qubit) for qubit in qubits))
    for qubit in qubit_tuple:
        mps.tensors[qubit] = _broadcast_mps_site_tensor(
            mps.tensors[qubit] if context.rank == src else None,
            src=src,
            context=context,
            qubit=qubit,
        ).to(device=context.device)


def _sync_boundary_mps_tensors(
    mps: MPSState,
    record: DistributedBoundarySync,
    *,
    instruction: Instruction,
    context: TorchDistributedContext,
    transport: str = "auto",
) -> None:
    """Synchronize a two-site MPS update across an adjacent shard boundary."""

    normalized_transport = _resolve_boundary_transport(transport)
    if normalized_transport in {"async_p2p", "p2p"} and context.world_size > 1:
        _sync_boundary_mps_tensors_p2p(
            mps,
            record,
            instruction=instruction,
            context=context,
            async_transfer=normalized_transport == "async_p2p",
        )
        return

    gathered = _gather_boundary_mps_tensors(mps, record, context=context)
    if context.rank == record.owner_rank:
        mps.tensors[record.left_qubit] = gathered[record.left_qubit].to(
            device=context.device
        )
        mps.tensors[record.right_qubit] = gathered[record.right_qubit].to(
            device=context.device
        )
        mps.apply_instruction(instruction)
    _scatter_boundary_mps_tensors(mps, record, context=context)


def _sync_boundary_mps_tensors_p2p(
    mps: MPSState,
    record: DistributedBoundarySync,
    *,
    instruction: Instruction,
    context: TorchDistributedContext,
    async_transfer: bool = False,
) -> None:
    """Synchronize an adjacent cross-shard MPS update with rank-to-rank tensor messages."""

    if context.rank == record.right_rank:
        _send = _send_tensor_async_p2p if async_transfer else _send_tensor_p2p
        _recv = _recv_tensor_async_p2p if async_transfer else _recv_tensor_p2p
        _send(
            mps.tensors[record.right_qubit],
            dst=record.owner_rank,
            process_group=context.process_group,
        )
        mps.tensors[record.right_qubit] = _recv(
            src=record.owner_rank,
            reference=mps.tensors[record.right_qubit],
            process_group=context.process_group,
        )
        return

    if context.rank == record.owner_rank:
        _send = _send_tensor_async_p2p if async_transfer else _send_tensor_p2p
        _recv = _recv_tensor_async_p2p if async_transfer else _recv_tensor_p2p
        if record.right_rank != record.owner_rank:
            mps.tensors[record.right_qubit] = _recv(
                src=record.right_rank,
                reference=mps.tensors[record.right_qubit],
                process_group=context.process_group,
            )
        mps.apply_instruction(instruction)
        if record.right_rank != record.owner_rank:
            _send(
                mps.tensors[record.right_qubit],
                dst=record.right_rank,
                process_group=context.process_group,
            )


def _gather_boundary_mps_tensors(
    mps: MPSState,
    record: DistributedBoundarySync,
    *,
    context: TorchDistributedContext,
) -> dict[int, torch.Tensor]:
    return {
        record.left_qubit: _broadcast_mps_site_tensor(
            (
                mps.tensors[record.left_qubit]
                if context.rank == record.left_rank
                else None
            ),
            src=record.left_rank,
            context=context,
            qubit=record.left_qubit,
        ),
        record.right_qubit: _broadcast_mps_site_tensor(
            (
                mps.tensors[record.right_qubit]
                if context.rank == record.right_rank
                else None
            ),
            src=record.right_rank,
            context=context,
            qubit=record.right_qubit,
        ),
    }


def _scatter_boundary_mps_tensors(
    mps: MPSState,
    record: DistributedBoundarySync,
    *,
    context: TorchDistributedContext,
) -> None:
    left = _broadcast_mps_site_tensor(
        mps.tensors[record.left_qubit] if context.rank == record.owner_rank else None,
        src=record.owner_rank,
        context=context,
        qubit=record.left_qubit,
    )
    right = _broadcast_mps_site_tensor(
        mps.tensors[record.right_qubit] if context.rank == record.owner_rank else None,
        src=record.owner_rank,
        context=context,
        qubit=record.right_qubit,
    )
    if context.rank == record.left_rank:
        mps.tensors[record.left_qubit] = left.to(device=context.device)
    if context.rank == record.right_rank:
        mps.tensors[record.right_qubit] = right.to(device=context.device)


def _sync_mps_from_sharded(
    mps: MPSState,
    sharded: ShardedMPSState,
    *,
    context: TorchDistributedContext,
) -> None:
    gathered = sharded.gather_tensors()
    missing = [qubit for qubit in range(mps.n_qubits) if qubit not in gathered]
    if missing:
        raise RuntimeError(
            f"Cannot synchronize full MPS from shards; missing qubits {missing}."
        )
    mps.tensors = [
        gathered[qubit].to(device=context.device) for qubit in range(mps.n_qubits)
    ]


def _mps_from_rank_tensors(
    rank_tensors: Mapping[int, Mapping[int, torch.Tensor]],
    *,
    n_qubits: int,
    config: MPSConfig,
    truncation_errors: Sequence[float] = (),
    truncation_records: Sequence[MPSTruncationRecord] = (),
) -> MPSState:
    tensors_by_qubit: dict[int, torch.Tensor] = {}
    for payload in rank_tensors.values():
        tensors_by_qubit.update(
            {int(qubit): tensor for qubit, tensor in payload.items()}
        )
    missing = [qubit for qubit in range(int(n_qubits)) if qubit not in tensors_by_qubit]
    if missing:
        raise RuntimeError(
            f"Cannot reconstruct MPS from rank shards; missing qubits {missing}."
        )
    out = MPSState(
        [tensors_by_qubit[qubit] for qubit in range(int(n_qubits))], config=config
    )
    out.truncation_errors = [float(value) for value in truncation_errors]
    out.truncation_records = list(truncation_records)
    return out


def _rank_tensors_from_mps(
    mps: MPSState,
    shards: Sequence[DistributedShardPlan],
) -> dict[int, dict[int, torch.Tensor]]:
    return {
        shard.rank: {qubit: mps.tensors[qubit] for qubit in shard.qubits}
        for shard in shards
    }


def _development_sharded_states(
    rank_tensors: Mapping[int, Mapping[int, torch.Tensor]],
    *,
    n_qubits: int,
    bsz: int,
    config: MPSConfig,
    shards: Sequence[DistributedShardPlan],
) -> tuple[ShardedMPSState, ...]:
    return tuple(
        ShardedMPSState(
            n_qubits=n_qubits,
            bsz=bsz,
            config=config,
            local_tensors=rank_tensors.get(shard.rank, {}),
            shards=shards,
            rank=shard.rank,
        )
        for shard in shards
    )


def _run_mps_site_sharded_local(
    circuit_or_ir: Any,
    *,
    world_size: int,
    bsz: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    boundary_transport: str = "auto",
    strict_sharded: bool = False,
    truncated_gradient: TruncatedGradient = "refuse",
    **_: Any,
) -> tuple[MPSState, _MPSExecutionStats]:
    """Run a single-process MPS development simulator with rank-owned tensors."""

    ir = ensure_circuit_ir(circuit_or_ir)
    seed_mps = _initial_mps(
        circuit_or_ir,
        bsz=bsz,
        device=device,
        dtype=dtype,
        max_bond=max_bond,
        cutoff=cutoff,
        truncated_gradient=truncated_gradient,
    )
    shards = _mps_shards(ir.n_wires, world_size)
    rank_tensors = _rank_tensors_from_mps(seed_mps, shards)
    config = seed_mps.config
    truncation_errors: list[float] = []
    owned_instruction_count = 0
    sharded_kernel_count = 0
    boundary_sync_count = 0
    full_sync_count = 0
    sync_bytes = 0
    boundary_transfer_bytes = 0
    boundary_syncs: list[DistributedBoundarySync] = []
    boundary_protocols: list[DistributedBoundaryProtocol] = []
    truncation_records: list[MPSTruncationRecord] = []
    full_mps_reconstruction_count = 0
    unsupported_instruction_count = 0
    normalized_boundary_transport = _resolve_boundary_transport(boundary_transport)

    for instruction in ir:
        owner = _instruction_owner(instruction, shards)
        site_local = _instruction_is_site_local(instruction, shards)
        boundary_local = _instruction_is_boundary_local(instruction, shards)
        if _is_one_qubit_unitary(instruction) and site_local:
            qubit = int(instruction.wires[0])
            matrix = _instruction_matrix_for_mps(
                instruction,
                bsz=seed_mps.bsz,
                device=device,
                dtype=seed_mps.dtype,
            )
            rank_tensors[owner][qubit] = _apply_one_mps_tensor(
                rank_tensors[owner][qubit], matrix
            )
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue
        if (
            site_local
            and len(instruction.wires) == 2
            and abs(int(instruction.wires[0]) - int(instruction.wires[1])) == 1
        ):
            first, second = int(instruction.wires[0]), int(instruction.wires[1])
            left_qubit = min(first, second)
            matrix = _instruction_matrix_for_mps(
                instruction,
                bsz=seed_mps.bsz,
                device=device,
                dtype=seed_mps.dtype,
            )
            left, right, split_info = _apply_two_mps_tensors_with_info(
                rank_tensors[owner][left_qubit],
                rank_tensors[owner][left_qubit + 1],
                matrix,
                config,
                reverse=first > second,
            )
            rank_tensors[owner][left_qubit] = left
            rank_tensors[owner][left_qubit + 1] = right
            step_error = float(split_info["discarded_weight"])
            if step_error > 0:
                truncation_errors.append(step_error)
            record = _truncation_record_from_split_info(
                split_info, bond=left_qubit, config=config
            )
            if record is not None:
                truncation_records.append(record)
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue
        if boundary_local:
            first, second = int(instruction.wires[0]), int(instruction.wires[1])
            boundary_sync = _boundary_sync_record(instruction, shards)
            tensor_bytes = _tensor_nbytes(
                rank_tensors[boundary_sync.left_rank][boundary_sync.left_qubit]
            ) + _tensor_nbytes(
                rank_tensors[boundary_sync.right_rank][boundary_sync.right_qubit]
            )
            protocol = DistributedBoundaryProtocol(
                sync=boundary_sync,
                stages=(
                    "local_sim_exchange_boundary_tensors",
                    "apply_two_site_update",
                    "local_sim_scatter_boundary_tensors",
                ),
                tensor_bytes=tensor_bytes,
                recipient_ranks=tuple(
                    sorted({boundary_sync.left_rank, boundary_sync.right_rank})
                ),
                transport=normalized_boundary_transport,
                estimated_transfer_bytes=tensor_bytes * 2,
                point_to_point_messages=2,
                collective_messages=0,
            )
            matrix = _instruction_matrix_for_mps(
                instruction,
                bsz=seed_mps.bsz,
                device=device,
                dtype=seed_mps.dtype,
            )
            left, right, split_info = _apply_two_mps_tensors_with_info(
                rank_tensors[boundary_sync.left_rank][boundary_sync.left_qubit],
                rank_tensors[boundary_sync.right_rank][boundary_sync.right_qubit],
                matrix,
                config,
                reverse=first > second,
            )
            rank_tensors[boundary_sync.left_rank][boundary_sync.left_qubit] = left
            rank_tensors[boundary_sync.right_rank][boundary_sync.right_qubit] = right
            step_error = float(split_info["discarded_weight"])
            if step_error > 0:
                truncation_errors.append(step_error)
            truncation_record = _truncation_record_from_split_info(
                split_info, bond=boundary_sync.left_qubit, config=config
            )
            if truncation_record is not None:
                truncation_records.append(truncation_record)
            boundary_syncs.append(boundary_sync)
            boundary_protocols.append(protocol)
            boundary_sync_count += 1
            boundary_transfer_bytes += protocol.estimated_transfer_bytes
            sync_bytes += protocol.estimated_transfer_bytes
            owned_instruction_count += 1
            sharded_kernel_count += 1
            continue

        unsupported_instruction_count += 1
        if strict_sharded:
            raise RuntimeError(
                "Strict distributed MPS only supports one-qubit gates, adjacent two-qubit gates "
                "within a shard, and adjacent two-qubit gates across a shard boundary. "
                f"Unsupported instruction {instruction.name!r} on qubits {tuple(instruction.wires)}."
            )
        fallback_mps = _mps_from_rank_tensors(
            rank_tensors,
            n_qubits=ir.n_wires,
            config=config,
            truncation_errors=truncation_errors,
            truncation_records=truncation_records,
        )
        fallback_mps.apply_instruction(instruction)
        truncation_errors = list(fallback_mps.truncation_errors)
        truncation_records = list(fallback_mps.truncation_records)
        rank_tensors = _rank_tensors_from_mps(fallback_mps, shards)
        full_sync_count += 1
        full_mps_reconstruction_count += 1
        sync_bytes += _mps_tensors_nbytes(
            fallback_mps, range(fallback_mps.n_qubits)
        ) * max(0, int(world_size) - 1)

    local = _mps_from_rank_tensors(
        rank_tensors,
        n_qubits=ir.n_wires,
        config=config,
        truncation_errors=truncation_errors,
        truncation_records=truncation_records,
    )
    return local, {
        "owned_instruction_count": owned_instruction_count,
        "sharded_kernel_count": sharded_kernel_count,
        "tensor_sync_count": 0,
        "boundary_sync_count": boundary_sync_count,
        "full_sync_count": full_sync_count,
        "sync_bytes": sync_bytes,
        "boundary_transfer_bytes": boundary_transfer_bytes,
        "boundary_syncs": tuple(boundary_syncs),
        "boundary_protocols": tuple(boundary_protocols),
        "local_simulation": True,
        "development_sharded_states": _development_sharded_states(
            rank_tensors,
            n_qubits=ir.n_wires,
            bsz=local.bsz,
            config=config,
            shards=shards,
        ),
        "full_mps_reconstruction_count": full_mps_reconstruction_count,
        "unsupported_instruction_count": unsupported_instruction_count,
    }


def _run_mps_site_sharded_sync(
    circuit_or_ir: Any,
    *,
    context: TorchDistributedContext,
    world_size: int,
    bsz: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    boundary_transport: str = "auto",
    truncated_gradient: TruncatedGradient = "refuse",
    **_: Any,
) -> tuple[MPSState, _MPSExecutionStats]:
    ir = ensure_circuit_ir(circuit_or_ir)
    mps = _initial_mps(
        circuit_or_ir,
        bsz=bsz,
        device=device,
        dtype=dtype,
        max_bond=max_bond,
        cutoff=cutoff,
        truncated_gradient=truncated_gradient,
    )
    shards = _mps_shards(ir.n_wires, world_size)
    local_sharded = ShardedMPSState(
        n_qubits=mps.n_qubits,
        bsz=mps.bsz,
        config=mps.config,
        local_tensors={
            qubit: mps.tensors[qubit]
            for shard in shards
            if shard.rank == context.rank
            for qubit in shard.qubits
        },
        shards=shards,
        context=context,
    )
    owned_instruction_count = 0
    sharded_kernel_count = 0
    tensor_sync_count = 0
    boundary_sync_count = 0
    full_sync_count = 0
    sync_bytes = 0
    boundary_transfer_bytes = 0
    boundary_syncs: list[DistributedBoundarySync] = []
    boundary_protocols: list[DistributedBoundaryProtocol] = []
    normalized_boundary_transport = _resolve_boundary_transport(boundary_transport)
    for instruction in ir:
        owner = _instruction_owner(instruction, shards)
        site_local = _instruction_is_site_local(instruction, shards)
        boundary_local = _instruction_is_boundary_local(instruction, shards)
        use_sharded_one = _is_one_qubit_unitary(instruction) and context.rank == owner
        use_sharded_two = (
            site_local
            and len(instruction.wires) == 2
            and abs(int(instruction.wires[0]) - int(instruction.wires[1])) == 1
            and context.rank == owner
        )
        if not site_local and not boundary_local:
            _sync_mps_from_sharded(mps, local_sharded, context=context)
        if use_sharded_one:
            qubit = int(instruction.wires[0])
            matrix = _instruction_matrix_for_mps(
                instruction,
                bsz=mps.bsz,
                device=context.device,
                dtype=mps.dtype,
            )
            local_sharded.apply_one_local(matrix, qubit)
            mps.tensors[qubit] = local_sharded.local_tensors[qubit]
            owned_instruction_count += 1
            sharded_kernel_count += 1
        elif use_sharded_two:
            first, second = int(instruction.wires[0]), int(instruction.wires[1])
            left_qubit = min(first, second)
            matrix = _instruction_matrix_for_mps(
                instruction,
                bsz=mps.bsz,
                device=context.device,
                dtype=mps.dtype,
            )
            split_info = local_sharded.apply_two_local(
                matrix, left_qubit, reverse=first > second
            )
            mps.tensors[left_qubit] = local_sharded.local_tensors[left_qubit]
            mps.tensors[left_qubit + 1] = local_sharded.local_tensors[left_qubit + 1]
            step_error = float(split_info["discarded_weight"])
            if step_error > 0:
                mps.truncation_errors.append(step_error)
            split_record = _truncation_record_from_split_info(
                split_info, bond=left_qubit, config=mps.config
            )
            if split_record is not None:
                mps.truncation_records.append(split_record)
            owned_instruction_count += 1
            sharded_kernel_count += 1
        elif context.rank == owner and not boundary_local:
            mps.apply_instruction(instruction)
            owned_instruction_count += 1
        if site_local:
            touched_wires = _site_local_touched_wires(instruction)
            _broadcast_mps_tensors(
                mps,
                touched_wires,
                src=owner,
                context=context,
            )
            _refresh_sharded_from_mps(local_sharded, mps)
            tensor_sync_count += 1
            sync_bytes += _mps_tensors_nbytes(mps, touched_wires) * max(
                0, context.world_size - 1
            )
        elif boundary_local:
            record = _boundary_sync_record(instruction, shards)
            protocol = _boundary_protocol_record(
                mps, record, transport=normalized_boundary_transport
            )
            boundary_syncs.append(record)
            boundary_protocols.append(protocol)
            _sync_boundary_mps_tensors(
                mps,
                record,
                instruction=instruction,
                context=context,
                transport=normalized_boundary_transport,
            )
            _refresh_sharded_from_mps(local_sharded, mps)
            if context.rank == record.owner_rank:
                owned_instruction_count += 1
            boundary_sync_count += 1
            boundary_transfer_bytes += protocol.estimated_transfer_bytes
            sync_bytes += protocol.estimated_transfer_bytes
        else:
            _broadcast_mps(mps, src=owner, context=context)
            _refresh_sharded_from_mps(local_sharded, mps)
            full_sync_count += 1
            sync_bytes += _mps_tensors_nbytes(mps, range(mps.n_qubits)) * max(
                0, context.world_size - 1
            )
    return mps, {
        "owned_instruction_count": owned_instruction_count,
        "sharded_kernel_count": sharded_kernel_count,
        "tensor_sync_count": tensor_sync_count,
        "boundary_sync_count": boundary_sync_count,
        "full_sync_count": full_sync_count,
        "sync_bytes": sync_bytes,
        "boundary_transfer_bytes": boundary_transfer_bytes,
        "boundary_syncs": tuple(boundary_syncs),
        "boundary_protocols": tuple(boundary_protocols),
    }


__all__ = [
    "DistributedIdentity",
    "DistributedIdentityError",
    "DistributedBoundaryProtocol",
    "DistributedBoundarySync",
    "DistributedMPSState",
    "DistributedShardPlan",
    "ShardedMPSState",
    "TorchDistributedContext",
    "destroy_torch_distributed",
    "init_torch_distributed",
    "require_verified_flagcx",
    "run_distributed_mps",
    "torch_distributed_is_available",
]
