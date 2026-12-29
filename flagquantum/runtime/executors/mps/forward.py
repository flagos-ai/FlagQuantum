"""PyTorch-native rank-owned MPS forward executor."""

from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from types import MappingProxyType
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import _resolve_process_group

from ....simulation import matrices
from ....simulation.mps.compiled_layers import (
    apply_compiled_mps_two_site_bucket,
    apply_local_product_run,
    apply_local_rotation_run,
    apply_mps_one_site_bucket,
)
from ....simulation.mps.models import MPSConfig
from ....simulation.mps.rank_local import (
    apply_pauli_product_site,
    instruction_matrix_for_mps,
    tensor_nbytes,
)
from ....simulation.mps.rank_local import (
    apply_rank_local_mps_instruction as _apply_rank_local_instruction,
)
from ....simulation.mps.site_kernels import site_kernel_cache_policy
from ....simulation.mps.state import MPSState
from ....simulation.mps.training_policy import cuda_stream_is_capturing, mps_svd_driver
from .canonicalization import canonicalize_rank_owned_mps
from .compiled_layers import (
    _PreparedMPSOutput,
    device_memory_metadata,
    prepare_compiled_mps_layer,
    require_layer_cache_drained,
)
from .distribution import (
    _ForwardReport,
    _global_mps_layout,
    _migrate_exact_batches,
    _MigrationBatch,
    _mps_owner_lookup,
    _plan_migration_batches,
    _plan_mps_rebalance,
    apply_rank_boundary_gate,
    apply_rank_boundary_gate_batch,
    migrate_mps_partitions,
    plan_pauli_product_splits,
    rebalance_mps_if_needed,
)
from .errors import (
    MPSForwardLifetimeError,
    MPSFullMaterializationError,
    NonlocalMPSCompilationError,
    add_exception_note,
)
from .factorization import (
    FactorizationWorkspacePolicy,
    MemoryProvider,
    cuda_factorization_memory_snapshot,
)
from .metadata_transport import all_gather_json
from .p2p_transport import (
    TORCH_DISTRIBUTED_P2P,
    MPSTensorTransport,
    TorchDistributedMPSTensorTransport,
    _CappedGateTransport,
    _SquareTransferTransport,
)
from .records import TorchDistributedMPSForwardResult
from .scheduling import (
    MPSForwardInstructionSchedule,
    _can_pipeline_boundary_batches,
    _rank_boundary_gate_batches,
    _rank_local_one_site_batches,
    _rank_local_two_site_batches,
    _same_host_pipeline_boundary_gate_batches,
    plan_mps_forward_schedule,
)
from .state import (
    MPSPartition,
    RankOwnedMPSState,
    _zero_product_sites,
    initial_mps_ownership,
)

_prepare_compiled_layer = prepare_compiled_mps_layer


_ROTATION_NAMES = frozenset(("rx", "ry", "rz", "rxx", "ryy", "rzz"))
_Migration = tuple[int, tuple[tuple[int, ...], ...]]
_Plan = tuple[Mapping[int, int], _Migration | None, tuple[_MigrationBatch, ...]]
_PlanKey = tuple[int, int, int, int, float, int | None, tuple[tuple[int, int], ...]]
_ROTATION_PLANS: OrderedDict[_PlanKey, _Plan] = OrderedDict()
_PLAN_LOCK = threading.Lock()


def _fits_exact_sweep(bonds: list[tuple[int, int]], sites: int, cap: int) -> bool:
    """Prove every original thin split fits before changing any factorization."""
    dimensions = [1] * (sites + 1)
    for _, left in bonds:
        rank = 2 * min(dimensions[left], dimensions[left + 2])
        if rank > cap:
            return False
        dimensions[left + 1] = rank
    return True


def _ordered_plan(
    instructions: tuple[Any, ...],
    *,
    n_qubits: int,
    world_size: int,
    batch_size: int,
    element_size: int,
    max_bond: int | None,
    threshold: float,
    rotation_bonds: list[tuple[int, int]] | None,
) -> _Plan:
    """Reuse shape decisions only. No circuit, parameter or device is retained."""
    key = None
    topology = rotation_bonds if max_bond is None else None
    if (
        type(max_bond) is int
        and world_size > 1
        and len(instructions) <= 4096
        and n_qubits <= 8192
    ):
        # At zero cutoff the capped planner uses only the ordered cuts and
        # the cap. It never selects product splits or migration batches.
        # Store plain integers so even tensor-valued indices cannot retain
        # a device allocation or an autograd graph.
        topology = [
            (index, min(int(site) for site in gate.wires))
            for index, gate in enumerate(instructions)
            if len(gate.wires) == 2
        ]
    if (
        topology
        and len(topology) <= 4096
        and type(threshold) in (int, float)
        and n_qubits <= 8192
    ):
        key = (
            n_qubits,
            world_size,
            batch_size,
            element_size,
            threshold,
            max_bond,
            tuple(topology),
        )
        with _PLAN_LOCK:
            cached = _ROTATION_PLANS.get(key)
            if cached is not None:
                _ROTATION_PLANS.move_to_end(key)
                return cached
    splits = (
        plan_pauli_product_splits(instructions, n_qubits) if max_bond is None else {}
    )
    migration = _plan_mps_rebalance(
        instructions,
        n_qubits=n_qubits,
        world_size=world_size,
        batch_size=batch_size,
        element_size=element_size,
        max_bond=max_bond,
        cutoff=0.0,
        threshold=threshold,
        product_splits=splits,
    )
    batches = (
        _plan_migration_batches(
            rotation_bonds,
            splits,
            migration[0],
            migration[1],
            n_qubits,
            batch_size,
            element_size,
        )
        if rotation_bonds and max_bond is None and migration is not None
        else ()
    )
    result = (MappingProxyType(splits), migration, batches)
    if key is not None:
        with _PLAN_LOCK:
            _ROTATION_PLANS[key] = result
            _ROTATION_PLANS.move_to_end(key)
            if len(_ROTATION_PLANS) > 8:
                _ROTATION_PLANS.popitem(last=False)
    return result


def _forward_svd_driver(
    device: torch.device,
    *,
    dtype: torch.dtype,
    batch_size: int,
    max_bond: int | None,
    cutoff: float,
    global_error_budget: float | None,
    truncation_gradient_policy: str,
) -> str:
    """Limit automatic FP64 Gram routing to measured no-grad A800 forwards."""
    if (
        device.type == "cuda"
        and dtype == torch.complex64
        and batch_size == 1
        and type(max_bond) is int
        and max_bond == 64
        and cutoff == 0
        and global_error_budget is None
        and truncation_gradient_policy == "unsupported"
        and not torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
        and "FQ_MPS_SVD_DRIVER" not in os.environ
        and "FQ_MPS_AUTO" not in os.environ
        and not torch.compiler.is_compiling()
        and not cuda_stream_is_capturing(device)
        and str(torch.get_device_module(device).get_device_name(device)).startswith(
            "NVIDIA A800"
        )
    ):
        return "auto"
    return mps_svd_driver(device)


def execute_torch_distributed_mps_forward(
    circuit_or_ir: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    rebalance_threshold: float = 1.5,
    canonical_center: int | None = None,
    global_error_budget: float | None = None,
    error_budget_policy: str = "enforce",
    truncation_gradient_policy: str = "unsupported",
    compile_site_kernels: bool = False,
    layer_lifecycle_callback: Callable[[dict[str, Any]], None] | None = None,
    factorization_workspace_policy: FactorizationWorkspacePolicy | None = None,
    factorization_memory_provider: MemoryProvider = cuda_factorization_memory_snapshot,
    p2p_transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
    process_group: Any | None = None,
) -> TorchDistributedMPSForwardResult:
    """Execute adjacent-gate IR while retaining only rank-owned MPS sites."""

    primary_error: BaseException | None = None
    try:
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
        if compile_site_kernels and rebalance_threshold != float("inf"):
            raise ValueError("compiled site buckets require rebalance_threshold=inf")
        group = _resolve_process_group(process_group)
        world_size = (
            dist.get_world_size() if group is None else dist.get_world_size(group)
        )
        rank = dist.get_rank() if group is None else dist.get_rank(group)
        backend = str(dist.get_backend() if group is None else dist.get_backend(group))
        if (
            group is not None
            and isinstance(p2p_transport, TorchDistributedMPSTensorTransport)
            and p2p_transport.process_group is None
        ):
            p2p_transport = TorchDistributedMPSTensorTransport(group)
        local_world_size = _placement.resolve_local_world_size(world_size)
        resolved_device = torch.device(device or "cpu")
        resolved_dtype = dtype or getattr(torch, ir.dtype)
        bsz = int(ir.metadata.get("batch_size", 1))
        plan_rebalances = cutoff == 0 and rebalance_threshold != float("inf")
        rotation_bonds: list[tuple[int, int]] | None = [] if plan_rebalances else None
        names: set[str] = set()
        two_site_count = 0
        for index, instruction in enumerate(ir.instructions):
            wires = instruction.wires
            two_site_count += len(wires) == 2
            if rotation_bonds is not None:
                if (
                    instruction.name not in _ROTATION_NAMES
                    or instruction.matrix is not None
                    or instruction.metadata
                ):
                    rotation_bonds = None
                else:
                    names.add(instruction.name)
                    if len(wires) == 2:
                        rotation_bonds.append((index, min(wires)))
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
        if rotation_bonds is not None and any(
            matrices.gate_entry(name) is not getattr(matrices, name + "_mat")
            for name in names
        ):
            rotation_bonds = None
        # For built-in rotations the product split never exceeds the thin
        # rank. Induction over the cuts therefore bounds both plans. Even
        # one later truncation would be sensitive to a change of gauge.
        exact_plan = max_bond is None or (
            type(max_bond) is int
            and max_bond > 0
            and rotation_bonds is not None
            and bool(rotation_bonds)
            and _fits_exact_sweep(rotation_bonds, ir.n_wires, max_bond)
        )
        if compile_site_kernels:
            # Compiled layers own instruction-indexed caches and must execute in
            # their prepared order. The ordinary executor can reorder gates only
            # after independently proving that doing so preserves every
            # noncommuting pair.
            instruction_schedule = MPSForwardInstructionSchedule(
                tuple(range(len(ir.instructions))),
                int(bool(ir.instructions)),
                0,
                policy="compiled_layer_order",
            )
        elif plan_rebalances or rebalance_threshold != float("inf"):
            # Migration checkpoints and adaptive rebalancing are defined over
            # the original two-site gate ordinals. Keep that order until those
            # policies have their own schedule-aware definition.
            instruction_schedule = MPSForwardInstructionSchedule(
                tuple(range(len(ir.instructions))),
                len(ir.instructions),
                0,
                policy="rebalance_ordered",
            )
        else:
            instruction_schedule = plan_mps_forward_schedule(
                ir.instructions,
                ownership=ownership,
            )
        product_splits: Mapping[int, int] = {}
        planned_rebalance = None
        migration_batches: tuple[_MigrationBatch, ...] = ()
        if plan_rebalances:
            product_splits, planned_rebalance, migration_batches = _ordered_plan(
                ir.instructions,
                n_qubits=ir.n_wires,
                world_size=world_size,
                batch_size=bsz,
                element_size=resolved_dtype.itemsize,
                max_bond=None if exact_plan else max_bond,
                threshold=rebalance_threshold,
                rotation_bonds=rotation_bonds,
            )
        local_tensors = _zero_product_sites(
            ownership[rank], bsz, resolved_dtype, resolved_device
        )
        factorization_workspace_policy = factorization_workspace_policy or (
            FactorizationWorkspacePolicy(
                svd_driver=_forward_svd_driver(
                    resolved_device,
                    dtype=resolved_dtype,
                    batch_size=bsz,
                    max_bond=max_bond,
                    cutoff=cutoff,
                    global_error_budget=global_error_budget,
                    truncation_gradient_policy=truncation_gradient_policy,
                )
            )
        )
        local_two_site_batches = (
            _rank_local_two_site_batches(
                ir.instructions,
                ownership,
                instruction_schedule,
                rank,
            )
            if not compile_site_kernels
            and not plan_rebalances
            and rebalance_threshold == float("inf")
            and factorization_workspace_policy.memory_budget_bytes is None
            else {}
        )
        local_one_site_batches = (
            _rank_local_one_site_batches(
                ir.instructions,
                ownership,
                instruction_schedule,
                rank,
            )
            if not compile_site_kernels
            and not plan_rebalances
            and rebalance_threshold == float("inf")
            and factorization_workspace_policy.memory_budget_bytes is None
            else {}
        )
        batched_one_site_members = {
            member for group in local_one_site_batches.values() for member in group[1:]
        }
        batched_two_site_members = {
            member for group in local_two_site_batches.values() for member in group[1:]
        }
        pipeline_boundary_batches_allowed = (
            not compile_site_kernels
            and not plan_rebalances
            and rebalance_threshold == float("inf")
            and factorization_workspace_policy.memory_budget_bytes is None
        )
        boundary_gate_batches: dict[int, tuple[int, ...]] = {}
        if pipeline_boundary_batches_allowed and _can_pipeline_boundary_batches(
            p2p_transport,
            batch_size=bsz,
            max_bond=max_bond,
            element_size=torch.empty(
                (),
                dtype=resolved_dtype,
            ).element_size(),
            world_size=world_size,
            rank=rank,
            local_world_size=local_world_size,
            include_cross_host=True,
        ):
            boundary_gate_batches = _rank_boundary_gate_batches(
                ir.instructions,
                ownership,
                instruction_schedule,
            )
        elif pipeline_boundary_batches_allowed and _can_pipeline_boundary_batches(
            p2p_transport,
            batch_size=bsz,
            max_bond=max_bond,
            element_size=torch.empty(
                (),
                dtype=resolved_dtype,
            ).element_size(),
            world_size=world_size,
            rank=rank,
            local_world_size=local_world_size,
        ):
            boundary_gate_batches = _same_host_pipeline_boundary_gate_batches(
                ir.instructions,
                ownership,
                instruction_schedule,
                local_world_size=local_world_size,
            )
        batched_boundary_members = {
            member for group in boundary_gate_batches.values() for member in group[1:]
        }
        state = RankOwnedMPSState(
            n_qubits=ir.n_wires,
            bsz=bsz,
            rank=rank,
            world_size=world_size,
            config=MPSConfig(
                max_bond=max_bond,
                cutoff=cutoff,
                svd_driver=factorization_workspace_policy.svd_driver,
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
            process_group=group,
        )
        local_count = boundary_count = messages = byte_count = rebalances = 0
        rebalance_messages = rebalance_bytes = 0
        local_truncation_records: list[dict[str, Any]] = []
        # The ordered product plan is shared by all ranks. Preserve the old
        # rank-major order using the left owner at each gate, before migration.
        planned_records: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
        measured_slots: list[list[int]] = [[] for _ in range(world_size)]
        history = [ownership]
        owner_by_wire = _mps_owner_lookup(ownership, ir.n_wires)
        precomputed: dict[int, _PreparedMPSOutput] = {}
        prepared: set[int] = set()
        layer_ends: dict[int, tuple[int, int, str, int]] = {}
        layer_lifecycle_records: list[dict[str, Any]] = []
        factorization_records: list[dict[str, Any]] = []
        layer_sequence = 0
        outputs: tuple[torch.Tensor, ...]
        split_info: Mapping[str, Any] | None
        capped_transport = (
            _CappedGateTransport(
                rank, p2p_transport.process_group, ir.n_wires, bsz, max_bond
            )
            if world_size > 1
            and plan_rebalances
            and not exact_plan
            and type(max_bond) is int
            and max_bond > 0
            and type(p2p_transport) is TorchDistributedMPSTensorTransport
            else None
        )
        capped_counts = (
            [0] * world_size
            if capped_transport is not None and 0 < two_site_count <= 8192 // 6
            else None
        )
        # Bound the extra live site even when the caller has no workspace cap.
        prefetch_transport = (
            capped_transport
            if capped_transport is not None
            and (backend, resolved_device.type) in {("nccl", "cuda"), ("gloo", "cpu")}
            and factorization_workspace_policy.memory_budget_bytes is None
            and bsz * capped_transport.cap**2 * 2 * resolved_dtype.itemsize
            <= 8 * 1024 * 1024
            else None
        )
        no_prefetch = nullcontext()
        two_site_gate_index = 0
        # The ordered schedule keeps migration checkpoints in input order.
        # A local rotation run never crosses a two-site gate, so ownership
        # stays fixed throughout the run even after an earlier migration.
        pack_rotations = (
            plan_rebalances
            and factorization_workspace_policy.memory_budget_bytes is None
        )
        rotation_limit = min(
            8 * 1024 * 1024, site_kernel_cache_policy().max_accounted_input_bytes
        )
        product_stop = 0
        rotation_stop = 0
        packed_rotations = False
        for instruction_index in instruction_schedule.instruction_order:
            if pack_rotations:
                if instruction_index < rotation_stop:
                    continue
                rotation_stop = instruction_index
                for pos in range(
                    instruction_index,
                    min(instruction_index + 256, len(ir.instructions)),
                ):
                    gate = ir.instructions[pos]
                    if (
                        len(gate.wires) != 1
                        or gate.name not in {"rx", "ry", "rz"}
                        or gate.matrix is not None
                        or gate.metadata
                    ):
                        break
                    rotation_stop = pos + 1
                if rotation_stop > instruction_index + 1:
                    applied, packed = apply_local_rotation_run(
                        ir.instructions[instruction_index:rotation_stop],
                        state.local_tensors,
                        max_bytes=rotation_limit,
                    )
                    local_count += applied
                    packed_rotations |= packed
                    continue
            if instruction_index in batched_one_site_members:
                continue
            if instruction_index in batched_two_site_members:
                continue
            if instruction_index in batched_boundary_members:
                continue
            one_site_batch_indices = local_one_site_batches.get(instruction_index)
            if one_site_batch_indices is not None:
                one_site_batch_by_shape: dict[
                    tuple[tuple[int, ...], torch.dtype, torch.device], list[int]
                ] = {}
                for member in one_site_batch_indices:
                    wire = int(ir.instructions[member].wires[0])
                    tensor = state.local_tensors[wire]
                    one_site_key = (tuple(tensor.shape), tensor.dtype, tensor.device)
                    one_site_batch_by_shape.setdefault(one_site_key, []).append(member)
                one_site_outputs_by_index: dict[int, torch.Tensor] = {}
                for members in one_site_batch_by_shape.values():
                    outputs = apply_mps_one_site_bucket(
                        tuple(ir.instructions[member] for member in members),
                        tuple(
                            state.local_tensors[int(ir.instructions[member].wires[0])]
                            for member in members
                        ),
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                        compile_ry=False,
                    )
                    one_site_outputs_by_index.update(zip(members, outputs, strict=True))
                for member in one_site_batch_indices:
                    wire = int(ir.instructions[member].wires[0])
                    state.local_tensors[wire] = one_site_outputs_by_index[member]
                local_count += len(one_site_batch_indices)
                continue
            batch_indices = local_two_site_batches.get(instruction_index)
            if batch_indices is not None:
                two_site_batch_by_shape: dict[
                    tuple[tuple[int, ...], tuple[int, ...]], list[int]
                ] = {}
                for member in batch_indices:
                    wires = tuple(int(wire) for wire in ir.instructions[member].wires)
                    two_site_key = (
                        tuple(state.local_tensors[wires[0]].shape),
                        tuple(state.local_tensors[wires[1]].shape),
                    )
                    two_site_batch_by_shape.setdefault(two_site_key, []).append(member)
                two_site_outputs_by_index: dict[
                    int, tuple[torch.Tensor, torch.Tensor, Mapping[str, Any]]
                ] = {}
                for members in two_site_batch_by_shape.values():
                    bond = max(
                        max(
                            left_shape[1],
                            left_shape[-1],
                            right_shape[1],
                            right_shape[-1],
                        )
                        for left_shape, right_shape in two_site_batch_by_shape
                    )
                    chunk_limit = factorization_workspace_policy.maximum_chunk_size
                    if bond >= factorization_workspace_policy.high_bond_threshold:
                        chunk_limit = min(
                            chunk_limit,
                            factorization_workspace_policy.high_bond_maximum_chunk_size,
                        )
                    for start in range(0, len(members), chunk_limit):
                        chunk = members[start : start + chunk_limit]
                        if len(chunk) == 1:
                            member = chunk[0]
                            instruction = ir.instructions[member]
                            wires = tuple(int(wire) for wire in instruction.wires)
                            outputs, split_info = _apply_rank_local_instruction(
                                instruction,
                                (
                                    state.local_tensors[wires[0]],
                                    state.local_tensors[wires[1]],
                                ),
                                state.config,
                                bsz=bsz,
                                device=resolved_device,
                                dtype=resolved_dtype,
                            )
                            assert split_info is not None
                            two_site_outputs_by_index[member] = (
                                outputs[0],
                                outputs[1],
                                split_info,
                            )
                            continue
                        split_outputs = apply_compiled_mps_two_site_bucket(
                            tuple(ir.instructions[member] for member in chunk),
                            tuple(
                                state.local_tensors[
                                    min(
                                        int(wire)
                                        for wire in ir.instructions[member].wires
                                    )
                                ]
                                for member in chunk
                            ),
                            tuple(
                                state.local_tensors[
                                    min(
                                        int(wire)
                                        for wire in ir.instructions[member].wires
                                    )
                                    + 1
                                ]
                                for member in chunk
                            ),
                            state.config,
                            bsz=bsz,
                            device=resolved_device,
                            dtype=resolved_dtype,
                            isolate_factorizations=False,
                            svd_driver=factorization_workspace_policy.svd_driver,
                            compiled=False,
                        )
                        for member, (left, right, split_info) in zip(
                            chunk, split_outputs, strict=True
                        ):
                            two_site_outputs_by_index[member] = (
                                left,
                                right,
                                split_info,
                            )
                for member in batch_indices:
                    instruction = ir.instructions[member]
                    wires = tuple(int(wire) for wire in instruction.wires)
                    left_output, right_output, output_info = two_site_outputs_by_index[
                        member
                    ]
                    state.local_tensors[wires[0]] = left_output
                    state.local_tensors[wires[1]] = right_output
                    local_truncation_records.append(
                        {
                            **dict(output_info),
                            "bond": wires[0],
                            "source": "rank_local_gate",
                        }
                    )
                local_count += len(batch_indices)
                continue
            boundary_batch_indices = boundary_gate_batches.get(instruction_index)
            if boundary_batch_indices is not None:
                boundary_gates: list[tuple[Any, torch.Tensor | None]] = []
                for member in boundary_batch_indices:
                    instruction = ir.instructions[member]
                    trimmed_left_wire = min(int(wire) for wire in instruction.wires)
                    matrix = (
                        instruction_matrix_for_mps(
                            instruction,
                            bsz=bsz,
                            device=resolved_device,
                            dtype=resolved_dtype,
                        )
                        if state.owner(trimmed_left_wire) == rank
                        else None
                    )
                    boundary_gates.append((instruction, matrix))
                event_messages, event_bytes, records = apply_rank_boundary_gate_batch(
                    state,
                    boundary_gates,
                    transport=p2p_transport,
                )
                del boundary_gates
                boundary_count += len(boundary_batch_indices)
                messages += event_messages
                byte_count += event_bytes
                local_truncation_records.extend(records)
                continue
            instruction = ir.instructions[instruction_index]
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
            wires = instruction.wires
            owners = {owner_by_wire[wire] for wire in wires}
            if capped_transport is not None and len(wires) == 2:
                left_site = min(wires)
                if capped_counts is not None:
                    capped_counts[owner_by_wire[left_site]] += 1
                capped_transport.advance(left_site, boundary=len(owners) == 2)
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
                        outputs, _ = _apply_rank_local_instruction(
                            instruction,
                            (state.local_tensors[wires[0]],),
                            state.config,
                            bsz=bsz,
                            device=resolved_device,
                            dtype=resolved_dtype,
                        )
                    state.local_tensors[wires[0]] = outputs[0]
                    local_count += 1
            elif instruction_index in product_splits:
                # A shared two-term index across the cut lets both owners
                # construct their factors without exchanging either site.
                if pack_rotations and instruction_index >= product_stop:
                    # A migration occurs after its ordinal gate. No later
                    # factor may touch the old owner's tensors before that.
                    limit = 256
                    if planned_rebalance and two_site_gate_index < planned_rebalance[0]:
                        limit = min(limit, planned_rebalance[0] - two_site_gate_index)
                    used: set[int] = set()
                    stop = instruction_index
                    while stop in product_splits and stop - instruction_index < limit:
                        candidate = ir.instructions[stop]
                        if candidate.metadata or not used.isdisjoint(candidate.wires):
                            break
                        used.update(candidate.wires)
                        stop += 1
                    if stop - instruction_index >= 2:
                        apply_local_product_run(
                            ir.instructions[instruction_index:stop],
                            state.local_tensors,
                            max_bytes=rotation_limit,
                        )
                        product_stop = stop
                if rank in owners:
                    if instruction_index >= product_stop:
                        left_wire = min(wires)
                        for wire in (left_wire, left_wire + 1):
                            if wire in state.local_tensors:
                                state.local_tensors[wire] = apply_pauli_product_site(
                                    state.local_tensors[wire],
                                    instruction,
                                    left=wire == left_wire,
                                )
                    if len(owners) == 1:
                        local_count += 1
                if len(owners) > 1:
                    boundary_count += 1
                left_wire = min(wires)
                inner = product_splits[instruction_index]
                planned_records[owner_by_wire[left_wire]].append(
                    {
                        "bond": left_wire,
                        "discarded_weight": 0.0,
                        "method": "pauli_product",
                        "original_rank": inner,
                        "rank": inner,
                        "source": (
                            "rank_local_gate"
                            if len(owners) == 1
                            else "rank_boundary_gate"
                        ),
                    }
                )
            elif len(owners) == 1:
                owner = next(iter(owners))
                if rank == owner:
                    left_wire = min(wires)
                    if instruction_index in precomputed:
                        cached_output = precomputed.pop(instruction_index)
                        if len(cached_output) != 3:
                            raise MPSForwardLifetimeError(
                                "two-site compiled MPS instruction requires two cached "
                                "tensors and split metadata"
                            )
                        updated_left, updated_right, split_info = cached_output
                    else:
                        # A local split ending at the partition cut cannot change
                        # the next owner's input. Post only the immediately following
                        # receive, without crossing a migration or another P2P call.
                        site = left_wire + 2
                        if (
                            prefetch_transport is not None
                            and site < ir.n_wires
                            and owner_by_wire[site] != rank
                            and instruction_index + 1 < len(ir.instructions)
                            and ir.instructions[instruction_index + 1].wires
                            == (site - 1, site)
                            and (
                                planned_rebalance is None
                                or planned_rebalance[0] != two_site_gate_index + 1
                            )
                        ):
                            overlap: AbstractContextManager[None] = (
                                prefetch_transport.prefetch(
                                    owner_by_wire[site],
                                    site,
                                    state.local_tensors[left_wire],
                                )
                            )
                        else:
                            overlap = no_prefetch
                        with overlap:
                            outputs, split_info = _apply_rank_local_instruction(
                                instruction,
                                (
                                    state.local_tensors[left_wire],
                                    state.local_tensors[left_wire + 1],
                                ),
                                state.config,
                                bsz=bsz,
                                device=resolved_device,
                                dtype=resolved_dtype,
                            )
                        updated_left, updated_right = outputs
                        assert split_info is not None
                    state.local_tensors[left_wire] = updated_left
                    state.local_tensors[left_wire + 1] = updated_right
                    local_truncation_records.append(
                        {
                            **dict(split_info),
                            "bond": left_wire,
                            "source": "rank_local_gate",
                        }
                    )
                    local_count += 1
            else:
                matrix = (
                    instruction_matrix_for_mps(
                        instruction,
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                    )
                    if capped_transport is None or rank == owner_by_wire[min(wires)]
                    else None
                )
                event_messages, event_bytes, record = apply_rank_boundary_gate(
                    state,
                    instruction,
                    matrix,
                    transport=capped_transport or p2p_transport,
                )
                del matrix
                boundary_count += 1
                messages += event_messages
                byte_count += event_bytes
                if record is not None:
                    local_truncation_records.append(record)
            if len(wires) == 2:
                if product_splits and instruction_index not in product_splits:
                    reporter = owner_by_wire[min(wires)]
                    measured_slots[reporter].append(len(planned_records[reporter]))
                    planned_records[reporter].append({})
                two_site_gate_index += 1
                if plan_rebalances:
                    if (
                        planned_rebalance is not None
                        and two_site_gate_index == planned_rebalance[0]
                        and state.ownership != planned_rebalance[1]
                    ):
                        if (
                            migration_batches
                            and type(p2p_transport)
                            is TorchDistributedMPSTensorTransport
                        ):
                            event_messages, event_bytes = _migrate_exact_batches(
                                state,
                                planned_rebalance[1],
                                migration_batches,
                                p2p_transport.process_group,
                            )
                        else:
                            event_messages, event_bytes = migrate_mps_partitions(
                                state,
                                planned_rebalance[1],
                                transport=p2p_transport,
                            )
                        rebalance_messages += event_messages
                        rebalance_bytes += event_bytes
                        rebalances += 1
                        history.append(state.ownership)
                        owner_by_wire = _mps_owner_lookup(state.ownership, ir.n_wires)
                elif rebalance_threshold != float("inf"):
                    rebalanced, event_messages, event_bytes = rebalance_mps_if_needed(
                        state,
                        rebalance_threshold,
                        transport=p2p_transport,
                    )
                    rebalance_messages += event_messages
                    rebalance_bytes += event_bytes
                    if rebalanced:
                        rebalances += 1
                        history.append(state.ownership)
                        owner_by_wire = _mps_owner_lookup(state.ownership, ir.n_wires)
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
        report = (
            _ForwardReport.prepare(
                state,
                measured_slots,
                local_truncation_records,
                backend=backend,
                capped_counts=capped_counts,
            )
            if world_size > 1 and (product_splits or capped_counts is not None)
            else None
        )
        # Only commute scalar factors for unitary product components.
        # General nonunitary input may have arbitrarily large intermediate scales.
        independent = (
            pack_rotations
            and exact_plan
            and len(product_splits) == two_site_count
            and len(state.local_tensors) >= 5
            and rotation_bonds is not None
        )
        options: dict[str, Any] = {}
        if independent:
            options["independent_components"] = True
        if report is not None:
            options["report"] = report
        # Starting at unit bonds, every cut D obeys D <= 2*min(L,R).
        # An exact split sets D to that bound or doubles D without exceeding
        # it. A fixed cap also preserves this invariant because the previous
        # dimension never exceeded the cap. No update shrinks D.
        # Consequently neither QR sweep reduces a bond and the receiver
        # knows the square transfer shape from its own site, even after moves.
        sweep_transport = p2p_transport
        if (
            world_size > 1
            and plan_rebalances
            and (exact_plan or capped_transport is not None)
            and type(p2p_transport) is TorchDistributedMPSTensorTransport
        ):
            sweep_transport = _SquareTransferTransport(
                rank, p2p_transport.process_group
            )
        # Choose the collective from shared plan data only. A final partition
        # cut untouched by any two-site gate still has bond dimension one.
        if (
            world_size >= 4
            and 0 < bsz * world_size <= 4096
            and backend in ("gloo", "nccl")
            and resolved_dtype in (torch.complex64, torch.complex128)
            and canonical_center in (None, state.n_qubits - 1)
            and type(sweep_transport) is _SquareTransferTransport
            and pack_rotations
            and rotation_bonds is not None
            and len(product_splits) == two_site_count
        ):
            cuts = {sites[-1] for sites in state.ownership[:-1]}
            if not any(bond in cuts for _, bond in rotation_bonds):
                # The endpoint has one outer dimension of one, so any
                # exact product split there leaves its inner dimension two.
                paired = any(bond == state.n_qubits - 2 for _, bond in rotation_bonds)
                options["scale_row_elements"] = bsz * (4 if paired else 2)
        canonicalization = canonicalize_rank_owned_mps(
            state, center=canonical_center, transport=sweep_transport, **options
        )
        bond_dimensions, rank_tensor_bytes = (
            report.layout
            if report is not None and report.layout is not None
            else _global_mps_layout(state)
        )
        if len(product_splits) == two_site_count:
            gathered_records = tuple(planned_records)
        else:
            if report is not None and report.measured is not None:
                measured = report.measured
            elif world_size == 1:
                measured = (local_truncation_records,)
            elif group is None:
                measured = all_gather_json(local_truncation_records)
            else:
                measured = all_gather_json(
                    local_truncation_records, process_group=group
                )
            if product_splits:
                for planned, slots, readings in zip(
                    planned_records, measured_slots, measured, strict=True
                ):
                    for slot, reading in zip(slots, readings, strict=True):
                        planned[slot] = reading
                gathered_records = tuple(planned_records)
            else:
                gathered_records = measured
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
                f"distributed MPS truncation error exceeded global_error_budget: {detail}"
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
        return TorchDistributedMPSForwardResult(
            shard_state=state,
            local_gate_count=local_count,
            boundary_gate_count=boundary_count,
            boundary_messages=messages,
            boundary_bytes=byte_count,
            rebalance_messages=rebalance_messages,
            rebalance_bytes=rebalance_bytes,
            rebalance_count=rebalances,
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
            gate_matrix_materialization=(
                "per_instruction_last_use"
                if not packed_rotations
                else "bounded_local_rotation_columns"
            ),
            point_to_point_transport=p2p_transport.communication_primitive,
            instruction_schedule_policy=instruction_schedule.policy,
            instruction_schedule_wave_count=instruction_schedule.wave_count,
            instruction_schedule_reordered_count=(
                instruction_schedule.reordered_instruction_count
            ),
            instruction_execution_order=instruction_schedule.instruction_order,
        )

    except BaseException as error:
        primary_error = error
        raise
    finally:
        drain = getattr(p2p_transport, "drain", None)
        if callable(drain):
            try:
                drain()
            except BaseException as cleanup_error:
                if primary_error is None:
                    raise
                _add_transport_cleanup_note(primary_error, cleanup_error)


def _add_transport_cleanup_note(
    primary: BaseException,
    cleanup: BaseException,
) -> None:
    """Attach a cleanup failure without hiding the forward failure."""
    note = (
        "MPS point-to-point transport drain also failed: "
        f"{type(cleanup).__name__}: {cleanup}"
    )
    add_exception_note(primary, note)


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
    group = state.process_group
    table_records = [
        (wire, tuple(int(dim) for dim in state.local_tensors[wire].shape))
        for wire in owned
    ]
    tables = (
        all_gather_json(table_records)
        if group is None
        else all_gather_json(table_records, process_group=group)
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
    world_size = dist.get_world_size() if group is None else dist.get_world_size(group)
    buffers = [torch.empty_like(padded) for _ in range(world_size)]
    if group is None:
        dist.all_gather(buffers, padded)
    else:
        dist.all_gather(buffers, padded, group=group)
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
