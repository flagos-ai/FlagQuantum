"""PyTorch-native rank-owned MPS forward executor."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from functools import partial
from types import MappingProxyType
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import _resolve_process_group

from ....simulation import matrices
from ....simulation.mps.canonicalization import scale_independent_records
from ....simulation.mps.compiled_layers import (
    apply_compiled_mps_two_site_bucket,
    apply_local_product_run,
    apply_local_rotation_run,
    apply_mps_one_site_bucket,
    pack_owned_pair_rotations,
)
from ....simulation.mps.models import MPSConfig
from ....simulation.mps.parity import parity_order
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
from .canonicalization import (
    _TruncationSweep,
    _validate_canonical_inference,
    canonicalize_rank_owned_mps,
)
from .compiled_layers import (
    _PreparedMPSOutput,
    device_memory_metadata,
    prepare_compiled_mps_layer,
    require_layer_cache_drained,
)
from .distribution import (
    _balance_sweep_storage,
    _ForwardReport,
    _global_mps_layout,
    _migrate_exact_batches,
    _MigrationBatch,
    _mps_owner_lookup,
    _plan_migration_batches,
    _plan_mps_rebalance,
    _prefetch_context,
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
    _add_transport_cleanup_note,
    _validate_forward_errors,
)
from .factorization import (
    FactorizationWorkspacePolicy,
    MemoryProvider,
    _forward_svd_policy,
    cuda_factorization_memory_snapshot,
)
from .lookahead import (
    _advance_disjoint_layer,
    _advance_sweep_tail,
    _projected_layer_work,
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
    _brickwork_sweeps,
    _can_pipeline_boundary_batches,
    _center_projection_policy,
    _fits_exact_sweep,
    _forward_schedule,
    _full_rotation_sweeps,
    _independent_sweep_order,
    _inspect_forward_gates,
    _rank_boundary_gate_batches,
    _rank_local_one_site_batches,
    _rank_local_two_site_batches,
    _same_host_pipeline_boundary_gate_batches,
    _shared_sweep_plan,
)
from .state import (
    MPSPartition,
    RankOwnedMPSState,
    _zero_product_sites,
    initial_mps_ownership,
)

_prepare_compiled_layer = prepare_compiled_mps_layer


_Migration = tuple[int, tuple[tuple[int, ...], ...]]
_Plan = tuple[Mapping[int, int], _Migration | None, tuple[_MigrationBatch, ...]]
_PlanKey = tuple[int, int, int, int, float, int | None, tuple[tuple[int, int], ...]]
_ROTATION_PLANS: OrderedDict[_PlanKey, _Plan] = OrderedDict()
_PLAN_LOCK = threading.Lock()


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
        # At zero cutoff only the ordered cuts and cap affect this plan.
        # Plain integers keep device storage and autograd graphs out of the plan.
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


def execute_torch_distributed_mps_forward(
    circuit_or_ir: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    rebalance_threshold: float = 1.5,
    canonical_center: int | None = None,
    canonical_truncation: bool = False,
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
    """Execute adjacent-gate IR while retaining only rank-owned MPS sites.

    With canonical_truncation, align the environments before capped SVDs.
    This changes the approximation and is restricted to ordered inference.
    All ranks must use the same options.
    """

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
        rotation_bonds, names, two_site_count = _inspect_forward_gates(
            ir.instructions,
            plan_rebalances=plan_rebalances,
            compile_site_kernels=compile_site_kernels,
        )
        ownership = initial_mps_ownership(ir.n_wires, world_size)
        if rotation_bonds is not None and any(
            matrices.gate_entry(name) is not getattr(matrices, name + "_mat")
            for name in names
        ):
            rotation_bonds = None
        if canonical_truncation:
            _validate_canonical_inference(
                ir.instructions,
                max_bond,
                rotation_bonds,
                truncation_gradient_policy,
                compile_site_kernels,
                p2p_transport,
            )
        # Changing gauge before a projection can change its retained subspace.
        exact_plan = max_bond is None or (
            type(max_bond) is int
            and max_bond > 0
            and rotation_bonds is not None
            and bool(rotation_bonds)
            and _fits_exact_sweep(rotation_bonds, ir.n_wires, max_bond)
        )
        instruction_schedule = _forward_schedule(
            ir.instructions, ownership, compile_site_kernels, rebalance_threshold
        )
        product_splits: Mapping[int, int] = {}
        planned_rebalance = None
        migration_batches: tuple[_MigrationBatch, ...] = ()
        automatic = (
            canonical_truncation
            and not exact_plan
            and bsz == 1
            and rebalance_threshold == 1.5
            and (
                factorization_workspace_policy is None
                or factorization_workspace_policy.memory_budget_bytes is None
            )
        )
        full_sweeps = automatic and _full_rotation_sweeps(rotation_bonds, ir.n_wires)
        default_policy = (
            global_error_budget is None and factorization_workspace_policy is None
        )
        use_defaults = automatic and default_policy
        brickwork = use_defaults and _brickwork_sweeps(rotation_bonds, ir.n_wires)
        default_capped = (
            not exact_plan
            and rebalance_threshold == 1.5
            and default_policy
            and backend in ("nccl", "gloo")
        )
        batch_layers = share_splits = False
        if default_capped and canonical_truncation:
            batch_layers, share_splits = _shared_sweep_plan(
                rotation_bonds, ir.n_wires, world_size, bsz, max_bond
            )
        ordered_sweep = full_sweeps or brickwork
        shard_order = (
            _independent_sweep_order(rotation_bonds, ownership, max_bond)
            if automatic and not ordered_sweep and global_error_budget is None
            else None
        )
        square_gauges = sectors = False
        if full_sweeps and default_policy:
            square_gauges, sectors = _center_projection_policy(
                rotation_bonds, ownership, max_bond, names, backend
            )
        small_sweep = full_sweeps and max_bond is not None and max_bond <= 32
        stationary = sectors or brickwork or small_sweep or batch_layers
        if plan_rebalances and not stationary and not shard_order:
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
            if full_sweeps and planned_rebalance is not None:
                # Sector sweeps keep the balanced cut. Other plans may move it.
                square_gauges = False
                ownership = planned_rebalance[1]
                planned_rebalance = None
                stationary = True
        if stationary and max_bond is not None:
            ownership = _balance_sweep_storage(ownership, max_bond)
        local_tensors = _zero_product_sites(
            ownership[rank], bsz, resolved_dtype, resolved_device
        )
        local_projection = (
            default_capped
            and not canonical_truncation
            and rotation_bonds is not None
            and bsz == 1
            and not torch.is_grad_enabled()
            and truncation_gradient_policy == "unsupported"
        )
        paired_eigh = False
        if factorization_workspace_policy is None:
            driver, paired_eigh = _forward_svd_policy(
                resolved_device,
                dtype=resolved_dtype,
                batch_size=bsz,
                max_bond=max_bond,
                cutoff=cutoff,
                global_error_budget=global_error_budget,
                canonical_sweeps=ordered_sweep or share_splits or batch_layers,
                parity_sectors=sectors,
                dense_center=square_gauges and not sectors,
                sweep_layout=(backend, world_size, ir.n_wires),
                truncation_gradient_policy=truncation_gradient_policy,
            )
            factorization_workspace_policy = FactorizationWorkspacePolicy(
                svd_driver=driver
            )
        allow_batches = (
            not compile_site_kernels
            and rebalance_threshold == float("inf")
            and factorization_workspace_policy.memory_budget_bytes is None
        )
        batch_args = ir.instructions, ownership, instruction_schedule, rank
        local_two_site_batches = (
            _rank_local_two_site_batches(*batch_args) if allow_batches else {}
        )
        local_one_site_batches = (
            _rank_local_one_site_batches(*batch_args) if allow_batches else {}
        )
        batched_one_site_members = {
            member for group in local_one_site_batches.values() for member in group[1:]
        }
        batched_two_site_members = {
            member for group in local_two_site_batches.values() for member in group[1:]
        }
        boundary_gate_batches: dict[int, tuple[int, ...]] = {}
        if allow_batches:
            can_pipeline = partial(
                _can_pipeline_boundary_batches,
                p2p_transport,
                batch_size=bsz,
                max_bond=max_bond,
                element_size=resolved_dtype.itemsize,
                world_size=world_size,
                rank=rank,
                local_world_size=local_world_size,
            )
            if can_pipeline(include_cross_host=True):
                boundary_gate_batches = _rank_boundary_gate_batches(
                    ir.instructions, ownership, instruction_schedule
                )
            elif can_pipeline():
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
                paired_eigh=paired_eigh,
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
        early: dict[int, Mapping[str, Any]] = {}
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
                rank,
                p2p_transport.process_group,
                ir.n_wires,
                bsz,
                max_bond,
                share_splits=share_splits,
            )
            if world_size > 1
            and plan_rebalances
            and not exact_plan
            and type(max_bond) is int
            and max_bond > 0
            and type(p2p_transport) is TorchDistributedMPSTensorTransport
            else None
        )
        pair_rotations: dict[int, torch.Tensor] = {}
        sweep = None
        if canonical_truncation and not exact_plan:
            assert max_bond is not None
            assert type(p2p_transport) is TorchDistributedMPSTensorTransport
            transfer = _SquareTransferTransport(rank, p2p_transport.process_group)
            sweep = _TruncationSweep(ir.n_wires, max_bond, transfer)
            sweep.square_gauges = square_gauges or brickwork
            sweep.bidirectional = ordered_sweep and default_policy
            if sectors:
                assert capped_transport is not None
                capped_transport.parity_order = parity_order(
                    2 * max_bond, resolved_device
                )
            if factorization_workspace_policy.memory_budget_bytes is None:
                assert rotation_bonds is not None
                product_splits = sweep.product_prefix(
                    rotation_bonds, compact=brickwork or batch_layers
                )
                if bsz == 1 and planned_rebalance is None:
                    pair_rotations = pack_owned_pair_rotations(
                        ir.instructions,
                        [
                            i
                            for i, left in rotation_bonds
                            if owner_by_wire[left] == rank and i not in product_splits
                        ],
                        next(iter(state.local_tensors.values())),
                    )
        used_pair_rotations = bool(pair_rotations)
        capped_counts = (
            [0] * world_size
            if capped_transport is not None and 0 < two_site_count <= 8192 // 6
            else None
        )
        # Joining components may need alignment before the next receive.
        prefetch_transport = (
            capped_transport
            if capped_transport is not None
            and not shard_order
            and (backend, resolved_device.type) in {("nccl", "cuda"), ("gloo", "cpu")}
            and factorization_workspace_policy.memory_budget_bytes is None
            and bsz * capped_transport.cap**2 * 2 * resolved_dtype.itemsize
            <= 8 * 1024 * 1024
            else None
        )
        two_site_gate_index = 0
        # Local rotation runs never cross migration checkpoints.
        pack_rotations = (
            plan_rebalances
            and factorization_workspace_policy.memory_budget_bytes is None
        )
        rotation_limit = min(
            8 * 1024 * 1024, site_kernel_cache_policy().max_accounted_input_bytes
        )
        rotation_dims = None
        if local_projection and capped_transport is not None and backend == "gloo":
            rotation_dims = capped_transport.dimensions
        advance_args = early, sweep, product_splits, pair_rotations
        advance_layers = (
            (local_projection or brickwork)
            and ir.n_wires >= 8 * world_size
            and capped_transport is not None
        )
        advance_from = planned_rebalance[0] if planned_rebalance else 0
        pipeline = full_sweeps or (brickwork and advance_layers and backend == "nccl")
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
                        dimensions=rotation_dims,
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
            product = instruction_index in product_splits
            tail = None
            if sweep is not None and len(wires) == 2:
                if pipeline and not product and sweep.cap >= 64 and rank in owners:
                    tail = _projected_layer_work(
                        state,
                        ir.instructions,
                        instruction_index,
                        *advance_args,
                        adjacent=_advance_sweep_tail if full_sweeps else None,
                    )
                if shard_order:
                    sweep.select_block(shard_order, two_site_gate_index, state)
                sweep.prepare(state, min(wires), product, local_exact=ordered_sweep)
            if capped_transport is not None and len(wires) == 2:
                left_site = min(wires)
                if capped_counts is not None and not product:
                    capped_counts[owner_by_wire[left_site]] += 1
                capped_transport.advance(
                    left_site, boundary=len(owners) == 2, product=product
                )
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
            elif product:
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
                    if instruction_index in early:
                        split_info = early.pop(instruction_index)
                        updated_left = state.local_tensors[left_wire]
                        updated_right = state.local_tensors[left_wire + 1]
                    elif instruction_index in precomputed:
                        cached_output = precomputed.pop(instruction_index)
                        if len(cached_output) != 3:
                            raise MPSForwardLifetimeError(
                                "two-site compiled MPS instruction requires two cached "
                                "tensors and split metadata"
                            )
                        updated_left, updated_right, split_info = cached_output
                    else:
                        overlap = _prefetch_context(
                            prefetch_transport,
                            state,
                            sweep,
                            instruction_index,
                            ir.instructions,
                            product_splits,
                            planned_rebalance,
                            two_site_gate_index,
                            left_wire,
                        )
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
                                matrix=pair_rotations.pop(instruction_index, None),
                                identity=sweep is not None and sweep.identity,
                                weights_left=sweep is not None and sweep.weights_left,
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
                if tail is not None and rank == owner_by_wire[min(wires)]:
                    tail()
                    tail = None
                elif (
                    advance_layers
                    and tail is None
                    and rank in owners
                    and two_site_gate_index >= advance_from
                ):
                    _advance_disjoint_layer(
                        state, ir.instructions, instruction_index, *advance_args
                    )
                matrix = pair_rotations.pop(instruction_index, None)
                if matrix is None and (
                    capped_transport is None
                    or rank == owner_by_wire[min(wires)]
                    or capped_transport.shared_projection
                ):
                    matrix = instruction_matrix_for_mps(
                        instruction,
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                    )
                event_messages, event_bytes, record = apply_rank_boundary_gate(
                    state,
                    instruction,
                    matrix,
                    transport=capped_transport or p2p_transport,
                    identity=sweep is not None and sweep.identity,
                    weights_left=sweep is not None and sweep.weights_left,
                    right_work=tail,
                )
                del matrix
                boundary_count += 1
                messages += event_messages
                byte_count += event_bytes
                if record is not None:
                    local_truncation_records.append(record)
            if len(wires) == 2:
                if product_splits and not product:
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
        if sweep is not None and (not shard_order or len(shard_order) < two_site_count):
            options["truncation_sweep"] = sweep
        if independent:
            options["independent_components"] = True
        if report is not None:
            options["report"] = report
        # Each exact or capped update preserves D <= 2*min(L,R) and
        # never shrinks D. QR transfers therefore stay square after moves.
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
        if shard_order:
            scale_independent_records(gathered_records, shard_order)
        truncation_records = tuple(
            record for rank_records in gathered_records for record in rank_records
        )
        _validate_forward_errors(
            truncation_records,
            global_error_budget,
            error_budget_policy,
            truncation_gradient_policy,
        )
        policy = instruction_schedule.policy
        if shard_order:
            policy = "independent_canonical_sweeps"
        elif stationary:
            policy = "stationary_canonical_sweeps"
        return TorchDistributedMPSForwardResult(
            shard_state=state,
            canonical_truncation=canonical_truncation,
            alignment_steps=sweep.steps if sweep else 0,
            alignment_messages=sweep.messages if sweep else 0,
            alignment_bytes=sweep.bytes if sweep else 0,
            local_gate_count=local_count,
            boundary_gate_count=boundary_count,
            parity_boundary_splits=(
                capped_transport.parity_count if capped_transport else 0
            ),
            shared_boundary_splits=(
                capped_transport.shared_count if capped_transport else 0
            ),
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
                "bounded_pair_rotations"
                if used_pair_rotations
                else (
                    "per_instruction_last_use"
                    if not packed_rotations
                    else "bounded_local_rotation_columns"
                )
            ),
            point_to_point_transport=p2p_transport.communication_primitive,
            instruction_schedule_policy=policy,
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


def gather_mps_for_validation(
    result: TorchDistributedMPSForwardResult, *, destination_rank: int = 0
) -> MPSState | None:
    """Collect the MPS on one destination for validation only."""
    from .gather import _gather_for_validation

    return _gather_for_validation(result, destination_rank=destination_rank)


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
