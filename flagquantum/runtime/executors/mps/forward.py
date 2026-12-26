"""PyTorch-native rank-owned MPS forward executor."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import _resolve_process_group

from ....simulation.mps.compiled_layers import (
    apply_compiled_mps_two_site_bucket,
    apply_mps_one_site_bucket,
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
from ....simulation.mps.training_policy import mps_svd_driver
from .canonicalization import canonicalize_rank_owned_mps
from .compiled_layers import (
    _PreparedMPSOutput,
    device_memory_metadata,
    prepare_compiled_mps_layer,
    require_layer_cache_drained,
)
from .distribution import (
    _plan_mps_rebalance,
    apply_rank_boundary_gate,
    apply_rank_boundary_gate_batch,
    global_mps_bond_dimensions,
    migrate_mps_partitions,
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
)
from .records import TorchDistributedMPSForwardResult
from .scheduling import (
    MPSForwardInstructionSchedule,
    plan_mps_forward_schedule,
)
from .state import (
    MPSPartition,
    RankOwnedMPSState,
    _owner,
    initial_mps_ownership,
)

_prepare_compiled_layer = prepare_compiled_mps_layer


def _rank_local_one_site_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
    rank: int,
) -> dict[int, tuple[int, ...]]:
    """Pack disjoint, same-wave, same-rank one-site gates into batches.

    Metadata-bearing operations and channels are execution barriers. Within a
    barrier-delimited dependency-wave segment, greedy qubit-disjoint packing
    keeps every site's gate order intact while exposing independent sites to
    one batched contraction.
    """

    if len(schedule.instruction_waves) != len(instructions):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    by_segment_wave: dict[tuple[int, int], list[int]] = {}
    segment = 0
    for index in schedule.instruction_order:
        instruction = instructions[index]
        if instruction.metadata:
            # Channels and metadata-bearing custom operations keep their
            # scheduling role and are never reordered across by this packing.
            segment += 1
            continue
        wires = tuple(int(wire) for wire in instruction.wires)
        if len(wires) != 1 or owner_by_wire.get(wires[0]) != rank:
            continue
        wave = int(schedule.instruction_waves[index])
        by_segment_wave.setdefault((segment, wave), []).append(index)

    batches: dict[int, tuple[int, ...]] = {}
    for key in sorted(by_segment_wave):
        packed: list[list[int]] = []
        used_wires: list[set[int]] = []
        for index in by_segment_wave[key]:
            wire_set = {int(instructions[index].wires[0])}
            for position, occupied in enumerate(used_wires):
                if occupied.isdisjoint(wire_set):
                    packed[position].append(index)
                    occupied.update(wire_set)
                    break
            else:
                packed.append([index])
                used_wires.append(wire_set)
        for group in packed:
            if len(group) > 1:
                batches[group[0]] = tuple(group)
    return batches


def _rank_local_two_site_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
    rank: int,
) -> dict[int, tuple[int, ...]]:
    """Pack disjoint, same-wave, same-rank adjacent gates into batches."""

    if len(schedule.instruction_waves) != len(instructions):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    by_wave: dict[int, list[int]] = {}
    for index in schedule.instruction_order:
        instruction = instructions[index]
        wires = tuple(int(wire) for wire in instruction.wires)
        if (
            len(wires) != 2
            or wires[0] + 1 != wires[1]
            or instruction.metadata.get("is_channel")
            or owner_by_wire.get(wires[0]) != rank
            or owner_by_wire.get(wires[1]) != rank
        ):
            continue
        by_wave.setdefault(schedule.instruction_waves[index], []).append(index)

    batches: dict[int, tuple[int, ...]] = {}
    for wave in sorted(by_wave):
        packed: list[list[int]] = []
        used_wires: list[set[int]] = []
        for index in by_wave[wave]:
            wire_set = {int(wire) for wire in instructions[index].wires}
            for position, occupied in enumerate(used_wires):
                if occupied.isdisjoint(wire_set):
                    packed[position].append(index)
                    occupied.update(wire_set)
                    break
            else:
                packed.append([index])
                used_wires.append(wire_set)
        for group in packed:
            if len(group) > 1:
                batches[group[0]] = tuple(group)
    return batches


def _rank_boundary_gate_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
) -> dict[int, tuple[int, ...]]:
    """Pack consecutive, same-wave boundaries on disjoint sites.

    Unlike the scheduler's matching rounds, a batch may reuse a rank on
    different sites. That lets an interior rank exchange both boundaries of
    its block in one pipelined phase while keeping every factorization on a
    disjoint tensor pair. Any non-boundary instruction, dependency-wave
    boundary, overlapping site, or repeated directed rank pair flushes the
    current batch, so overlapping factorization order is never changed.
    """

    if len(schedule.instruction_waves) != len(instructions):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    batches: dict[int, tuple[int, ...]] = {}
    group: list[int] = []
    used_wires: set[int] = set()
    used_pairs: set[tuple[int, int]] = set()
    group_wave: int | None = None

    def flush() -> None:
        nonlocal group_wave
        if len(group) > 1:
            batches[group[0]] = tuple(group)
        group.clear()
        used_wires.clear()
        used_pairs.clear()
        group_wave = None

    for index in schedule.instruction_order:
        instruction = instructions[index]
        wires = tuple(int(wire) for wire in instruction.wires)
        left_wire, right_wire = sorted(wires) if len(wires) == 2 else (None, None)
        left_rank = owner_by_wire.get(left_wire) if left_wire is not None else None
        right_rank = owner_by_wire.get(right_wire) if right_wire is not None else None
        eligible = (
            len(wires) == 2
            and left_wire is not None
            and right_wire is not None
            and left_wire + 1 == right_wire
            and not instruction.metadata.get("is_channel")
            and left_rank is not None
            and right_rank is not None
            and left_rank != right_rank
        )
        if not eligible:
            flush()
            continue
        assert (
            left_wire is not None
            and right_wire is not None
            and left_rank is not None
            and right_rank is not None
        )
        wave = int(schedule.instruction_waves[index])
        wire_set: set[int] = {left_wire, right_wire}
        pair = (left_rank, right_rank)
        if group_wave is not None and (
            wave != group_wave
            or not used_wires.isdisjoint(wire_set)
            or pair in used_pairs
        ):
            flush()
        group_wave = wave
        group.append(index)
        used_wires.update(wire_set)
        used_pairs.add(pair)
    flush()
    return batches


def _can_pipeline_boundary_batches(
    transport: object,
    *,
    batch_size: int,
    max_bond: int | None,
    element_size: int,
    world_size: int,
    rank: int,
    local_world_size: int | None = None,
    include_cross_host: bool = False,
) -> bool:
    """Check the global tensor bound against every transport route."""

    resolved_local_world_size = (
        world_size if local_world_size is None else local_world_size
    )
    if (
        not bool(
            getattr(
                transport,
                "supports_pipelined_boundary_batches",
                False,
            )
        )
        or isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
        or isinstance(max_bond, bool)
        or not isinstance(max_bond, int)
        or max_bond <= 0
        or isinstance(element_size, bool)
        or not isinstance(element_size, int)
        or element_size <= 0
        or isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size <= 1
        or isinstance(resolved_local_world_size, bool)
        or not isinstance(resolved_local_world_size, int)
        or resolved_local_world_size <= 0
        or resolved_local_world_size > world_size
        or world_size % resolved_local_world_size != 0
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < world_size
    ):
        return False
    tensor_bytes = batch_size * 2 * max_bond * max_bond * element_size
    eligibility = getattr(
        transport,
        "can_pipeline_boundary_batch",
        None,
    )
    if not callable(eligibility):
        return False
    try:
        if include_cross_host:
            return bool(
                eligibility(
                    tensor_bytes=tensor_bytes,
                    world_size=world_size,
                    rank=rank,
                    local_world_size=resolved_local_world_size,
                    include_cross_host=True,
                )
            )
        return bool(
            eligibility(
                tensor_bytes=tensor_bytes,
                world_size=world_size,
                rank=rank,
                local_world_size=resolved_local_world_size,
            )
        )
    except TypeError:
        return False


def _same_host_pipeline_boundary_gate_batches(
    instructions: tuple[Any, ...],
    ownership: tuple[tuple[int, ...], ...],
    schedule: MPSForwardInstructionSchedule,
    *,
    local_world_size: int,
) -> dict[int, tuple[int, ...]]:
    """Drop cross-host gates from otherwise pipeline-eligible boundary groups.

    Boundary batches contain pairwise-disjoint gates from one dependency
    wave. Splitting a group preserves both properties. Same-host members keep
    their nonblocking CUDA IPC pipeline while a cross-host member remains on
    the explicit blocking distributed fallback. Every rank uses the same
    contiguous local-rank partition and therefore makes the same split.
    """

    if (
        isinstance(local_world_size, bool)
        or not isinstance(local_world_size, int)
        or local_world_size <= 0
    ):
        return {}
    owner_by_wire = {
        int(wire): owner
        for owner, owned_wires in enumerate(ownership)
        for wire in owned_wires
    }
    eligible: dict[int, tuple[int, ...]] = {}
    for group in _rank_boundary_gate_batches(
        instructions,
        ownership,
        schedule,
    ).values():
        same_host: list[int] = []
        for member in group:
            wires = tuple(int(wire) for wire in instructions[member].wires)
            left_rank = owner_by_wire[wires[0]]
            right_rank = owner_by_wire[wires[1]]
            if left_rank // local_world_size == right_rank // local_world_size:
                same_host.append(member)
        if len(same_host) > 1:
            eligible[same_host[0]] = tuple(same_host)
    return eligible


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
        plan_rebalances = cutoff == 0 and rebalance_threshold != float("inf")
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
        planned_rebalance = None
        if plan_rebalances:
            planned_rebalance = _plan_mps_rebalance(
                ir.instructions,
                n_qubits=ir.n_wires,
                world_size=world_size,
                batch_size=bsz,
                element_size=torch.empty((), dtype=resolved_dtype).element_size(),
                max_bond=max_bond,
                cutoff=cutoff,
                threshold=rebalance_threshold,
            )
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
        factorization_workspace_policy = factorization_workspace_policy or (
            FactorizationWorkspacePolicy(svd_driver=mps_svd_driver(resolved_device))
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
        history = [ownership]
        precomputed: dict[int, _PreparedMPSOutput] = {}
        prepared: set[int] = set()
        layer_ends: dict[int, tuple[int, int, str, int]] = {}
        layer_lifecycle_records: list[dict[str, Any]] = []
        factorization_records: list[dict[str, Any]] = []
        layer_sequence = 0
        outputs: tuple[torch.Tensor, ...]
        split_info: Mapping[str, Any] | None
        two_site_gate_index = 0
        for instruction_index in instruction_schedule.instruction_order:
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
                matrix = instruction_matrix_for_mps(
                    instruction,
                    bsz=bsz,
                    device=resolved_device,
                    dtype=resolved_dtype,
                )
                event_messages, event_bytes, record = apply_rank_boundary_gate(
                    state, instruction, matrix, transport=p2p_transport
                )
                del matrix
                boundary_count += 1
                messages += event_messages
                byte_count += event_bytes
                if record is not None:
                    local_truncation_records.append(record)
            if len(wires) == 2:
                two_site_gate_index += 1
                if plan_rebalances:
                    if (
                        planned_rebalance is not None
                        and two_site_gate_index == planned_rebalance[0]
                        and state.ownership != planned_rebalance[1]
                    ):
                        event_messages, event_bytes = migrate_mps_partitions(
                            state,
                            planned_rebalance[1],
                            transport=p2p_transport,
                        )
                        rebalance_messages += event_messages
                        rebalance_bytes += event_bytes
                        rebalances += 1
                        history.append(state.ownership)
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
        canonicalization = canonicalize_rank_owned_mps(
            state, center=canonical_center, transport=p2p_transport
        )
        bond_dimensions = global_mps_bond_dimensions(state)
        gathered_records = (
            all_gather_json(local_truncation_records)
            if group is None
            else all_gather_json(local_truncation_records, process_group=group)
        )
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
        # The footprint is a host-known integer, so it is scaled onto the device
        # rather than written into a device vector element by element: writing it
        # would lift one fresh device scalar inside the region the caller may be
        # timing, and the exchange below is the only interchange this accounting
        # needs. The gathered vector is read back once, not once per rank.
        footprint = sum(
            tensor_nbytes(tensor) for tensor in state.local_tensors.values()
        )
        local_bytes = (
            torch.ones((), dtype=torch.int64, device=resolved_device) * footprint
        )
        gathered_bytes = [torch.zeros_like(local_bytes) for _ in range(world_size)]
        if group is None:
            dist.all_gather(gathered_bytes, local_bytes)
        else:
            dist.all_gather(gathered_bytes, local_bytes, group=group)
        rank_tensor_bytes = tuple(
            int(value) for value in torch.stack(gathered_bytes).tolist()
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
            gate_matrix_materialization="per_instruction_last_use",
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
