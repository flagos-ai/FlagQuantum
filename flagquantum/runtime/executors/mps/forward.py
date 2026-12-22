"""PyTorch-native rank-owned MPS forward executor."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement

from ....simulation.kernels.dispatch import _opt_in_environment_flag
from ....simulation.mps.controlled import (
    controlled_fits,
    expand_controlled_site,
    routed_cycle_window,
    structural_rank_enabled,
)
from ....simulation.mps.expansion_graph import ExpansionGraph
from ....simulation.mps.forward_plan import cap_may_bind
from ....simulation.mps.models import MPSConfig
from ....simulation.mps.rank_local import (
    apply_rank_local_mps_instruction as _apply_rank_local_instruction,
)
from ....simulation.mps.rank_local import (
    instruction_matrix_for_mps,
    tensor_nbytes,
)
from ....simulation.mps.state import MPSState, _balanced_forward
from ....simulation.mps.wide_projection import (
    allow_shard_projection,
    half_shard_projection,
    limit_shard_projection,
)
from .canonicalization import canonicalize_rank_owned_mps
from .compiled_layers import (
    _PreparedMPSOutput,
    device_memory_metadata,
    prepare_compiled_mps_layer,
    require_layer_cache_drained,
)
from .distribution import (
    apply_rank_boundary_gate,
    rebalance_mps_if_needed,
)
from .errors import (
    MPSForwardLifetimeError,
    MPSFullMaterializationError,
    NonlocalMPSCompilationError,
)
from .exchange import plan_exchange
from .factorization import (
    FactorizationWorkspacePolicy,
    MemoryProvider,
    cuda_factorization_memory_snapshot,
)
from .forward_pairs import (
    boundary_bucket,
    independent_pair_work,
    prepare_expansion_sites,
    prepare_local_buckets,
)
from .metadata_transport import _gather_forward_report, all_gather_json
from .records import TorchDistributedMPSForwardResult
from .schedule import _SCHEDULE, _Schedule, _schedule_key
from .state import (
    MPSPartition,
    RankOwnedMPSState,
    _owner,
    initial_mps_ownership,
    validate_mps_ownership,
)

_prepare_compiled_layer = prepare_compiled_mps_layer


def _restore_boundary_records(
    left: list[dict[str, Any]], right: list[dict[str, Any]], cut: int
) -> None:
    """Undo the solver relocation in the already gathered error-budget records."""
    slots = [i for i, r in enumerate(left) if not r]
    remote = [r for r in right if r["bond"] == cut - 1]
    if len(slots) != len(remote):
        raise MPSForwardLifetimeError("Inconsistent right boundary split records")
    for i, record in zip(slots, remote, strict=True):
        left[i] = record
    right[:] = [r for r in right if r["bond"] != cut - 1]


def execute_torch_distributed_mps_forward(
    circuit_or_ir: Any,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    rebalance_threshold: float = 1.5,
    site_ownership: Sequence[Sequence[int]] | None = None,
    canonical_center: int | None = None,
    inward_canonicalization: bool = False,
    global_error_budget: float | None = None,
    error_budget_policy: str = "enforce",
    truncation_gradient_policy: str = "unsupported",
    compile_site_kernels: bool = False,
    overlap_boundary_work: bool = False,
    wire_lookahead: bool | None = None,
    solve_last_on_right: bool = False,
    controlled_expansion: bool = False,
    phase_observer: Callable[[str], None] | None = None,
    layer_lifecycle_callback: Callable[[dict[str, Any]], None] | None = None,
    factorization_workspace_policy: FactorizationWorkspacePolicy | None = None,
    factorization_memory_provider: MemoryProvider = cuda_factorization_memory_snapshot,
) -> TorchDistributedMPSForwardResult:
    """Execute adjacent-gate IR while retaining only rank-owned MPS sites.

    Set controlled_expansion consistently on all ranks to permit an exact
    factorized CX/CZ/RZZ update for fixed, capped, no-gradient programs. Other
    circuits retain the original split policy for the entire execution.
    Set FQ_MPS_PLANNED_EXCHANGE consistently across all ranks to omit shape
    descriptors for fixed, eager, zero-cutoff forward. With that mode,
    solve_last_on_right moves the final cut solve to the last rank.
    """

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
    if inward_canonicalization and (
        torch.is_grad_enabled() or truncation_gradient_policy != "unsupported"
    ):
        raise ValueError(
            "Inward canonicalization requires no-gradient forward execution"
        )
    if overlap_boundary_work and (
        compile_site_kernels
        or torch.is_grad_enabled()
        or rebalance_threshold != float("inf")
        or truncation_gradient_policy != "unsupported"
    ):
        raise ValueError(
            "Pair overlap requires eager no-grad forward with fixed ownership"
        )
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    backend = str(dist.get_backend())
    local_world_size = _placement.resolve_local_world_size(world_size)
    resolved_device = torch.device(device or "cpu")
    resolved_dtype = dtype or getattr(torch, ir.dtype)
    bsz = int(ir.metadata.get("batch_size", 1))
    ownership = (
        initial_mps_ownership(ir.n_wires, world_size)
        if site_ownership is None
        else validate_mps_ownership(site_ownership, ir.n_wires, world_size)
    )
    # In eager fixed-placement forward, validation can also select the local
    # instruction stream. Preserve global indices for lookahead and buckets.
    fixed_owners = (
        {wire: owner for owner, sites in enumerate(ownership) for wire in sites}
        if world_size > 1
        and not compile_site_kernels
        and not torch.is_grad_enabled()
        and rebalance_threshold == float("inf")
        and truncation_gradient_policy == "unsupported"
        else None
    )
    # Keep the rank-owned result contract, but no peer can consume a
    # descriptor, collective, or rebalance when all sites are on this rank.
    singleton = (
        world_size == 1
        and not compile_site_kernels
        and not torch.is_grad_enabled()
        and rebalance_threshold == float("inf")
        and truncation_gradient_policy == "unsupported"
        and cutoff == 0
        and _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
    )
    can_bucket = (
        not torch.is_grad_enabled()
        and bsz == 1
        and rebalance_threshold == float("inf")
        and resolved_dtype == torch.complex64
        and max_bond is not None
        and 1 <= max_bond <= 64
        and cutoff == 0
        and _opt_in_environment_flag("FQ_TRITON_MPS_SHARDED")
        and _opt_in_environment_flag("FQ_MPS_SHARD_BUCKETS")
    )
    # Check the actual operators before any cache lookup. A mutable gate
    # may no longer implement the same permutation or diagonal closure.
    cycle = range(0)
    if (
        _opt_in_environment_flag("FQ_MPS_CYCLE_RANK")
        and not torch.is_grad_enabled()
        and not compile_site_kernels
        and not can_bucket
        and bsz == 1
        and cutoff == 0
        and max_bond is not None
        and max_bond > 4
        and rebalance_threshold == float("inf")
    ):
        cycle = routed_cycle_window(tuple(ir.instructions), ir.n_wires)
    cache = _SCHEDULE.get()
    key = (
        _schedule_key(
            ir.instructions,
            ownership,
            rank,
            bsz,
            max_bond,
            controlled_expansion,
            canonical_center,
            inward_canonicalization,
            solve_last_on_right,
            cycle=cycle,
        )
        if cache is not None
        and (fixed_owners is not None or singleton)
        and cutoff == 0
        and _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
        else None
    )
    schedule = cache.lookup(key) if cache is not None else None
    local_indices: list[int] = []
    remote_boundaries = 0
    if schedule is not None:
        remote_boundaries = schedule.remote
        local_indices.extend(schedule.indices)
    else:
        for index, instruction in enumerate(ir.instructions):
            wires = instruction.wires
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
            if fixed_owners is not None:
                first = fixed_owners[wires[0]]
                last = fixed_owners[wires[-1]]
                if rank == first or rank == last:
                    local_indices.append(index)
                elif first != last:
                    remote_boundaries += 1
    # |0> is written as a device-side comparison rather than by assigning the
    # integer 1 into a slice: assigning a host scalar lifts one fresh device
    # scalar per owned site, which a profiler records as a host-to-device copy
    # per site in the measured region, while a comparison produces the same
    # amplitude on the device without staging anything through the host.
    zero_state = (torch.arange(2, device=resolved_device) == 0).to(resolved_dtype)
    # Clone the same product site once per wire. Each site needs independent
    # storage, including across batch rows and in rebalanced executions.
    template = zero_state.reshape(1, 1, 2, 1).expand(bsz, 1, 2, 1)
    local_tensors = {wire: template.clone() for wire in ownership[rank]}
    del template, zero_state
    limited = limit_shard_projection(ir.n_wires, max_bond)
    state = RankOwnedMPSState(
        n_qubits=ir.n_wires,
        bsz=bsz,
        rank=rank,
        world_size=world_size,
        config=MPSConfig(
            max_bond=max_bond,
            allow_wide_projection=limited
            or allow_shard_projection(ir.n_wires, max_bond),
            limit_shard_projection=limited,
            half_shard_projection=limited
            and half_shard_projection(ir.n_wires, max_bond),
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
    # Compiled layers and gradient replay retain their own split convention.
    # All owners must make the same decision before the first boundary gate.
    if schedule is not None:
        expand_controls = schedule.expand
        balanced = schedule.balanced
        state.structural_rank = schedule.structural
    else:
        expand_controls = (
            controlled_expansion
            and not compile_site_kernels
            and not torch.is_grad_enabled()
            and truncation_gradient_policy == "unsupported"
            and rebalance_threshold == float("inf")
            and cutoff == 0
            and max_bond is not None
            and controlled_fits(ir, max_bond)
        )
        balanced = (
            not expand_controls
            and not compile_site_kernels
            and truncation_gradient_policy == "unsupported"
            and _balanced_forward(state.config)
            and max_bond is not None
            and _balanced_forward(
                state.config, cap_may_bind(ir, (1,) * (ir.n_wires - 1), max_bond)
            )
        )
        state.structural_rank = (
            rebalance_threshold == float("inf")
            and balanced
            and structural_rank_enabled(ir)
        )
    if inward_canonicalization and canonical_center is None:
        canonical_center = state.n_qubits // 2
    right_cut = (
        ownership[-1][0]
        if solve_last_on_right and world_size > 1 and not expand_controls
        else None
    )
    batch_expansion = (
        expand_controls
        and (fixed_owners is not None or singleton)
        and _opt_in_environment_flag("FQ_MPS_EXPANSION_BUCKETS")
    )
    # Native controlled endpoints can be packed with ordinary tensor
    # operations on CPU. Keep graph replay and SVD buckets independent.
    pack_controls = batch_expansion and (
        can_bucket or (resolved_device.type == "cpu" and bsz == 1)
    )
    expansion_sites: dict[int, torch.Tensor] = {}
    buckets = can_bucket and (balanced or batch_expansion)
    combine_boundary = buckets and _opt_in_environment_flag("FQ_MPS_BOUNDARY_BUCKETS")
    if not balanced or state.structural_rank:
        cycle = range(0)
    exchange = None
    if schedule is not None:
        exchange = schedule.exchange
    elif (
        fixed_owners is not None
        and cutoff == 0
        and _opt_in_environment_flag("FQ_MPS_PLANNED_EXCHANGE")
    ):
        exchange = plan_exchange(
            ir.instructions,
            fixed_owners,
            rank,
            batch=bsz,
            cap=max_bond,
            structural=state.structural_rank,
            expand=expand_controls,
            center=state.n_qubits - 1 if canonical_center is None else canonical_center,
            inward=inward_canonicalization,
            refine=_opt_in_environment_flag("FQ_MPS_REFINE_PROJECTION"),
            right_solve_cut=right_cut,
            cycle=cycle,
        )
    if right_cut is not None and exchange is None:
        raise ValueError("Right boundary solve requires fixed planned forward exchange")
    if cache is not None and key is not None and schedule is None:
        cache.expansion = None
        cache.plan = _Schedule(
            tuple(local_indices),
            remote_boundaries,
            expand_controls,
            balanced,
            state.structural_rank,
            exchange,
        )
        cache.key = key
        cache.builds += 1
    factorization_workspace_policy = (
        factorization_workspace_policy or FactorizationWorkspacePolicy()
    )
    local_count = messages = byte_count = rebalances = 0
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
    wire_lookahead = (
        overlap_boundary_work
        and not buckets
        and exchange is not None
        and (
            _opt_in_environment_flag("FQ_MPS_WIRE_LOOKAHEAD")
            if wire_lookahead is None
            else wire_lookahead
        )
    )
    boundary_count = remote_boundaries
    bucket_end = -1
    indices = local_indices if fixed_owners is not None else range(len(ir.instructions))
    if phase_observer is not None:
        phase_observer("setup")
    refine_start = exchange.refine_start if exchange is not None else None
    replayed = False
    widths: dict[int, int] = {}
    if (
        buckets
        and batch_expansion
        and cache is not None
        and key is not None
        and _opt_in_environment_flag("FQ_MPS_EXPANSION_GRAPHS")
    ):
        if cache.expansion is None:
            cache.expansion = ExpansionGraph()
        replayed = cache.expansion.apply(
            [ir.instructions[i] for i in indices], state.local_tensors
        )
    for offset, instruction_index in enumerate(indices):
        if cycle:
            state.cycle_rank = instruction_index in cycle
        if refine_start is not None and instruction_index >= refine_start:
            state.config = replace(state.config, refine_projection=True)
            refine_start = None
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
        # Validation guarantees one or two wires. Preserve the first owner
        # for local work and avoid allocating a set per instruction.
        if singleton:
            owner = rank
            boundary = False
        elif fixed_owners is not None:
            owner = fixed_owners[wires[0]]
            boundary = len(wires) == 2 and owner != fixed_owners[wires[1]]
        else:
            owner = _owner(state.ownership, wires[0])
            boundary = len(wires) == 2 and owner != _owner(state.ownership, wires[1])
        if replayed and len(wires) == 1:
            local_count += 1
            continue
        if expand_controls and len(wires) == 2:
            left = min(wires)
            boundary_count += int(boundary)
            local_count += int(not boundary)
            if not replayed:
                diagonal = None
                if instruction.name == "rzz":
                    diagonal = instruction_matrix_for_mps(
                        instruction,
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                    ).diagonal(dim1=-2, dim2=-1)
                if (
                    pack_controls
                    and not expansion_sites
                    and instruction.name in ("cx", "cz")
                ):
                    expansion_sites = prepare_expansion_sites(
                        ir.instructions, indices, offset, state.local_tensors
                    )
                for wire in wires:
                    if wire in expansion_sites:
                        state.local_tensors[wire] = expansion_sites.pop(wire)
                    elif wire in state.local_tensors:
                        state.local_tensors[wire] = expand_controlled_site(
                            state.local_tensors[wire],
                            control=wire == wires[0],
                            left=wire == left,
                            gate=instruction.name,
                            diagonal=diagonal,
                        )
            # Report each gate exactly once, on the same owner as the SVD path.
            if left in state.local_tensors:
                if replayed:
                    width = widths[left] = 2 * widths.get(left, 1)
                else:
                    width = state.local_tensors[left].shape[-1]
                local_truncation_records.append(
                    dict(
                        method="controlled_expansion",
                        rank=width,
                        original_rank=width,
                        discarded_weight=0.0,
                        bond=left,
                        source="rank_boundary_gate" if boundary else "rank_local_gate",
                    )
                )
            continue
        if (
            buckets
            and owner == rank
            and not boundary
            and not precomputed
            and instruction_index > bucket_end
        ):
            bucket_end = prepare_local_buckets(
                ir.instructions, instruction_index, state, precomputed
            )
        if len(wires) == 1:
            if rank == owner:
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
                        shard_one_site=buckets,
                    )
                state.local_tensors[wires[0]] = outputs[0]
                local_count += 1
        elif not boundary:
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
                    outputs, split_info = _apply_rank_local_instruction(
                        instruction,
                        (
                            state.local_tensors[left],
                            state.local_tensors[left + 1],
                        ),
                        state.split_config(
                            state.local_tensors[left], state.local_tensors[left + 1]
                        ),
                        bsz=bsz,
                        device=resolved_device,
                        dtype=resolved_dtype,
                        balanced=balanced,
                    )
                    updated_left, updated_right = outputs
                    assert split_info is not None
                state.local_tensors[left] = updated_left
                state.local_tensors[left + 1] = updated_right
                local_truncation_records.append(
                    {**split_info, "bond": left, "source": "rank_local_gate"}
                )
                local_count += 1
        else:
            matrix = instruction_matrix_for_mps(
                instruction,
                bsz=bsz,
                device=resolved_device,
                dtype=resolved_dtype,
            )
            solve_right = right_cut is not None and max(wires) == right_cut
            event_messages, event_bytes, record = apply_rank_boundary_gate(
                state,
                instruction,
                matrix,
                balanced=balanced,
                solve_right=solve_right,
                shapes=exchange.gates[instruction_index]
                if exchange is not None
                else None,
                bucket=partial(
                    boundary_bucket,
                    ir.instructions,
                    instruction_index,
                    state,
                    precomputed,
                )
                if combine_boundary
                and (max if solve_right else min)(wires) in state.local_tensors
                else None,
                overlap_work=independent_pair_work(
                    ir.instructions,
                    instruction_index,
                    state,
                    precomputed,
                    balanced,
                    buckets=buckets,
                    solve_right=solve_right,
                    cycle=cycle,
                    wire_lookahead=wire_lookahead,
                    refine_start=refine_start,
                )
                if overlap_boundary_work
                else None,
            )
            del matrix
            boundary_count += 1
            messages += event_messages
            byte_count += event_bytes
            if record is not None:
                local_truncation_records.append(record)
            elif solve_right:
                # Reserve the original left-owner position in the rank-major report.
                local_truncation_records.append({})
        if len(wires) == 2 and fixed_owners is None and not singleton:
            rebalanced, event_messages, event_bytes = rebalance_mps_if_needed(
                state, rebalance_threshold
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
    state.cycle_rank = False
    if expansion_sites:
        raise MPSForwardLifetimeError("Unconsumed controlled expansion sites")
    if phase_observer is not None:
        phase_observer("gates")
    contiguous = (
        exchange is not None and backend == "nccl" and resolved_device.type == "cuda"
    )
    fused = exchange is not None and _opt_in_environment_flag("FQ_MPS_FUSED_REPORT")
    reports: tuple[Any, ...] | None = None

    def report_payload() -> tuple[Any, ...]:
        # Read widths only after the final QR sweep has updated the sites.
        owned = state.ownership[rank]
        widths = [
            int(state.local_tensors[wire].shape[3])
            for wire in owned
            if wire < state.n_qubits - 1
        ]
        footprint = sum(
            tensor_nbytes(tensor) for tensor in state.local_tensors.values()
        )
        return (widths, footprint, local_truncation_records)

    def gather_metrics(metrics: torch.Tensor) -> torch.Tensor:
        nonlocal reports
        # All ranks use the same estimate, including ranks with no records.
        capacity = min(32768, max(1024, 128 * (len(ir.instructions) // world_size + 1)))
        table, reports = _gather_forward_report(
            metrics, report_payload(), capacity=capacity, contiguous=contiguous
        )
        return table

    canonicalization = canonicalize_rank_owned_mps(
        state,
        center=canonical_center,
        inward=inward_canonicalization,
        plan=exchange,
        local_only=singleton,
        expanded_controls=expand_controls,
        gather_metrics=gather_metrics if fused else None,
        phase_observer=phase_observer,
    )
    if phase_observer is not None:
        phase_observer("canonical_metrics")
    state.structural_rank = False
    if reports is None:
        payload = report_payload()
        reports = (
            (payload,) if singleton else all_gather_json(payload, contiguous=contiguous)
        )
    bond_dimensions = tuple(width for dims, _, _ in reports for width in dims)
    rank_tensor_bytes = tuple(size for _, size, _ in reports)
    if right_cut is not None:
        _restore_boundary_records(reports[-2][2], reports[-1][2], right_cut)
    truncation_records = tuple(
        record for _, _, records in reports for record in records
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
