"""Deterministic explicit reverse mode for rank-owned distributed MPS."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import groupby
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import Instruction, ensure_circuit_ir
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import _resolve_process_group

from ....simulation import matrices
from ....simulation.mps.rank_local import tensor_nbytes
from ....simulation.mps.site_kernels import site_kernel_cache_policy
from .metadata_transport import _collective_device
from .records import (
    MPSReverseCheckpointPolicy,
    MPSReverseContractError,
    MPSReverseTape,
    MPSReverseTapeRecord,
    ReverseCheckpointBudget,
    TorchDistributedMPSGradientResult,
    _StaticTapeCache,
)
from .reverse_observables import (
    SiteShardedZZScanResult,
    _standard_identity,
    mps_expectation_and_adjoints,
    mps_heisenberg_energy_and_adjoints,
    parse_mps_heisenberg_terms,
    parse_mps_z_zz_terms,
)
from .reverse_planning import (
    _gradient_scatter_width,
    _local_gradient_buckets,
    build_mps_gradient_ownership,
    build_mps_parameter_layout,
    cached_mps_gradient_buckets,
    cached_mps_reverse_segments,
    plan_mps_canonicalization_bonds,
    validate_mps_svd_gaps,
)
from .reverse_replay import build_mps_reverse_backward
from .reverse_tape import ReverseTapeBuilder, _ReversePayload
from .reverse_transport import ReverseLayerHaloPrefetch, prefer_ordered_cuda_layers
from .reverse_z_observables import (
    mps_multi_observable_mse_and_adjoints,
    site_sharded_z_zz_objective_pipeline,
    site_sharded_z_zz_observations,
)
from .state import (
    RankOwnedMPSState,
    initialize_reverse_mps_state,
)

_LayerHaloPrefetch = ReverseLayerHaloPrefetch


def _has_repeated_cpu_sites(state: RankOwnedMPSState) -> bool:
    """Count only runs long enough to reuse the CPU matrix operands."""
    owned = state.ownership[state.rank]
    shared = 0
    sites = (state.local_tensors[q] for q in owned)
    for _, run in groupby(sites, key=id):
        first = next(run)
        count = 1 + sum(1 for _ in run)
        if count >= 8 and first.shape[1] == first.shape[3] and first.is_contiguous():
            shared += count
    return 4 * shared >= 3 * len(owned)


def _validate_reverse_request(
    *,
    instructions: Sequence[Instruction],
    gradient_policy: str,
    degeneracy_tolerance: float,
    initial_bond_dimension: int,
    initial_mps_tensors_provided: bool,
    initial_mps_left_canonical: bool,
    canonicalization_policy: str,
    compile_site_kernels: bool,
    gradient_owner_ranks: Sequence[int] | None,
    world_size: int,
    observable: Mapping[int, str] | None,
    observable_terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]] | None,
    hamiltonian_terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]] | None,
) -> None:
    if gradient_policy not in {"exact", "approximate"}:
        raise ValueError("gradient_policy must be exact or approximate")
    if degeneracy_tolerance < 0:
        raise ValueError("degeneracy_tolerance must be non-negative")
    if initial_bond_dimension < 1:
        raise ValueError("initial_bond_dimension must be positive")
    if canonicalization_policy not in {"none", "dirty", "full"}:
        raise ValueError("canonicalization_policy must be none, dirty or full")
    if initial_mps_left_canonical and not initial_mps_tensors_provided:
        raise MPSReverseContractError(
            "initial_mps_left_canonical requires initial_mps_tensors"
        )
    if gradient_owner_ranks is not None and any(
        int(owner) < 0 or int(owner) >= world_size for owner in gradient_owner_ranks
    ):
        raise ValueError("gradient owner rank is outside the process group")
    if compile_site_kernels and any(
        instruction.name in {"rxx", "ryy", "rzz"}
        and tuple(map(int, instruction.wires))
        != tuple(sorted(map(int, instruction.wires)))
        for instruction in instructions
    ):
        raise MPSReverseContractError(
            "compiled site-sharded two-site rotations require ascending adjacent wire order"
        )
    if (
        sum(
            item is not None
            for item in (observable, observable_terms, hamiltonian_terms)
        )
        > 1
    ):
        raise ValueError(
            "observable, observable_terms and hamiltonian_terms are mutually exclusive"
        )


def _evaluate_reverse_objective(
    state: RankOwnedMPSState,
    tape: MPSReverseTape,
    *,
    observable: Mapping[int, str] | None,
    observable_terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]] | None,
    hamiltonian_terms: Sequence[tuple[Mapping[int, str], torch.Tensor | float]] | None,
    compile_observables: bool,
    fields_only: bool,
    initial_zero_product: bool,
    shared_tape: bool,
    active_ranks: bytearray | None,
    batch_parts: int,
) -> tuple[torch.Tensor, dict[int, torch.Tensor], str]:
    if hamiltonian_terms is not None:
        coefficients = parse_mps_heisenberg_terms(state, hamiltonian_terms)
        if coefficients is None:
            raise MPSReverseContractError(
                "hamiltonian_terms currently supports Z fields and adjacent "
                "XX, YY, or ZZ couplings"
            )
        value, adjoints = mps_heisenberg_energy_and_adjoints(
            state,
            coefficients,
            fields_only=fields_only,
            adjoint_qubits={q for record in tape.records for q in record.wires},
            _shared_requests=shared_tape,
        )
        execution = (
            "z_field_two_channel_scan"
            if fields_only
            else "heisenberg_mpo_five_channel_scan"
        )
        return value, adjoints, execution
    if observable_terms is None:
        adjoint_wires = {wire for record in tape.records for wire in record.wires}
        value, adjoints = mps_expectation_and_adjoints(
            state,
            observable or {0: "z"},
            adjoint_qubits=tuple(adjoint_wires),
            # The tape includes canonicalization pairs as well as gates.
            # Only sites absent from every record retain their initial state.
            _untouched_zero=initial_zero_product,
            _shared_requests=shared_tape,
            _active_ranks=active_ranks,
            _batch_parts=batch_parts,
        )
        return value, adjoints, "single_observable_scan"
    fused = parse_mps_z_zz_terms(state, observable_terms) is not None
    value, adjoints = mps_multi_observable_mse_and_adjoints(
        state, observable_terms, compiled_observables=compile_observables
    )
    execution = "fused_z_zz_channel_scan" if fused else "single_observable_scan"
    return value, adjoints, execution


def _forward_checkpoint_bound(
    instructions: Sequence[Instruction],
    state: RankOwnedMPSState,
    initial_shapes: Mapping[int, tuple[int, int, int, int]],
    limit: int,
    *,
    save_factorizations: bool,
) -> int | None:
    """Bound local reservations without predicting the realized SVD ranks."""
    cap = state.config.max_bond
    if cap is not None and cap < 1:
        return None
    # Only touched sites need an updated bound. The original shapes can
    # exceed the cap until a split actually replaces their shared bond.
    shapes: dict[int, tuple[int, int, int, int]] = {}
    size = next(iter(state.local_tensors.values())).element_size()
    total = 0
    for instruction in instructions:
        sites = instruction.wires
        if len(sites) == 1:
            q = int(sites[0])
            if q in state.local_tensors:
                total += math.prod(shapes.get(q, initial_shapes[q])) * size
        elif len(sites) == 2 and sites[1] == sites[0] + 1:
            q = int(sites[0])
            left = shapes.get(q, initial_shapes[q])
            right = shapes.get(q + 1, initial_shapes[q + 1])
            batch, rows, cols = state.bsz, 2 * left[1], 2 * right[3]
            if q in state.local_tensors:
                total += size * (math.prod(left) + math.prod(right))
                if save_factorizations:
                    total += size * 4 * batch * rows * cols
            # The retained rank cannot exceed either matrix dimension or
            # the cap. A positive cutoff can only reduce it further.
            bond = min(rows, cols) if cap is None else min(rows, cols, cap)
            shapes[q] = (batch, left[1], 2, bond)
            shapes[q + 1] = (batch, bond, 2, right[3])
        else:
            return None
        if total > limit:
            return None
    return total


def _rotation_dirty_bonds(
    instructions: Sequence[Instruction],
    records: Sequence[MPSReverseTapeRecord],
    n_sites: int,
) -> set[int] | None:
    """Track sites whose left isometry is unproven after exact rotations.

    Two left isometries form an isometry from the right bond to the
    left and both physical legs. A unitary on the physical legs preserves
    it. When rows <= columns, the exact differentiable split is (I, pair),
    so the first site is an identity and the second is that same isometry.
    The final site need not be normalized for this argument.
    """
    uncertain: set[int] = set()
    for gate, record in zip(instructions, records, strict=True):
        if (
            gate.name not in {"rx", "ry", "rz", "rxx", "ryy", "rzz"}
            or gate.matrix is not None
            or matrices.gate_entry(gate.name)
            is not getattr(matrices, gate.name + "_mat")
        ):
            return None
        if record.kind == "one_site":
            continue
        left, right = record.wires
        if right != left + 1 or record.factorization_method != "qr":
            return None
        left_shape, right_shape = record.input_shapes
        if left_shape[1] <= right_shape[3]:
            if left in uncertain and right < n_sites - 1:
                uncertain.add(right)
            uncertain.discard(left)
        else:
            # The complementary (pair, I) split gives no such guarantee.
            uncertain.add(left)
            if right < n_sites - 1:
                uncertain.add(right)
    return uncertain


def execute_torch_distributed_mps_reverse(
    circuit_or_ir: Any,
    *,
    observable: Mapping[int, str] | None = None,
    observable_terms: (
        Sequence[tuple[Mapping[int, str], torch.Tensor | float]] | None
    ) = None,
    hamiltonian_terms: (
        Sequence[tuple[Mapping[int, str], torch.Tensor | float]] | None
    ) = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    max_bond: int | None = None,
    cutoff: float = 0.0,
    gradient_policy: str = "exact",
    gradient_tolerance: float = 0.0,
    checkpoint_policy: MPSReverseCheckpointPolicy | None = None,
    tape_identity_override: str | None = None,
    reverse_delay_seconds: float = 0.0,
    degeneracy_tolerance: float = 1e-7,
    initial_bond_dimension: int = 1,
    initial_mps_tensors: Mapping[int, torch.Tensor] | None = None,
    initial_mps_left_canonical: bool = False,
    site_ownership: Sequence[Sequence[int]] | None = None,
    compile_site_kernels: bool = False,
    prefetch_layer_halos: bool = True,
    compile_observables: bool = False,
    fuse_local_reverse: bool = True,
    gradient_owner_ranks: Sequence[int] | None = None,
    gradient_bucket_bytes: int = 25 * 1024 * 1024,
    canonicalization_policy: str = "dirty",
    svd_driver: str | None = "gesvd",
    process_group: Any | None = None,
    _tape_cache: _StaticTapeCache | None = None,
    _owner_local_gradients: bool = False,
) -> TorchDistributedMPSGradientResult:
    """Build an explicit rank-owned tape; call ``result.backward()`` on all ranks."""

    if not dist.is_initialized():
        raise RuntimeError("distributed MPS reverse requires torch.distributed")
    ir = ensure_circuit_ir(circuit_or_ir)
    group = _resolve_process_group(process_group)
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    _validate_reverse_request(
        instructions=ir.instructions,
        gradient_policy=gradient_policy,
        degeneracy_tolerance=degeneracy_tolerance,
        initial_bond_dimension=initial_bond_dimension,
        initial_mps_tensors_provided=initial_mps_tensors is not None,
        initial_mps_left_canonical=initial_mps_left_canonical,
        canonicalization_policy=canonicalization_policy,
        compile_site_kernels=compile_site_kernels,
        gradient_owner_ranks=gradient_owner_ranks,
        world_size=world,
        observable=observable,
        observable_terms=observable_terms,
        hamiltonian_terms=hamiltonian_terms,
    )
    policy = checkpoint_policy or MPSReverseCheckpointPolicy()
    save_exact_factorizations = (
        policy.save_two_site_factorizations or gradient_policy == "exact"
    )
    parameters, instruction_parameter_indices = build_mps_parameter_layout(ir)
    initialization = initialize_reverse_mps_state(
        ir,
        _share_readonly_runs=True,
        _initial_shapes=_tape_cache.initial_shapes if _tape_cache is not None else None,
        rank=rank,
        world_size=world,
        device=device,
        dtype=dtype,
        max_bond=max_bond,
        cutoff=cutoff,
        svd_driver=svd_driver,
        initial_bond_dimension=initial_bond_dimension,
        initial_mps_tensors=initial_mps_tensors,
        site_ownership=site_ownership,
        # The executor's own declared policy is the authorization: `exact`
        # refuses a gradient the split cannot supply, `approximate` authorizes
        # the frozen-subspace rule and reports it as approximate.
        truncated_gradient=(
            "refuse" if gradient_policy == "exact" else "projected_stop_subspace"
        ),
        process_group=group,
    )
    state = initialization.state
    local_tensors = state.local_tensors
    global_shapes = initialization.global_shapes
    bsz = initialization.batch_size
    resolved_device = initialization.device
    resolved_dtype = initialization.dtype
    # Plan from globally reconciled initial shapes before any gate updates.
    # Leave at least two samples per slice to retain batched matrix products.
    batch_parts = 1
    check_reuse = False
    if (
        world >= 4
        and bsz >= 4
        and resolved_device.type == "cpu"
        and initial_mps_tensors is not None
        and all(len(shard) >= 128 for shard in state.ownership)
    ):
        smallest_midpoint = min(
            global_shapes[shard[len(shard) // 2]][1] for shard in state.ownership
        )
        # More slices shorten the wait for a large first transfer. Equal
        # widths let successive messages reuse their shape descriptor.
        if smallest_midpoint >= 32 and bsz >= 16 and bsz % 8 == 0:
            batch_parts = 8
        elif smallest_midpoint >= 16:
            batch_parts = min(4, bsz // 2, world // 2)
            # For two ranks per half, require long shards and enough
            # samples to retain batched products on every slice.
            check_reuse = (
                world == 4
                and bsz >= 16
                and bsz % 8 == 0
                and all(len(shard) >= 256 for shard in state.ownership)
            )
    records: list[MPSReverseTapeRecord] = []
    payloads: dict[int, _ReversePayload] = {}
    checkpoint_budget = ReverseCheckpointBudget(policy, resolved_device)
    initial_mps_canonical = initial_mps_tensors is None or initial_mps_left_canonical
    dirty_bonds = set() if initial_mps_canonical else set(range(ir.n_wires - 1))

    precomputed_ry: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    precomputed_rxx: dict[
        int,
        tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Mapping[str, Any]
        ],
    ] = {}
    precomputed_factorizations: dict[
        int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ] = {}
    prefetched_rxx_indices: set[int] = set()
    prefetched_rxx_halos: dict[int, torch.Tensor] = {}
    reserved_ry: set[int] = set()
    reserved_rxx: set[int] = set()
    selected_factorizations: set[int] = set()

    builder = ReverseTapeBuilder(
        ir,
        rank=rank,
        state=state,
        local_tensors=local_tensors,
        global_shapes=global_shapes,
        bsz=bsz,
        resolved_device=resolved_device,
        resolved_dtype=resolved_dtype,
        checkpoint_budget=checkpoint_budget,
        save_exact_factorizations=save_exact_factorizations,
        compile_site_kernels=compile_site_kernels,
        prefetch_layer_halos=prefetch_layer_halos,
        max_bond=max_bond,
        cutoff=cutoff,
        instruction_parameter_indices=instruction_parameter_indices,
        records=records,
        payloads=payloads,
        dirty_bonds=dirty_bonds,
        reserved_ry=reserved_ry,
        reserved_rxx=reserved_rxx,
        selected_factorizations=selected_factorizations,
        precomputed_ry=precomputed_ry,
        precomputed_rxx=precomputed_rxx,
        precomputed_factorizations=precomputed_factorizations,
        prefetched_rxx_indices=prefetched_rxx_indices,
        prefetched_rxx_halos=prefetched_rxx_halos,
    )
    # A direct reverse call also pays for each checkpoint vote. A run
    # of only single-site gates already reserves once, without a dry run.
    if policy.max_saved_factorization_bytes is None and (
        _tape_cache is not None
        or (
            world > 1
            and len(ir.instructions) > 1
            and any(len(op.wires) == 2 for op in ir.instructions)
        )
    ):
        # Vote even when a local placement hint declines the fast path.
        bound = None
        if not prefer_ordered_cuda_layers(resolved_device, world):
            bound = _forward_checkpoint_bound(
                ir.instructions,
                state,
                global_shapes,
                policy.max_saved_bytes,
                save_factorizations=save_exact_factorizations,
            )
        checkpoint_budget.preflight_forward(bound)
    # A bound on storage does not make the realized split records static.
    if gradient_policy != "exact" or max_bond is not None or cutoff != 0:
        _tape_cache = None
    if _tape_cache is not None:
        builder.previous_records = _tape_cache.records
    for instruction_index, instruction in enumerate(ir.instructions):
        builder.record(instruction_index, instruction)
    checkpoint_budget.finish_forward()

    # A two-site split already returns a valid MPS factorization and its VJP is
    # recorded explicitly.  A full-chain QR sweep is therefore optional when
    # the supplied initial state is certified left-canonical; expectation and
    # reverse contractions do not require the final state to remain canonical.
    keep_exact_gauge = False
    if (
        canonicalization_policy == "dirty"
        and dirty_bonds
        and initial_mps_canonical
        and (initial_mps_tensors is not None or initial_bond_dimension == 1)
        and gradient_policy == "exact"
        and cutoff <= 0
        and policy.max_saved_factorization_bytes is None
        and (
            not compile_site_kernels
            or (initial_mps_tensors is None and max_bond is None)
        )
    ):
        tracked = _rotation_dirty_bonds(ir.instructions, records, ir.n_wires)
        # Compiled buckets change the contraction, but the uncapped pair
        # still uses the same exact split. Elide the compiled sweep only
        # when every internal left isometry is proven.
        if tracked is not None and (not compile_site_kernels or not tracked):
            dirty_bonds = tracked
            # The scans contract both environments and accept the exact
            # split gauge. Differentiating a redundant final QR through
            # nearly dependent columns can corrupt small angle gradients.
            if tracked and initial_mps_tensors is None and max_bond is None:
                keep_exact_gauge = hamiltonian_terms is not None
                if world > 1:
                    # Agree before peers enter different QR exchanges.
                    votes = torch.tensor(
                        int(keep_exact_gauge),
                        dtype=torch.int32,
                        device=_collective_device(group),
                    )
                    dist.all_reduce(votes, group=group)
                    if int(votes.item()) not in (0, world):
                        raise MPSReverseContractError(
                            "distributed MPS reverse tape mismatch in Hamiltonian scan"
                        )
    dirty_bonds_before_canonicalization = tuple(sorted(dirty_bonds))
    canonical_wires = (
        ()
        if keep_exact_gauge
        else plan_mps_canonicalization_bonds(
            ir.n_wires, dirty_bonds_before_canonicalization, canonicalization_policy
        )
    )
    builder.canonicalize(canonical_wires)

    build_tape = MPSReverseTape.build if _tape_cache is None else _tape_cache.build
    tape = build_tape(
        records,
        saved_tensor_bytes=checkpoint_budget.saved_bytes,
        checkpoint_policy=policy,
    )
    # Agree on the environment shape before exchanging any objective tensors.
    # Use term structure so CUDA coefficients never need a host read.
    fields_only = bool(hamiltonian_terms) and all(
        len(ops) == 1 and str(next(iter(ops.values()))).lower() == "z"
        for ops, _ in hamiltonian_terms or ()
    )
    # The internal field tag still validates the full tape. Explicit
    # overrides must agree on using the conservative return schedule,
    # even when an override happens to match the actual tape digest.
    shared_tape = tape_identity_override is None
    if hamiltonian_terms is not None and not shared_tape:
        tape_identity_override = f"override:{tape_identity_override or tape.identity}"
    if fields_only:
        tape_identity_override = f"z-field:{tape_identity_override or tape.identity}"
    # Append one byte to the existing agreement. Decide the row width
    # from group size alone, even if a peer has a mismatched tape.
    active_ranks = None
    if check_reuse:
        # Supplied states never skip a rank. Reuse the activity byte to
        # require substantial reuse everywhere after the local gate updates.
        reuse_votes = tape._validate_with_activity(
            tape_identity_override, _has_repeated_cpu_sites(state)
        )
        if reuse_votes is not None and all(reuse_votes):
            batch_parts = 4
    elif world >= 4:
        local_ops = observable or {0: "z"}
        idle = (
            initial_mps_tensors is None
            and initial_bond_dimension == 1
            and tape_identity_override is None
            and hamiltonian_terms is None
            and observable_terms is None
            and len(tape.records) < world
            and type(local_ops) is dict
            and not any(q in local_tensors for q in local_ops)
            and not any(q in local_tensors for r in tape.records for q in r.wires)
            and _standard_identity(matrices.gate_entry("i"))
        )
        active_ranks = tape._validate_with_activity(tape_identity_override, not idle)
    else:
        tape.validate_distributed(identity_override=tape_identity_override)
    discarded = sum(record.discarded_weight for record in tape.records)
    if gradient_policy == "exact" and discarded > 0:
        raise MPSReverseContractError(
            "exact gradient policy rejects truncated MPS forward"
        )
    if gradient_policy == "approximate" and discarded > gradient_tolerance:
        raise MPSReverseContractError(
            f"discarded weight {discarded:.9g} exceeds gradient tolerance "
            f"{gradient_tolerance:.9g}"
        )
    validate_mps_svd_gaps(
        tape,
        degeneracy_tolerance,
        allow_degenerate=gradient_policy == "approximate",
    )
    value, adjoints, objective_execution = _evaluate_reverse_objective(
        state,
        tape,
        observable=observable,
        observable_terms=observable_terms,
        hamiltonian_terms=hamiltonian_terms,
        compile_observables=compile_observables,
        fields_only=fields_only,
        shared_tape=shared_tape,
        active_ranks=active_ranks,
        batch_parts=batch_parts,
        initial_zero_product=initial_mps_tensors is None
        and initial_bond_dimension == 1,
    )
    # The adjoint side of the tape is what the reverse pass replays here: every
    # record this rank computes keeps its own input operands so the VJP can be
    # taken from them. Sizing them from the record's shapes measures the rank's
    # share of the reverse working set, and the objective's adjoints are added
    # because they are held across the whole reverse pass.
    element_bytes = torch.empty((), dtype=resolved_dtype).element_size()
    adjoint_tensor_bytes = sum(
        math.prod(shape) * element_bytes
        for record in tape.records
        if record.compute_owner == rank
        for shape in record.input_shapes
    ) + sum(tensor_nbytes(tensor) for tensor in adjoints.values())
    ownership_records = build_mps_gradient_ownership(
        tape,
        len(parameters),
        world_size=world,
        optimizer_owner_ranks=gradient_owner_ranks,
    )
    # A finite optional pool can select only a subset of the QR checkpoints.
    # In that case keep the individual rematerialization decisions intact.
    pair_element_limit = 0
    if save_exact_factorizations and policy.max_saved_factorization_bytes is None:
        pair_element_limit = (
            min(site_kernel_cache_policy().max_accounted_input_bytes, 16 * 1024 * 1024)
            // element_bytes
        )
    reverse_segments, reverse_segment_cache_hit = cached_mps_reverse_segments(
        tape,
        fuse_owner_local=fuse_local_reverse,
        pair_element_limit=pair_element_limit,
        site_element_limit=(
            pair_element_limit
            if gradient_policy == "exact" and not compile_site_kernels
            else 0
        ),
    )
    fused_segment_count = sum(len(segment) > 1 for segment in reverse_segments)
    reverse_autograd_calls = sum(
        segment[0].compute_owner == rank for segment in reverse_segments
    )
    gradient_buckets, gradient_bucket_cache_hit = cached_mps_gradient_buckets(
        parameters, gradient_owner_ranks, max_bucket_bytes=gradient_bucket_bytes
    )
    bucket_sizes = tuple(
        sum(end - start for _, start, end in pieces)
        * torch.empty((), dtype=dtype).element_size()
        for dtype, _, pieces in gradient_buckets
    )

    gradient_bucket_payload_bytes = sum(bucket_sizes)
    scatter_width = (
        _gradient_scatter_width(
            parameters,
            gradient_buckets,
            ownership_records,
            world_size=world,
            max_bucket_bytes=gradient_bucket_bytes,
            backend=str(dist.get_backend(group)),
        )
        if len(gradient_buckets) == world and world > 1
        else 0
    )

    zero_gradients = (
        _tape_cache.zero_gradients if _tape_cache is not None else frozenset()
    )
    local_buckets = _local_gradient_buckets(
        gradient_buckets,
        zero_gradients,
        scatter_width,
        (
            ownership_records
            if _owner_local_gradients and shared_tape and world > 1
            else ()
        ),
    )
    if local_buckets:
        scatter_width = 0
    # A fused segment may straddle two disjoint layers. In that case
    # start or finish at the cut itself, never across a layer dependency.
    cut_windows: dict[int, tuple[int, tuple[MPSReverseTapeRecord, ...]]] = {}
    if builder.cut_layers:
        starts = {segment[0].forward_sequence for segment in reverse_segments}
        for low, high, indices in builder.cut_layers:
            begin = high if high in starts else max(indices)
            end = low if low == 0 or low - 1 in starts else min(indices)
            cut_windows[begin] = (end, tuple(tape.records[i] for i in indices))
    backward = build_mps_reverse_backward(
        zero_gradients=zero_gradients,
        local_buckets=local_buckets,
        state=state,
        payloads=payloads,
        payload_factory=_ReversePayload,
        parameters=parameters,
        adjoints=adjoints,
        local_tensors=local_tensors,
        reverse_segments=reverse_segments,
        cut_windows=cut_windows,
        gradient_buckets=gradient_buckets,
        scatter_width=scatter_width,
        rank=rank,
        batch_size=bsz,
        device=resolved_device,
        dtype=resolved_dtype,
        compile_site_kernels=compile_site_kernels,
        reverse_delay_seconds=reverse_delay_seconds,
        gradient_owner_ranks=gradient_owner_ranks,
    )

    return TorchDistributedMPSGradientResult(
        value=value,
        parameters=parameters,
        tape=tape,
        ownership=ownership_records,
        discarded_weight=discarded,
        gradient_policy=gradient_policy,
        gradient_tolerance=gradient_tolerance,
        world_size=world,
        local_world_size=_placement.resolve_local_world_size(world),
        rank=rank,
        _backward=backward,
        objective_scan_pairs=int(objective_execution != "single_observable_scan"),
        objective_scan_forward_messages=(
            world - 1 if objective_execution != "single_observable_scan" else 0
        ),
        objective_scan_reverse_messages=(
            world - 1 if objective_execution != "single_observable_scan" else 0
        ),
        objective_execution=objective_execution,
        reverse_tape_segments=len(reverse_segments),
        fused_reverse_segments=fused_segment_count,
        reverse_autograd_grad_invocations=reverse_autograd_calls,
        reverse_python_dispatches=len(reverse_segments),
        gradient_collective_count=(
            1 if scatter_width else len(gradient_buckets) - len(local_buckets)
        ),
        gradient_collective_bytes=(
            scatter_width * world * parameters[0].element_size()
            if scatter_width
            else gradient_bucket_payload_bytes
            - sum(bucket_sizes[i] for i in local_buckets)
        ),
        gradient_bucket_count=len(gradient_buckets),
        gradient_bucket_fill_ratio=(
            gradient_bucket_payload_bytes
            / (len(gradient_buckets) * gradient_bucket_bytes)
            if gradient_buckets
            else 0.0
        ),
        gradient_owner_ranks=(
            tuple(int(owner) for owner in gradient_owner_ranks)
            if gradient_owner_ranks is not None
            else ()
        ),
        canonicalization_policy=canonicalization_policy,
        initial_mps_canonical=initial_mps_canonical,
        dirty_bonds=dirty_bonds_before_canonicalization,
        planned_canonicalization_bonds=tuple(canonical_wires),
        qr_factorization_count=sum(
            record.factorization_method == "qr" for record in tape.records
        ),
        svd_factorization_count=sum(
            record.factorization_method == "svd" for record in tape.records
        ),
        static_qr_metadata_records=builder.static_qr_metadata_records,
        dynamic_metadata_broadcasts=builder.dynamic_metadata_broadcasts,
        reverse_segment_cache_hit=reverse_segment_cache_hit,
        gradient_bucket_cache_hit=gradient_bucket_cache_hit,
        layer_halo_message_count=builder.layer_halo_message_count,
        layer_halo_payload_bytes=builder.layer_halo_payload_bytes,
        layer_halo_intra_node_bytes=builder.layer_halo_intra_node_bytes,
        layer_halo_inter_node_bytes=builder.layer_halo_inter_node_bytes,
        layer_halo_wait_seconds=builder.layer_halo_wait_seconds,
        adjoint_tensor_bytes=adjoint_tensor_bytes,
        forward_tensor_bytes=builder.forward_tensor_bytes,
        boundary_gradient_buffer_bytes=builder.boundary_gradient_buffer_bytes,
        canonicalization_temporary_bytes=builder.canonicalization_temporary_bytes,
        truncation_temporary_bytes=builder.truncation_temporary_bytes,
    )


__all__ = [
    "MPSReverseCheckpointPolicy",
    "MPSReverseContractError",
    "SiteShardedZZScanResult",
    "TorchDistributedMPSGradientResult",
    "execute_torch_distributed_mps_reverse",
    "site_sharded_z_zz_objective_pipeline",
    "site_sharded_z_zz_observations",
]
