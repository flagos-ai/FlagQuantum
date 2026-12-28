"""Reverse-tape construction for rank-owned distributed MPS."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from flagquantum.core.ir.circuit import CircuitIR, Instruction

from ....simulation.mps.compiled_layers import (
    apply_compiled_mps_one_site_bucket,
    contract_mps_two_site_bucket,
    packed_rotation_matrices,
)
from ....simulation.mps.rank_local import (
    apply_one_mps_tensor,
    apply_rank_local_mps_instruction,
    apply_two_mps_tensors_with_info,
    instruction_matrix_for_mps,
    tensor_nbytes,
)
from ....simulation.mps.reverse import (
    factor_mps_reverse_pair,
    factor_mps_reverse_pair_bucket,
)
from ....simulation.mps.site_kernels import (
    apply_two_site_gate_contraction_bucket,
    site_kernel_bucket_capacity,
)
from .compiled_layers import collect_compiled_mps_layer
from .errors import NonlocalMPSCompilationError
from .factorization import mps_qr_forward
from .records import (
    MPSReverseContractError,
    MPSReverseTapeRecord,
    ReverseCheckpointBudget,
    build_mps_reverse_tape_record,
)
from .reverse_transport import (
    ReverseLayerHaloPrefetch,
    _ReverseRecordMetadata,
    adjacent_cut_batch,
    all_reduce_reverse_layer_records,
    begin_reverse_layer_halo_prefetch,
    broadcast_reverse_record,
    finish_reverse_layer_halo_prefetch,
    receive_static_reverse_tensor,
    send_static_reverse_tensor,
)
from .state import RankOwnedMPSState
from .transport import StaticP2PBatch

_PreparedTwoSite = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Mapping[str, Any],
]
_SavedFactorization = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class _ReversePayload:
    kind: str
    inputs: tuple[torch.Tensor, ...]
    instruction: Instruction | None
    factorization_pair: torch.Tensor | None = None
    factorization_outputs: tuple[torch.Tensor, torch.Tensor] | None = None
    exact_view_split: bool = False


def _prepare_reverse_one_site_layer(
    layer: Sequence[tuple[int, Instruction, tuple[int, ...]]],
    *,
    state: RankOwnedMPSState,
    bsz: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    buckets: dict[
        tuple[tuple[int, ...], tuple[int, ...]],
        list[tuple[int, Instruction, int]],
    ] = {}
    for index, instruction, qubits in layer:
        qubit = qubits[0]
        if state.owner(qubit) != state.rank:
            continue
        matrix = instruction_matrix_for_mps(
            instruction, bsz=bsz, device=device, dtype=dtype
        )
        if matrix.ndim == 2:
            matrix = matrix.expand(bsz, -1, -1)
        key = tuple(state.local_tensors[qubit].shape), tuple(matrix.shape)
        buckets.setdefault(key, []).append((index, instruction, qubit))
    prepared: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for bucket in buckets.values():
        _, sample, sample_qubit = bucket[0]
        sample_matrix = instruction_matrix_for_mps(
            sample, bsz=bsz, device=device, dtype=dtype
        )
        if sample_matrix.ndim == 2:
            sample_matrix = sample_matrix.expand(bsz, -1, -1)
        capacity = site_kernel_bucket_capacity(
            state.local_tensors[sample_qubit], sample_matrix
        )
        for start in range(0, len(bucket), capacity):
            chunk = bucket[start : start + capacity]
            inputs = tuple(
                state.local_tensors[qubit].detach().clone() for _, _, qubit in chunk
            )
            with torch.no_grad():
                outputs = apply_compiled_mps_one_site_bucket(
                    tuple(instruction for _, instruction, _ in chunk),
                    inputs,
                    bsz=bsz,
                    device=device,
                    dtype=dtype,
                )
            for position, (index, _, qubit) in enumerate(chunk):
                output = outputs[position].detach()
                state.local_tensors[qubit] = output
                prepared[index] = inputs[position], output
    return prepared


def _reserve_reverse_two_site_layer(
    layer: Sequence[tuple[int, Instruction, int]],
    *,
    state: RankOwnedMPSState,
    checkpoint_budget: ReverseCheckpointBudget,
    global_shapes: Mapping[int, Sequence[int]],
    bsz: int,
    dtype: torch.dtype,
    save_exact_factorizations: bool,
) -> set[int]:
    reservations = []
    for index, _, left_qubit in layer:
        left_owner = state.owner(left_qubit)
        required = 0
        optional = 0
        if state.rank == left_owner:
            element_size = torch.empty((), dtype=dtype).element_size()
            required = element_size * sum(
                math.prod(global_shapes[qubit])
                for qubit in (left_qubit, left_qubit + 1)
            )
            left_shape = global_shapes[left_qubit]
            right_shape = global_shapes[left_qubit + 1]
            pair_bytes = (
                bsz * int(left_shape[1]) * 4 * int(right_shape[3]) * element_size
            )
            optional = 4 * pair_bytes
        reservations.append((index, required, optional))
    selected: set[int] = set()
    if checkpoint_budget.policy.max_saved_factorization_bytes is None and (
        state.config.svd_driver != "gesvda" or not save_exact_factorizations
    ):
        # A disjoint layer cannot change the input shapes of later gates.
        # Keep required and optional charges in their original order so an
        # overflow still identifies the same first failing allocation.
        counts = []
        for index, required, optional in reservations:
            counts.append(required)
            if save_exact_factorizations:
                counts.append(optional)
                selected.add(index)
        checkpoint_budget.reserve_run(counts)
        return selected
    if state.config.svd_driver == "gesvda":
        checkpoint_budget.reserve(sum(item[1] for item in reservations))
        if save_exact_factorizations:
            optional_counts = [item[2] for item in reservations]
            if checkpoint_budget.reserve_factorization_batch(optional_counts):
                selected.update(item[0] for item in reservations)
            else:
                for index, _, optional in reservations:
                    if checkpoint_budget.reserve_factorization(optional):
                        selected.add(index)
    else:
        for index, required, optional in reservations:
            checkpoint_budget.reserve(required)
            if save_exact_factorizations and checkpoint_budget.reserve_factorization(
                optional
            ):
                selected.add(index)
    return selected


def _prepare_local_reverse_two_site_layer(
    layer: Sequence[tuple[int, Instruction, int]],
    *,
    state: RankOwnedMPSState,
    selected_factorizations: set[int],
    bsz: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[int, _PreparedTwoSite], dict[int, _SavedFactorization]]:
    buckets: dict[
        tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]],
        list[tuple[int, Instruction, int]],
    ] = {}
    for item in layer:
        _, instruction, left_qubit = item
        if (
            state.owner(left_qubit) != state.rank
            or state.owner(left_qubit + 1) != state.rank
        ):
            continue
        matrix = instruction_matrix_for_mps(
            instruction, bsz=bsz, device=device, dtype=dtype
        )
        if matrix.ndim == 2:
            matrix = matrix.expand(bsz, -1, -1)
        shapes = (
            tuple(state.local_tensors[left_qubit].shape),
            tuple(state.local_tensors[left_qubit + 1].shape),
            tuple(matrix.shape),
        )
        buckets.setdefault(shapes, []).append(item)
    prepared: dict[int, _PreparedTwoSite] = {}
    saved: dict[int, _SavedFactorization] = {}
    for bucket in buckets.values():
        _, sample, sample_qubit = bucket[0]
        sample_matrix = instruction_matrix_for_mps(
            sample, bsz=bsz, device=device, dtype=dtype
        )
        if sample_matrix.ndim == 2:
            sample_matrix = sample_matrix.expand(bsz, -1, -1)
        capacity = site_kernel_bucket_capacity(
            state.local_tensors[sample_qubit],
            state.local_tensors[sample_qubit + 1],
            sample_matrix,
        )
        for start in range(0, len(bucket), capacity):
            chunk = bucket[start : start + capacity]
            left_inputs = tuple(
                state.local_tensors[qubit].detach().clone() for _, _, qubit in chunk
            )
            right_inputs = tuple(
                state.local_tensors[qubit + 1].detach().clone() for _, _, qubit in chunk
            )
            with torch.no_grad():
                pair_matrices = contract_mps_two_site_bucket(
                    tuple(instruction for _, instruction, _ in chunk),
                    left_inputs,
                    right_inputs,
                    bsz=bsz,
                    device=device,
                    dtype=dtype,
                    compiled=True,
                )
            full_rank = min(int(pair_matrices.shape[-2]), int(pair_matrices.shape[-1]))
            batched_truncation = (
                any(index in selected_factorizations for index, _, _ in chunk)
                and state.config.max_bond is not None
                and int(state.config.max_bond) < full_rank
            )
            factorizations = factor_mps_reverse_pair_bucket(
                pair_matrices,
                left_dim=int(left_inputs[0].shape[1]),
                right_dim=int(right_inputs[0].shape[-1]),
                config=state.config,
                batched_truncated_split=batched_truncation,
            )
            for (index, _, qubit), factorization, left, right in zip(
                chunk, factorizations, left_inputs, right_inputs, strict=True
            ):
                pair_leaf, after_left, after_right, info = factorization
                detached_left = after_left.detach()
                detached_right = after_right.detach()
                state.local_tensors[qubit] = detached_left
                state.local_tensors[qubit + 1] = detached_right
                prepared[index] = left, right, detached_left, detached_right, info
                if index in selected_factorizations:
                    saved[index] = pair_leaf, after_left, after_right
    return prepared, saved


def _prepare_prefetched_reverse_two_site_layer(
    layer: Sequence[tuple[int, Instruction, int]],
    prefetch: ReverseLayerHaloPrefetch,
    *,
    state: RankOwnedMPSState,
    selected_factorizations: set[int],
    bsz: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[int, _PreparedTwoSite], dict[int, _SavedFactorization]]:
    prepared: dict[int, _PreparedTwoSite] = {}
    saved: dict[int, _SavedFactorization] = {}
    info: Mapping[str, Any] | None
    for index, instruction, left_qubit in layer:
        left_owner = state.owner(left_qubit)
        right_owner = state.owner(left_qubit + 1)
        if (
            state.rank != left_owner
            or left_owner == right_owner
            or index not in prefetch.received
        ):
            continue
        before_left = state.local_tensors[left_qubit].detach().clone()
        before_right = prefetch.received[index].detach().clone()
        if index in selected_factorizations:
            with torch.no_grad():
                contracted = contract_mps_two_site_bucket(
                    (instruction,),
                    (before_left,),
                    (before_right,),
                    bsz=bsz,
                    device=device,
                    dtype=dtype,
                    compiled=True,
                )[0]
            pair_leaf, after_left, after_right, info = factor_mps_reverse_pair(
                contracted,
                left_dim=int(before_left.shape[1]),
                right_dim=int(before_right.shape[-1]),
                config=state.config,
            )
            saved[index] = pair_leaf, after_left, after_right
        else:
            with torch.enable_grad():
                outputs, info = apply_rank_local_mps_instruction(
                    instruction,
                    (
                        before_left.detach().requires_grad_(True),
                        before_right.detach().requires_grad_(True),
                    ),
                    state.config,
                    bsz=bsz,
                    device=device,
                    dtype=dtype,
                )
                after_left, after_right = outputs
        if info is None:
            raise MPSReverseContractError(
                "two-site reverse preparation requires split metadata"
            )
        prepared[index] = (
            before_left,
            before_right,
            after_left.detach(),
            after_right.detach(),
            dict(info),
        )
    return prepared, saved


def _static_exact_qr_record(
    left_shape: Sequence[int],
    right_shape: Sequence[int],
    *,
    max_bond: int | None,
    cutoff: float,
) -> _ReverseRecordMetadata | None:
    """Derive split metadata when exact QR makes it rank-independent.

    This is deliberately unavailable for SVD/truncation paths: their retained
    rank and numerical diagnostics must continue to come from the compute
    owner.  Avoiding that dynamic broadcast also avoids a CUDA-to-CPU schema
    decode for every untruncated two-site gate.
    """
    left = tuple(int(value) for value in left_shape)
    right = tuple(int(value) for value in right_shape)
    if len(left) != 4 or len(right) != 4 or left[0] != right[0]:
        return None
    full_rank = min(left[1] * left[2], right[2] * right[3])
    if cutoff > 0 or (max_bond is not None and int(max_bond) < full_rank):
        return None
    output_left = (left[0], left[1], left[2], full_rank)
    output_right = (right[0], full_rank, right[2], right[3])
    return {
        "input_shapes": (left, right),
        "output_shapes": (output_left, output_right),
        "split_info": {
            "rank": full_rank,
            "original_rank": full_rank,
            "discarded_weight": 0.0,
        },
    }


_SiteShape = tuple[int, int, int, int]


def _canonical_qr_shapes(
    left: _SiteShape, right: _SiteShape
) -> tuple[_SiteShape, _SiteShape]:
    """A thin QR factors the left site alone, unlike a two-site gate split."""
    batch, incoming, physical, outgoing = left
    rank = min(incoming * physical, outgoing)
    return (batch, incoming, physical, rank), (batch, rank, right[2], right[3])


class ReverseTapeBuilder:
    """Record one reverse-mode tape entry per instruction, and canonicalize."""

    def __init__(
        self,
        ir: CircuitIR,
        *,
        rank: int,
        state: RankOwnedMPSState,
        local_tensors: dict[int, torch.Tensor],
        global_shapes: dict[int, tuple[int, int, int, int]],
        bsz: int,
        resolved_device: torch.device,
        resolved_dtype: torch.dtype,
        checkpoint_budget: ReverseCheckpointBudget,
        save_exact_factorizations: bool,
        compile_site_kernels: bool,
        prefetch_layer_halos: bool,
        max_bond: int | None,
        cutoff: float,
        instruction_parameter_indices: tuple[tuple[int, ...], ...],
        records: list[MPSReverseTapeRecord],
        payloads: dict[int, _ReversePayload],
        dirty_bonds: set[int],
        reserved_ry: set[int],
        reserved_rxx: set[int],
        selected_factorizations: set[int],
        precomputed_ry: dict[int, tuple[torch.Tensor, torch.Tensor]],
        precomputed_rxx: dict[int, _PreparedTwoSite],
        precomputed_factorizations: dict[int, _SavedFactorization],
        prefetched_rxx_indices: set[int],
        prefetched_rxx_halos: dict[int, torch.Tensor],
    ) -> None:
        self.ir = ir
        self.rank = rank
        self.state = state
        self.local_tensors = local_tensors
        self.global_shapes = global_shapes
        self.bsz = bsz
        self.resolved_device = resolved_device
        self.resolved_dtype = resolved_dtype
        self.checkpoint_budget = checkpoint_budget
        self._rotation_matrices: dict[int, torch.Tensor] = {}
        self._one_site_stop = 0
        self._unbatched_stop = 0
        self.save_exact_factorizations = save_exact_factorizations
        self.compile_site_kernels = compile_site_kernels
        self.prefetch_layer_halos = prefetch_layer_halos
        self.max_bond = max_bond
        self.cutoff = cutoff
        self.instruction_parameter_indices = instruction_parameter_indices
        self.records = records
        self.previous_records: tuple[MPSReverseTapeRecord, ...] = ()
        self.payloads = payloads
        self.dirty_bonds = dirty_bonds
        self.reserved_ry = reserved_ry
        self.reserved_rxx = reserved_rxx
        self.selected_factorizations = selected_factorizations
        self.precomputed_ry = precomputed_ry
        self.precomputed_rxx = precomputed_rxx
        self.precomputed_factorizations = precomputed_factorizations
        self._layer_stop = 0
        self.cut_layers: list[tuple[int, int, tuple[int, ...]]] = []
        self._layer_returns: list[tuple[int, int, int, tuple[int, ...]]] | None = None
        self._boundary_outputs: dict[int, torch.Tensor] = {}
        self._pending_splits: dict[int, _ReverseRecordMetadata] = {}
        self._dynamic_entries: list[tuple[int, int]] = []
        self.prefetched_rxx_indices = prefetched_rxx_indices
        self.prefetched_rxx_halos = prefetched_rxx_halos
        self.static_qr_metadata_records: int = 0
        self.dynamic_metadata_broadcasts: int = 0
        self.layer_halo_message_count: int = 0
        self.layer_halo_payload_bytes: int = 0
        self.layer_halo_intra_node_bytes: int = 0
        self.layer_halo_inter_node_bytes: int = 0
        self.layer_halo_wait_seconds: float = 0.0
        # Byte quantities this rank's own tape entries allocated, accumulated as
        # the tape is built. They describe the construction the rank ran rather
        # than a model of it, and they stay at zero on a rank that allocated
        # none of them, which is what makes an unmeasured rank distinguishable
        # from a measured zero.
        self.forward_tensor_bytes: int = 0
        self.boundary_gradient_buffer_bytes: int = 0
        self.canonicalization_temporary_bytes: int = 0
        self.truncation_temporary_bytes: int = 0

    def record(self, instruction_index: int, instruction: Instruction) -> None:
        """Replay one instruction forward and append the entry it needs."""

        qubits = tuple(int(qubit) for qubit in instruction.wires)
        if len(qubits) not in {1, 2} or (
            len(qubits) == 2 and abs(qubits[0] - qubits[1]) != 1
        ):
            raise NonlocalMPSCompilationError(
                f"instruction {instruction_index}:{instruction.name} requires MPS routing"
            )
        if len(qubits) == 1 and instruction_index >= self._one_site_stop:
            self._reserve_one_site_run(instruction_index)
        self._prepare_site_layer(instruction_index, instruction)
        if len(qubits) == 1:
            self._record_one_site(instruction_index, instruction, qubits)
            return
        self._record_two_site(instruction_index, instruction, qubits)
        if (
            self._layer_returns is not None
            and instruction_index + 1 == self._layer_stop
        ):
            # Each rank participates in at most two cuts. Even left owners
            # return first, then odd ones, independently of the gate order.
            ordered = sorted(self._layer_returns, key=lambda item: item[0] % 2)
            batch = adjacent_cut_batch(
                len(ordered), self.resolved_device, self.state.world_size
            )
            for entry in ordered:
                self._return_site(*entry, batch=batch)
            if batch is not None:
                batch.flush()
            self._layer_returns = None

    def _reserve_one_site_run(self, start: int) -> None:
        """One-site gates preserve all site shapes, even on repeated qubits."""
        counts: list[int] = []
        for index in range(start, len(self.ir.instructions)):
            wires = self.ir.instructions[index].wires
            if len(wires) != 1:
                break
            wire = int(wires[0])
            local = self.state.owner(wire) == self.rank
            counts.append(tensor_nbytes(self.local_tensors[wire]) if local else 0)
        self.checkpoint_budget.reserve_run(counts)
        self._one_site_stop = start + len(counts)

    def _prepare_site_layer(
        self,
        instruction_index: int,
        instruction: Instruction,
    ) -> None:
        """Reserve checkpoint space and optionally precompute a disjoint layer."""

        if (
            self.compile_site_kernels
            and instruction.name == "ry"
            and instruction_index not in self.reserved_ry
        ):
            layer = collect_compiled_mps_layer(self.ir.instructions, instruction_index)
            self.reserved_ry.update(index for index, _, _ in layer)
            self.precomputed_ry.update(
                _prepare_reverse_one_site_layer(
                    layer,
                    state=self.state,
                    bsz=self.bsz,
                    device=self.resolved_device,
                    dtype=self.resolved_dtype,
                )
            )
        if (
            instruction.name in {"rxx", "ryy", "rzz"}
            and instruction_index not in self.reserved_rxx
        ):
            if not self.compile_site_kernels and (
                instruction_index < self._unbatched_stop
                # Keep the per-gate optional allocation order for saved SVDs.
                or (
                    self.state.config.svd_driver == "gesvda"
                    and self.save_exact_factorizations
                )
                or self.checkpoint_budget.policy.max_saved_factorization_bytes
                is not None
            ):
                return
            layer = collect_compiled_mps_layer(self.ir.instructions, instruction_index)
            if not self.compile_site_kernels and any(
                len(wires) != 2 or wires[1] != wires[0] + 1 for _, _, wires in layer
            ):
                # Keep the original per-gate policy for reversed operands,
                # without rescanning the same rejected layer at every gate.
                self._unbatched_stop = instruction_index + len(layer)
                return
            two_site_layer = tuple(
                (index, candidate, min(qubits)) for index, candidate, qubits in layer
            )
            self._layer_stop = instruction_index + len(two_site_layer)
            self.reserved_rxx.update(index for index, _, _ in two_site_layer)
            self.selected_factorizations.update(
                _reserve_reverse_two_site_layer(
                    two_site_layer,
                    state=self.state,
                    checkpoint_budget=self.checkpoint_budget,
                    global_shapes=self.global_shapes,
                    bsz=self.bsz,
                    dtype=self.resolved_dtype,
                    save_exact_factorizations=self.save_exact_factorizations,
                )
            )
            if not self.compile_site_kernels:
                if not self.prefetch_layer_halos or len(two_site_layer) == 1:
                    return
                if self.max_bond is None and self.cutoff <= 0:
                    # Immediate round trips serialize a whole chain when a
                    # rank waits on its left before computing its right cut.
                    # Keep isolated eager cuts on the static transport path.
                    if self.state.world_size < 3:
                        return
                    left_sites = {left for _, _, left in two_site_layer}
                    if not any(
                        shard[0] - 1 in left_sites and shard[-1] in left_sites
                        for shard in self.state.ownership[1:-1]
                    ):
                        return
                    # In reverse, exchange both boundary seeds before the
                    # independent local work, even on ranks with one cut.
                    shard = self.state.ownership[self.rank]
                    cuts = {
                        left: pos
                        for pos, _, left in two_site_layer
                        if left in (shard[0] - 1, shard[-1])
                    }
                    if cuts:
                        # Match the even-owner-first order used for returns.
                        order = (shard[-1], shard[0] - 1)
                        if self.rank % 2:
                            order = order[::-1]
                        self.cut_layers.append(
                            (
                                instruction_index,
                                self._layer_stop - 1,
                                tuple(cuts[left] for left in order if left in cuts),
                            )
                        )
                    self._layer_returns = []
            layer_prefetch, layer_prefetched_indices = (
                begin_reverse_layer_halo_prefetch(
                    two_site_layer, self.state, self.global_shapes
                )
                if self.prefetch_layer_halos
                else (None, frozenset())
            )
            self.prefetched_rxx_indices.update(layer_prefetched_indices)
            if self.compile_site_kernels:
                prepared, saved = _prepare_local_reverse_two_site_layer(
                    two_site_layer,
                    state=self.state,
                    selected_factorizations=self.selected_factorizations,
                    bsz=self.bsz,
                    device=self.resolved_device,
                    dtype=self.resolved_dtype,
                )
                self.precomputed_rxx.update(prepared)
                self.precomputed_factorizations.update(saved)
            self.layer_halo_wait_seconds += finish_reverse_layer_halo_prefetch(
                layer_prefetch
            )
            if layer_prefetch is not None:
                if self.compile_site_kernels:
                    prepared, saved = _prepare_prefetched_reverse_two_site_layer(
                        two_site_layer,
                        layer_prefetch,
                        state=self.state,
                        selected_factorizations=self.selected_factorizations,
                        bsz=self.bsz,
                        device=self.resolved_device,
                        dtype=self.resolved_dtype,
                    )
                    self.precomputed_rxx.update(prepared)
                    self.precomputed_factorizations.update(saved)
                self.layer_halo_message_count += layer_prefetch.message_count
                self.layer_halo_payload_bytes += layer_prefetch.payload_bytes
                self.layer_halo_intra_node_bytes += (
                    layer_prefetch.intra_node_payload_bytes
                )
                self.layer_halo_inter_node_bytes += (
                    layer_prefetch.inter_node_payload_bytes
                )
                self.prefetched_rxx_halos.update(layer_prefetch.received)

    @torch.no_grad()
    def _forward_matrix(self, index: int, instruction: Instruction) -> torch.Tensor:
        """Pack a bounded run of local rotations without reordering gates."""
        cached = self._rotation_matrices.pop(index, None)
        if cached is not None:
            return cached
        one = len(instruction.wires) == 1
        stop = self._one_site_stop if one else self._layer_stop
        if (
            not self.compile_site_kernels
            and index + 1 < stop
            and instruction.name in {"rx", "ry", "rz", "rxx", "ryy", "rzz"}
        ):
            # Limit each packed matrix batch to 1 MiB and 64 instructions.
            element_size = self.local_tensors[int(instruction.wires[0])].element_size()
            size = self.bsz * (4 if one else 16) * element_size
            limit = min(64, (1024 * 1024) // size)
            run = []
            for pos in range(index, min(stop, index + limit)):
                gate = self.ir.instructions[pos]
                if (
                    gate.name != instruction.name
                    or gate.matrix is not None
                    or gate.metadata.get("is_channel")
                    or self.state.owner(int(gate.wires[0])) != self.rank
                ):
                    break
                run.append(gate)
            packed = packed_rotation_matrices(
                run,
                bsz=self.bsz,
                device=self.resolved_device,
                dtype=self.resolved_dtype,
            )
            if packed is not None:
                self._rotation_matrices.update(enumerate(packed.unbind(), index))
                return self._rotation_matrices.pop(index)
        return instruction_matrix_for_mps(
            instruction,
            bsz=self.bsz,
            device=self.resolved_device,
            dtype=self.resolved_dtype,
        )

    def _record_one_site(
        self,
        instruction_index: int,
        instruction: Instruction,
        qubits: tuple[int, ...],
    ) -> None:
        """Record one rank-local one-site gate."""

        if len(qubits) == 1:
            owner = self.state.owner(qubits[0])
            shape = self.global_shapes[qubits[0]]
            prospective = (
                tensor_nbytes(self.state.local_tensors[qubits[0]])
                if self.rank == owner
                else 0
            )
            self.forward_tensor_bytes += prospective
            if self.rank == owner:
                if instruction_index in self.precomputed_ry:
                    before, after = self.precomputed_ry.pop(instruction_index)
                else:
                    before = self.state.local_tensors[qubits[0]].detach().clone()
                    matrix = self._forward_matrix(instruction_index, instruction)
                    with torch.no_grad():
                        after = apply_one_mps_tensor(before, matrix)
                    self.state.local_tensors[qubits[0]] = after
                self.payloads[len(self.records)] = _ReversePayload(
                    "one_site", (before,), instruction
                )
            self.records.append(
                build_mps_reverse_tape_record(
                    previous_records=self.previous_records,
                    index=len(self.records),
                    kind="one_site",
                    qubits=qubits,
                    compute_owner=owner,
                    owner_ranks=(owner,),
                    parameter_indices=self.instruction_parameter_indices[
                        instruction_index
                    ],
                    input_shapes=(shape,),
                    output_shapes=(shape,),
                )
            )
            return

    def _record_two_site(
        self,
        instruction_index: int,
        instruction: Instruction,
        qubits: tuple[int, ...],
    ) -> None:
        """Record one nearest-neighbour two-site gate and its metadata."""

        info: Mapping[str, Any] | None
        metadata: _ReverseRecordMetadata | None
        left_qubit = min(qubits)
        left_owner, right_owner = (
            self.state.owner(left_qubit),
            self.state.owner(left_qubit + 1),
        )
        # Dynamic records can be pending until the disjoint layer ends. The
        # instruction index remains the sequence and payload key throughout.
        sequence = 10_000 + instruction_index * 2
        if instruction_index in self.prefetched_rxx_indices:
            self.prefetched_rxx_indices.remove(instruction_index)
            if self.rank == left_owner:
                halo = self.prefetched_rxx_halos.pop(instruction_index)
        elif left_owner != right_owner:
            if self.rank == right_owner:
                send_static_reverse_tensor(
                    self.state.local_tensors[left_qubit + 1],
                    destination=left_owner,
                    sequence=sequence,
                    shape=self.global_shapes[left_qubit + 1],
                )
            elif self.rank == left_owner:
                halo = receive_static_reverse_tensor(
                    next(iter(self.local_tensors.values())),
                    source=right_owner,
                    sequence=sequence,
                    shape=self.global_shapes[left_qubit + 1],
                )
        elif self.rank == left_owner:
            halo = self.state.local_tensors[left_qubit + 1]
        metadata = None
        prospective = 0
        optional = 0
        if self.rank == left_owner:
            prospective = tensor_nbytes(
                self.state.local_tensors[left_qubit]
            ) + tensor_nbytes(halo)
            if (
                self.save_exact_factorizations
                and instruction_index not in self.reserved_rxx
                and qubits == tuple(sorted(qubits))
            ):
                pair_bytes = (
                    self.bsz
                    * int(self.state.local_tensors[left_qubit].shape[1])
                    * 2
                    * 2
                    * int(halo.shape[-1])
                    * self.state.local_tensors[left_qubit].element_size()
                )
                optional = 4 * pair_bytes
        if instruction_index not in self.reserved_rxx:
            self.checkpoint_budget.reserve(prospective)
            if (
                self.save_exact_factorizations
                and self.checkpoint_budget.reserve_factorization(optional)
            ):
                self.selected_factorizations.add(instruction_index)
        self.forward_tensor_bytes += prospective
        # A boundary split is computed on its left owner, so that rank is the one
        # that retains the two operands to rebuild the boundary adjoint later.
        if left_owner != right_owner:
            self.boundary_gradient_buffer_bytes += prospective
        if self.rank == left_owner:
            saved_factorization = self.precomputed_factorizations.pop(
                instruction_index, None
            )
            if instruction_index in self.precomputed_rxx:
                before_left, before_right, after_left, after_right, info = (
                    self.precomputed_rxx.pop(instruction_index)
                )
            else:
                before_left = self.state.local_tensors[left_qubit].detach().clone()
                before_right = halo.detach().clone()
                if (
                    instruction_index in self.selected_factorizations
                    and qubits == tuple(sorted(qubits))
                ):
                    with torch.no_grad():
                        matrix = self._forward_matrix(instruction_index, instruction)
                        contracted = apply_two_site_gate_contraction_bucket(
                            before_left.unsqueeze(0),
                            before_right.unsqueeze(0),
                            matrix.unsqueeze(0),
                            compiled=self.compile_site_kernels,
                        )[0]
                    pair_leaf, after_left, after_right, info = factor_mps_reverse_pair(
                        contracted,
                        left_dim=int(before_left.shape[1]),
                        right_dim=int(before_right.shape[-1]),
                        config=self.state.config,
                    )
                    saved_factorization = (pair_leaf, after_left, after_right)
                else:
                    with torch.enable_grad():
                        # Replay rebuilds the differentiable gate. Only the
                        # site inputs need gradients to select the AD split.
                        after_left, after_right, info = apply_two_mps_tensors_with_info(
                            before_left.detach().requires_grad_(True),
                            before_right.detach().requires_grad_(True),
                            self._forward_matrix(instruction_index, instruction),
                            self.state.config,
                            reverse=qubits[0] > qubits[1],
                        )
                after_left = after_left.detach()
                after_right = after_right.detach()
            self.state.local_tensors[left_qubit] = after_left
            if left_owner == right_owner:
                self.state.local_tensors[left_qubit + 1] = after_right
            self.payloads[instruction_index] = _ReversePayload(
                "two_site",
                (before_left, before_right),
                instruction,
                factorization_pair=(
                    saved_factorization[0] if saved_factorization is not None else None
                ),
                factorization_outputs=(
                    saved_factorization[1:] if saved_factorization is not None else None
                ),
                exact_view_split=info is not None
                and info.get("method") == "exact_autograd",
            )
            if info is None:
                raise MPSReverseContractError(
                    "two-site reverse execution requires split metadata"
                )
            metadata = {
                "input_shapes": (before_left.shape, before_right.shape),
                "output_shapes": (after_left.shape, after_right.shape),
                "split_info": dict(info),
            }
        if left_owner != right_owner and self.rank == left_owner:
            self._boundary_outputs[instruction_index] = after_right
        static_metadata = _static_exact_qr_record(
            self.global_shapes[left_qubit],
            self.global_shapes[left_qubit + 1],
            max_bond=self.max_bond,
            cutoff=self.cutoff,
        )
        if static_metadata is None:
            self._dynamic_entries.append((instruction_index, left_owner))
        else:
            self.static_qr_metadata_records += 1
            if self.rank == left_owner:
                if metadata is None:
                    raise MPSReverseContractError(
                        "compute owner is missing split metadata"
                    )
                if (
                    metadata["input_shapes"] != static_metadata["input_shapes"]
                    or metadata["output_shapes"] != static_metadata["output_shapes"]
                ):
                    raise MPSReverseContractError(
                        "owner-local exact QR shapes differ from the static MPS plan"
                    )
            metadata = static_metadata
        if not self._dynamic_entries:
            assert metadata is not None
            self._append_split(
                instruction_index, qubits, left_owner, right_owner, metadata
            )
            return

        # The sites are disjoint until _layer_stop. Keep static entries that
        # follow a dynamic split in order too, so the tape and dirty bonds
        # reflect the original instruction order on every rank.
        if metadata is not None:
            self._pending_splits[instruction_index] = metadata
        if instruction_index + 1 >= self._layer_stop:
            self._flush_splits(instruction_index + 1)

    def _flush_splits(self, stop: int) -> None:
        reference = next(iter(self.local_tensors.values()))
        if len(self._dynamic_entries) == 1:
            index, owner = self._dynamic_entries[0]
            self._pending_splits[index] = broadcast_reverse_record(
                self._pending_splits.get(index), owner, reference
            )
        else:
            self._pending_splits.update(
                all_reduce_reverse_layer_records(
                    self._pending_splits, self._dynamic_entries, reference
                )
            )
        self.dynamic_metadata_broadcasts += 1
        for index in range(self._dynamic_entries[0][0], stop):
            wires = tuple(int(wire) for wire in self.ir.instructions[index].wires)
            left = min(wires)
            self._append_split(
                index,
                wires,
                self.state.owner(left),
                self.state.owner(left + 1),
                self._pending_splits.pop(index),
            )
        self._dynamic_entries.clear()

    def _return_site(
        self,
        left_owner: int,
        instruction_index: int,
        left_qubit: int,
        shape: tuple[int, ...],
        *,
        batch: StaticP2PBatch | None = None,
    ) -> None:
        """Return a right site across one contiguous partition boundary."""
        right_owner = left_owner + 1
        sequence = 10_000 + instruction_index * 2 + 1
        if self.rank == left_owner:
            send_static_reverse_tensor(
                self._boundary_outputs.pop(instruction_index),
                destination=right_owner,
                sequence=sequence,
                shape=shape,
                batch=batch,
            )
        else:
            self.local_tensors[left_qubit + 1] = receive_static_reverse_tensor(
                self.local_tensors[left_qubit + 1],
                source=left_owner,
                sequence=sequence,
                shape=shape,
                batch=batch,
            )

    def _append_split(
        self,
        instruction_index: int,
        qubits: tuple[int, ...],
        left_owner: int,
        right_owner: int,
        metadata: _ReverseRecordMetadata,
    ) -> None:
        left_qubit = min(qubits)
        if left_owner != right_owner and self.rank in (left_owner, right_owner):
            entry = (
                left_owner,
                instruction_index,
                left_qubit,
                metadata["output_shapes"][1],
            )
            if self._layer_returns is None:
                self._return_site(*entry)
            else:
                # No other gate in the layer can read this right site.
                self._layer_returns.append(entry)
        split = metadata["split_info"]
        full_rank = int(split.get("original_rank", split.get("rank", 0)))
        split["method"] = (
            "qr"
            if self.cutoff <= 0
            and (self.max_bond is None or int(self.max_bond) >= full_rank)
            else "svd"
        )
        for qubit, output_shape in zip(
            (left_qubit, left_qubit + 1), metadata["output_shapes"], strict=True
        ):
            batch, left_bond, physical, right_bond = output_shape
            self.global_shapes[qubit] = (batch, left_bond, physical, right_bond)
        self.dirty_bonds.discard(left_qubit)
        if left_qubit + 1 < self.ir.n_wires - 1:
            self.dirty_bonds.add(left_qubit + 1)
        # A truncating split holds the singular vectors it discards while it
        # truncates, and their size follows from the input shapes and the two
        # ranks the record already carries. An exact split keeps every
        # direction, so its discarded set is empty and the counter stays at
        # zero instead of carrying a modelled reserve.
        kept_rank = int(split.get("rank", full_rank))
        if self.rank == left_owner and kept_rank < full_rank:
            left_shape, right_shape = metadata["input_shapes"]
            rows = int(left_shape[1]) * int(left_shape[2])
            columns = int(right_shape[2]) * int(right_shape[3])
            element_bytes = self.state.local_tensors[left_qubit].element_size()
            self.truncation_temporary_bytes += int(left_shape[0]) * (
                (rows + columns + 1) * (full_rank - kept_rank) * element_bytes
            )
        self.records.append(
            build_mps_reverse_tape_record(
                previous_records=self.previous_records,
                index=len(self.records),
                kind="two_site",
                qubits=qubits,
                compute_owner=left_owner,
                owner_ranks=tuple(sorted({left_owner, right_owner})),
                parameter_indices=self.instruction_parameter_indices[instruction_index],
                **metadata,
            )
        )

    def canonicalize(self, bonds: Sequence[int]) -> None:
        """Reserve and execute a reduced-QR sweep with known output shapes."""
        if not bonds:
            return
        shapes = self.global_shapes.copy()
        element_size = next(iter(self.local_tensors.values())).element_size()
        counts: list[int] = []
        for wire in bonds:
            left, right = shapes[wire], shapes[wire + 1]
            counts.append(
                element_size * (math.prod(left) + math.prod(right))
                if self.state.owner(wire) == self.rank
                else 0
            )
            shapes[wire], shapes[wire + 1] = _canonical_qr_shapes(left, right)
        self.checkpoint_budget.reserve_run(counts)
        for wire in bonds:
            self._canonicalize_bond(wire)

    def _canonicalize_bond(self, left_qubit: int) -> None:
        """Sweep one planned bond, leaving the pair left-canonical."""

        left = self.global_shapes[left_qubit]
        right = self.global_shapes[left_qubit + 1]
        output_shapes = _canonical_qr_shapes(left, right)
        left_owner, right_owner = (
            self.state.owner(left_qubit),
            self.state.owner(left_qubit + 1),
        )
        sequence = 1_000_000 + len(self.records) * 2
        if left_owner != right_owner:
            if self.rank == right_owner:
                send_static_reverse_tensor(
                    self.state.local_tensors[left_qubit + 1],
                    destination=left_owner,
                    sequence=sequence,
                    shape=self.global_shapes[left_qubit + 1],
                )
            elif self.rank == left_owner:
                halo = receive_static_reverse_tensor(
                    next(iter(self.local_tensors.values())),
                    source=right_owner,
                    sequence=sequence,
                    shape=self.global_shapes[left_qubit + 1],
                )
        elif self.rank == left_owner:
            halo = self.state.local_tensors[left_qubit + 1]
        prospective = 0
        if self.rank == left_owner:
            prospective = tensor_nbytes(
                self.state.local_tensors[left_qubit]
            ) + tensor_nbytes(halo)
        # The QR sweep on a boundary bond is computed on its left owner and both
        # operands live only for the duration of the sweep.
        self.canonicalization_temporary_bytes += prospective
        if self.rank == left_owner:
            before_left = self.state.local_tensors[left_qubit].detach().clone()
            before_right = halo.detach().clone()
            with torch.no_grad():
                after_left, after_right = mps_qr_forward(before_left, before_right)
            self.state.local_tensors[left_qubit] = after_left
            if left_owner == right_owner:
                self.state.local_tensors[left_qubit + 1] = after_right
            self.payloads[len(self.records)] = _ReversePayload(
                "canonicalize_left", (before_left, before_right), None
            )
            if (after_left.shape, after_right.shape) != output_shapes:
                raise MPSReverseContractError(
                    "owner-local canonical QR shapes differ from the static MPS plan"
                )
        if left_owner != right_owner:
            if self.rank == left_owner:
                send_static_reverse_tensor(
                    after_right,
                    destination=right_owner,
                    sequence=sequence + 1,
                    shape=output_shapes[1],
                )
            elif self.rank == right_owner:
                self.state.local_tensors[left_qubit + 1] = (
                    receive_static_reverse_tensor(
                        self.state.local_tensors[left_qubit + 1],
                        source=left_owner,
                        sequence=sequence + 1,
                        shape=output_shapes[1],
                    )
                )
        self.global_shapes[left_qubit], self.global_shapes[left_qubit + 1] = (
            output_shapes
        )
        self.records.append(
            build_mps_reverse_tape_record(
                previous_records=self.previous_records,
                index=len(self.records),
                kind="canonicalize_left",
                qubits=(left_qubit, left_qubit + 1),
                compute_owner=left_owner,
                owner_ranks=tuple(sorted({left_owner, right_owner})),
                input_shapes=(left, right),
                output_shapes=output_shapes,
                split_info={"method": "qr", "discarded_weight": 0.0},
            )
        )


__all__ = ("ReverseTapeBuilder",)
