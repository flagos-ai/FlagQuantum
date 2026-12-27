"""PyTorch-native rank-local distributed statevector forward execution."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.runtime._env import env_int
from flagquantum.runtime.distributed.scope_state import (
    _group_global_rank,
)
from flagquantum.simulation.kernels.dispatch import (
    _load_cataloged_kernel,
    _load_cataloged_tensor_kernel,
)
from flagquantum.simulation.statevector.diagonal_matrix_dispatch import (
    _apply_diagonal_matrix,
)

from ....simulation.statevector.index_basis import (
    _basis_indices_for_wires,
    _basis_offset,
    _wire_mask,
    _zero_basis_local_indices,
)
from ....simulation.statevector.operations import (
    _apply_diagonal_gate_eager,
    _apply_local_gate_eager,
    _apply_matrix,
    _apply_sharded_diagonal,
    _can_update_pair_in_place,
    _combine_controlled_target_,
    _combine_gate_basis_blocks_eager,
    _combine_rank_pair_gate_eager,
    _combine_rank_pair_in_place,
    _combine_target_sectors_,
    _scale_inactive_control_,
)
from .control_subspace_dispatch import _triton_control_subspace_tensor_decisions
from .environment import mode
from .errors import FullStateMaterializationError as FullStateMaterializationError
from .forward_layout import (
    communication_aware_qubit_layout as communication_aware_qubit_layout,
)
from .forward_models import (
    StatevectorExchangeWorkspace as StatevectorExchangeWorkspace,
)
from .forward_models import (
    TorchDistributedStatevectorResult as TorchDistributedStatevectorResult,
)
from .kernel_dispatch import KernelDecision, KernelDispatchEvidence
from .local_gate_dispatch import (
    _flat_local_address_supported,
    _triton_local_1q_decision,
)
from .models import DistributedStatevectorPlan, StatevectorShardState


def _runtime_index_validation_enabled() -> bool:
    return os.getenv("FQ_STATEVECTOR_VALIDATE_INDICES", "0").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _single_process_cpu_direct_enabled() -> bool:
    """Use native local layouts instead of distributed gather kernels on one CPU."""

    raw = os.getenv(
        "FQ_STATEVECTOR_CPU_DIRECT_LOCAL",
        os.getenv("FQ_STATEVECTOR_ADJOINT_CPU_DIRECT", "1"),
    )
    return raw.strip().lower() not in {"0", "false", "off", "no"}


def _local_block_fusion_enabled() -> bool:
    if mode() == "portable":
        return False
    return os.getenv("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION", "1").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _local_block_fusion_width() -> int:
    value = env_int("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION_WIDTH", 3)
    if value not in {2, 3, 4}:
        raise ValueError("FQ_STATEVECTOR_LOCAL_BLOCK_FUSION_WIDTH must be 2, 3, or 4")
    return value


def _cross_shard_cx_packing_enabled() -> bool:
    return os.getenv("FQ_STATEVECTOR_CROSS_SHARD_CX_PACK", "1").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _ket_checkpoint_mode() -> str:
    value = (
        os.getenv("FQ_STATEVECTOR_INTER_NODE_KET_CHECKPOINTS", "inter_node")
        .strip()
        .lower()
    )
    if value in {"0", "false", "off", "no"}:
        return "off"
    if value in {"all", "inter_node"}:
        return value
    return "inter_node"


def _basis_owner_rank(
    plan: DistributedStatevectorPlan,
    rank: int,
    qubits: Sequence[int],
    basis: int,
) -> int:
    """Resolve a gate-basis owner from static rank-address bits."""

    qubits = tuple(qubits)
    owner = int(rank)
    width = len(qubits)
    for position, qubit in enumerate(qubits):
        if qubit not in plan.sharded_qubits:
            continue
        rank_mask = 1 << (
            len(plan.sharded_qubits) - plan.sharded_qubits.index(int(qubit)) - 1
        )
        bit = (int(basis) >> (width - position - 1)) & 1
        owner = (owner & ~rank_mask) | (bit * rank_mask)
    return owner


def _storage_global_indices(
    shard_state: StatevectorShardState,
    start: int,
    end: int,
    *,
    plan: DistributedStatevectorPlan,
) -> torch.Tensor:
    if shard_state.global_indices.numel():
        return shard_state.global_indices[start:end]
    local = torch.arange(
        start, end, dtype=torch.long, device=shard_state.amplitudes.device
    )
    if plan.distribution == "qubit_address_sharded":
        return (local << len(plan.sharded_qubits)) | shard_state.rank
    return local + shard_state.shard.amplitude_start


def _owner_and_local(
    global_indices: torch.Tensor, *, plan: DistributedStatevectorPlan
) -> tuple[torch.Tensor, torch.Tensor]:
    if plan.distribution == "qubit_address_sharded":
        rank_mask = plan.world_size - 1
        return global_indices & rank_mask, global_indices >> len(plan.sharded_qubits)
    local_count = plan.shards[0].local_amplitudes
    return global_indices // local_count, global_indices.remainder(local_count)


def _unwrapped_functorch_tensor(value: torch.Tensor) -> torch.Tensor:
    """Return the concrete tensor behind a possible functorch wrapper."""

    functorch = getattr(torch._C, "_functorch", None)
    is_wrapped = getattr(functorch, "is_functorch_wrapped_tensor", None)
    get_unwrapped = getattr(functorch, "get_unwrapped", None)
    current = value
    if not callable(is_wrapped) or not callable(get_unwrapped):
        return current
    while is_wrapped(current):
        previous = current
        current = get_unwrapped(current)
        if not isinstance(current, torch.Tensor) or current is previous:
            raise RuntimeError(
                "functorch wrapper did not unwrap to a tensor while "
                "accounting for exchange scratch"
            )
    return current


def _independent_tensor_bytes(tensor: torch.Tensor, owner: torch.Tensor) -> int:
    """Return tensor bytes only when it does not alias the owner's storage."""

    unwrapped_tensor = _unwrapped_functorch_tensor(tensor)
    unwrapped_owner = _unwrapped_functorch_tensor(owner)
    if (
        unwrapped_tensor.untyped_storage().data_ptr()
        == unwrapped_owner.untyped_storage().data_ptr()
    ):
        return 0
    return int(tensor.numel() * tensor.element_size())


def _wait_for_exchange(request: Any, device: torch.device) -> None:
    """Wait through a route whose stream-ordering semantics are verified."""

    if device.type == "cuda" and hasattr(request, "block_current_stream"):
        request.block_current_stream()
        return
    request.wait()


def _seeded_output(
    amplitudes: torch.Tensor, output: torch.Tensor | None
) -> torch.Tensor:
    """Return the buffer a partially-covering gate writes, seeded with its input.

    Both a rank-local gate and an exchange gate touch every amplitude they own,
    so their output buffer can be the input buffer itself. A gate that leaves
    some amplitudes alone still needs the untouched values present, which is
    what the seed provides, and a separate buffer keeps them.
    """

    if output is None:
        return amplitudes.clone()
    if (
        _unwrapped_functorch_tensor(output).data_ptr()
        != _unwrapped_functorch_tensor(amplitudes).data_ptr()
    ):
        output.copy_(amplitudes)
    return output


def _vectorized_local_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    output: torch.Tensor | None = None,
    local_1q: KernelDecision | None = None,
    kernel_dispatch_evidence: KernelDispatchEvidence | None = None,
) -> tuple[StatevectorShardState, int]:
    """Apply owned outputs in tensor chunks without amplitude Python loops."""

    qubits = tuple(int(qubit) for qubit in qubits)
    gate_dim = 2 ** len(qubits)
    matrix = matrix.to(shard_state.amplitudes)
    rank_bits = len(plan.sharded_qubits)
    triton_runtime_supported = bool(
        gate_dim == 2 and shard_state.amplitudes.is_contiguous()
    )
    triton_decision = local_1q or _triton_local_1q_decision(
        runtime_supported=triton_runtime_supported,
        device_type=shard_state.amplitudes.device.type,
        dtype=str(shard_state.amplitudes.dtype).removeprefix("torch."),
        addressable=_flat_local_address_supported(shard_state.amplitudes),
        shape=(
            int(shard_state.amplitudes.shape[0]),
            int(shard_state.amplitudes.shape[1]),
        ),
    )
    if gate_dim == 2 and kernel_dispatch_evidence is not None:
        kernel_dispatch_evidence.record(triton_decision)
    if (
        plan.world_size == 1
        and shard_state.amplitudes.device.type == "cpu"
        and _single_process_cpu_direct_enabled()
    ):
        amplitudes = _apply_matrix(
            shard_state.amplitudes, matrix, qubits, plan.n_qubits
        )
        if output is not None:
            output.copy_(amplitudes)
            amplitudes = output
        return (
            replace(shard_state, amplitudes=amplitudes),
            amplitudes.numel() * amplitudes.element_size(),
        )
    if gate_dim == 2 and triton_decision.accelerated:
        apply_local_1q = _load_cataloged_tensor_kernel(
            triton_decision.require_implementation()
        )

        bit_position = plan.n_qubits - qubits[0] - 1 - rank_bits
        amplitudes = apply_local_1q(
            shard_state.amplitudes,
            matrix,
            bit_position=bit_position,
            output=output,
        )
        output_bytes = amplitudes.numel() * amplitudes.element_size()
        return (
            StatevectorShardState(
                rank=shard_state.rank,
                shard=shard_state.shard,
                amplitudes=amplitudes,
                global_indices=shard_state.global_indices,
            ),
            output_bytes,
        )
    amplitudes, peak = _apply_local_gate_eager(
        shard_state.amplitudes,
        matrix,
        qubits,
        n_wires=plan.n_qubits,
        rank_bits=rank_bits,
        chunk_amplitudes=chunk_amplitudes,
        output=output,
        validate_indices=_runtime_index_validation_enabled(),
    )
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=amplitudes,
            global_indices=shard_state.global_indices,
        ),
        peak,
    )


def _vectorized_local_cx_gate(
    shard_state: StatevectorShardState,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    decision: KernelDecision,
    output: torch.Tensor | None = None,
) -> tuple[StatevectorShardState, int]:
    """Apply a fully local CNOT with no basis-index or matrix temporaries."""

    apply_local_cx = _load_cataloged_tensor_kernel(decision.require_implementation())

    control, target = (int(qubit) for qubit in qubits)
    rank_bits = len(plan.sharded_qubits)
    result = torch.empty_like(shard_state.amplitudes) if output is None else output
    if result.data_ptr() != shard_state.amplitudes.data_ptr():
        result.copy_(shard_state.amplitudes)
    apply_local_cx(
        result,
        control_bit_position=plan.n_qubits - control - 1 - rank_bits,
        target_bit_position=plan.n_qubits - target - 1 - rank_bits,
    )
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=result,
            global_indices=shard_state.global_indices,
        ),
        result.numel() * result.element_size(),
    )


def _vectorized_local_diagonal_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    output: torch.Tensor | None = None,
) -> tuple[StatevectorShardState, int]:
    """Apply a diagonal gate rank-locally, including on sharded address bits."""

    if (
        plan.world_size == 1
        and shard_state.amplitudes.device.type == "cpu"
        and _single_process_cpu_direct_enabled()
    ):
        amplitudes = _apply_diagonal_matrix(
            shard_state.amplitudes, matrix, qubits, plan.n_qubits
        )
        if output is not None:
            output.copy_(amplitudes)
            amplitudes = output
        return (
            replace(shard_state, amplitudes=amplitudes),
            amplitudes.numel() * amplitudes.element_size(),
        )

    diagonal = torch.diagonal(matrix.to(shard_state.amplitudes), dim1=-2, dim2=-1)
    if (
        plan.distribution == "qubit_address_sharded"
        and shard_state.amplitudes.device.type in {"cpu", "cuda"}
        and shard_state.amplitudes.is_contiguous()
        and (output is None or output.is_contiguous())
        and len(qubits) == len(set(qubits))
    ):
        amplitudes = _apply_sharded_diagonal(
            shard_state.amplitudes,
            diagonal,
            qubits,
            n_qubits=plan.n_qubits,
            rank_bits=len(plan.sharded_qubits),
            rank=shard_state.rank,
            output=output,
        )
        return (
            replace(shard_state, amplitudes=amplitudes),
            amplitudes.numel() * amplitudes.element_size(),
        )
    out = torch.empty_like(shard_state.amplitudes) if output is None else output
    output_bytes = out.numel() * out.element_size()
    peak = output_bytes
    local_count = shard_state.shard.local_amplitudes
    for start in range(0, local_count, chunk_amplitudes):
        end = min(local_count, start + chunk_amplitudes)
        global_indices = _storage_global_indices(shard_state, start, end, plan=plan)
        _, factor_bytes = _apply_diagonal_gate_eager(
            shard_state.amplitudes[:, start:end],
            diagonal,
            global_indices,
            qubits,
            n_wires=plan.n_qubits,
            output=out[:, start:end],
        )
        peak = max(peak, output_bytes + factor_bytes)
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=out,
            global_indices=shard_state.global_indices,
        ),
        peak,
    )


def _swap_tiles(view: torch.Tensor, limit: int) -> Iterator[torch.Tensor]:
    """Partition the selected sector into disjoint send/receive views."""
    stride = view.shape[-1]
    if stride <= limit:
        rows = limit // stride
        for start in range(0, view.shape[1], rows):
            yield view[:, start : start + rows]
    else:
        for row in range(view.shape[1]):
            for start in range(0, stride, limit):
                yield view[:, row : row + 1, start : start + limit]


def _post_peer_pair(
    send: torch.Tensor,
    receive: torch.Tensor,
    peer: int,
    group: Any | None,
    tag: int,
    workspace: StatevectorExchangeWorkspace | None,
) -> list[Any]:
    """Post a matched pair, including when only a subset of Gloo ranks participates."""
    if workspace is not None and workspace.direct_gloo:
        return [
            dist.isend(send, dst=peer, group=group, tag=tag),
            dist.irecv(receive, src=peer, group=group, tag=tag),
        ]
    operations = [
        dist.P2POp(dist.isend, send, peer, group, tag),
        dist.P2POp(dist.irecv, receive, peer, group, tag),
    ]
    return list(dist.batch_isend_irecv(operations))


def _exchange_swap_sectors(
    state: StatevectorShardState,
    qubits: tuple[int, ...],
    *,
    plan: DistributedStatevectorPlan,
    workspace: StatevectorExchangeWorkspace,
    chunk_amplitudes: int,
    process_group: Any | None,
    pipeline: bool,
) -> tuple[int, int, int]:
    """Exchange only SWAP entries whose two address bits disagree."""
    from .layout import _local_bit_view

    amplitudes = state.amplitudes
    first, second = sorted(qubits)
    rank_mask = 1 << (plan.n_qubits - 1 - second)
    bit = int(bool(state.rank & rank_mask))
    peer = state.rank ^ rank_mask
    if first in plan.sharded_qubits:
        # Only called on Gloo. Equal-bit ranks have no point-to-point work.
        other_mask = 1 << (plan.n_qubits - 1 - first)
        if int(bool(state.rank & other_mask)) == bit:
            return 0, 0, amplitudes.nbytes + workspace.reserved_bytes
        peer ^= other_mask
        selected = amplitudes.unsqueeze(1)
    else:
        selected = _local_bit_view(
            amplitudes,
            bit_position=plan.n_qubits - 1 - plan.rank_address_bits - first,
            bit_value=1 - bit,
        )
    global_peer = _group_global_rank(process_group, peer)
    pending: list[tuple[torch.Tensor, torch.Tensor, list[Any]]] = []

    def finish() -> None:
        target, incoming, requests = pending.pop(0)
        for request in requests:
            _wait_for_exchange(request, amplitudes.device)
        target.copy_(incoming)

    count = 0
    for index, tile in enumerate(_swap_tiles(selected, chunk_amplitudes)):
        slot = index % 2 if pipeline else 0
        if tile.is_contiguous():
            send = tile
            receive = workspace.acquire(tile, slot=slot)
        else:
            buffers = workspace.acquire(tile, slot=slot, leading_factor=2)
            send, receive = buffers.chunk(2)
            send.copy_(tile)
        requests = _post_peer_pair(
            send, receive, global_peer, process_group, index, workspace
        )
        pending.append((tile, receive, requests))
        workspace.record_peer_exchange(global_peer, tile.nbytes)
        count += 1
        if not pipeline or len(pending) == 2:
            finish()
    if pending:
        finish()
    if pipeline and count > 1:
        workspace.pipeline_prefetch_count += count - 1
        workspace.pipelined_gate_count += 1
        workspace.subgroup_pipelined_gate_count += 1
    return count, selected.nbytes, amplitudes.nbytes + workspace.reserved_bytes


def _vectorized_pair_exchange_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubit: int,
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    process_group: Any | None = None,
    workspace: StatevectorExchangeWorkspace | None = None,
    pipeline: bool = True,
    output: torch.Tensor | None = None,
    mixed: tuple[int, bool] | None = None,
    control_stride: int = 0,
    preserves_parity: bool = False,
) -> tuple[StatevectorShardState, int, int, int]:
    """Exchange one rank bit, optionally paired with an aligned local axis."""

    position = plan.sharded_qubits.index(int(qubit))
    rank_mask = 1 << (len(plan.sharded_qubits) - position - 1)
    peer = shard_state.rank ^ rank_mask
    global_peer = _group_global_rank(process_group, peer)
    rank_basis = (shard_state.rank >> (len(plan.sharded_qubits) - position - 1)) & 1
    matrix = matrix.to(shard_state.amplitudes)
    reuse_local = output is shard_state.amplitudes and _can_update_pair_in_place(
        shard_state.amplitudes, matrix
    )
    if control_stride and (not reuse_local or mixed is not None):
        raise ValueError("target-sector exchange requires owned, unmixed storage")
    if mixed is not None and not reuse_local:
        raise ValueError("mixed pair exchange requires an owned inference buffer")
    out = torch.empty_like(shard_state.amplitudes) if output is None else output
    output_bytes = out.numel() * out.element_size()
    local_count = shard_state.shard.local_amplitudes
    communication_count = communication_bytes = peak = 0
    # A high local bit can separate paired inputs by half a shard. Pack
    # matching runs in one slot instead of rounding the chunk up to a shard.
    stride = mixed[0] if mixed and 2 * mixed[0] > chunk_amplitudes else 0
    if stride:
        # The smallest viable tile holds one pair in each direction.
        pipeline = pipeline and workspace is not None and chunk_amplitudes >= 2
        if workspace is None:
            workspace = StatevectorExchangeWorkspace()
        width = max(1, chunk_amplitudes // 2)
        runs = (stride + width - 1) // width
        chunk_count = (local_count // (2 * stride)) * runs
    else:
        chunk_count = (local_count + chunk_amplitudes - 1) // chunk_amplitudes

    def post(
        chunk_index: int,
    ) -> tuple[int, int, torch.Tensor, torch.Tensor, list[Any], int]:
        slot = chunk_index % 2 if pipeline else 0
        if stride:
            pair, run = divmod(chunk_index, runs)
            base = pair * 2 * stride
            start = base + run * width
            end = min(start + width, base + stride)
            zero = out[:, start:end]
            assert workspace is not None
            buffers = workspace.acquire(zero, slot=slot, leading_factor=4)
            local, remote = buffers.view(2, zero.shape[0], -1).unbind(0)
            local[:, : end - start].copy_(zero)
            local[:, end - start :].copy_(out[:, start + stride : end + stride])
        else:
            start = chunk_index * chunk_amplitudes
            end = min(start + chunk_amplitudes, local_count)
            local = shard_state.amplitudes[:, start:end].contiguous()
        if plan.world_size == 2 and mixed is None and not control_stride:
            gathered = (
                workspace.acquire(
                    local,
                    slot=slot,
                    leading_factor=2,
                )
                if workspace is not None
                else torch.empty(
                    (local.shape[0] * 2, *local.shape[1:]),
                    dtype=local.dtype,
                    device=local.device,
                )
            )
            all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            request = all_gather(gathered, local, group=process_group, async_op=True)
            bsz = local.shape[0]
            remote_start = (1 - shard_state.rank) * bsz
            remote = gathered[remote_start : remote_start + bsz]
            return (
                start,
                end,
                local,
                remote,
                [request],
                gathered.numel() * gathered.element_size(),
            )
        if not stride:
            remote = (
                workspace.acquire(local, slot=slot)
                if workspace is not None
                else torch.empty_like(local)
            )
        return (
            start,
            end,
            local,
            remote,
            _post_peer_pair(
                local, remote, global_peer, process_group, chunk_index, workspace
            ),
            remote.nbytes * (2 if stride else 1),
        )

    current = post(0)
    pipelined = pipeline and workspace is not None and chunk_count > 1
    if pipelined and workspace is not None:
        workspace.pipelined_gate_count += 1
        if mixed is not None:
            workspace.subgroup_pipelined_gate_count += 1
    for chunk_index in range(chunk_count):
        start, end, local, remote, requests, exchange_storage_bytes = current
        for request in requests:
            _wait_for_exchange(request, local.device)
        following = None
        if pipelined and workspace is not None and chunk_index + 1 < chunk_count:
            following = post(chunk_index + 1)
            workspace.pipeline_prefetch_count += 1
        # Both send and receive have completed for this disjoint chunk.
        packed_bytes = (
            0 if stride else _independent_tensor_bytes(local, shard_state.amplitudes)
        )
        if stride and mixed is not None:
            numeric_scratch_bytes = _combine_rank_pair_in_place(
                local,
                remote,
                matrix,
                rank_basis=rank_basis,
                mixed=(end - start, mixed[1]),
                preserves_parity=preserves_parity,
                destinations=(out[:, start:end], out[:, start + stride : end + stride]),
            )
        elif control_stride:
            _combine_target_sectors_(
                local,
                remote,
                matrix,
                rank_basis=rank_basis,
                start=start,
                stride=control_stride,
            )
            numeric_scratch_bytes = 0
            if packed_bytes:
                out[:, start:end].copy_(local)
        elif reuse_local:
            numeric_scratch_bytes = _combine_rank_pair_in_place(
                local,
                remote,
                matrix,
                rank_basis=rank_basis,
                mixed=mixed,
                preserves_parity=preserves_parity,
            )
            if packed_bytes:
                out[:, start:end].copy_(local)
        else:
            updated, numeric_scratch_bytes = _combine_rank_pair_gate_eager(
                local, remote, matrix, rank_basis=rank_basis
            )
            out[:, start:end] = updated
            del updated
        if following is not None and not stride:
            packed_bytes += _independent_tensor_bytes(
                following[2], shard_state.amplitudes
            )
        if workspace is not None:
            exchange_storage_bytes = workspace.reserved_bytes
        communication_count += 1
        sent_bytes = local.numel() * local.element_size()
        communication_bytes += sent_bytes
        if workspace is not None:
            workspace.record_peer_exchange(global_peer, sent_bytes)
        peak = max(
            peak,
            output_bytes
            + packed_bytes
            + exchange_storage_bytes
            + numeric_scratch_bytes,
        )
        if chunk_index + 1 < chunk_count:
            current = following if following is not None else post(chunk_index + 1)
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=out,
            global_indices=shard_state.global_indices,
        ),
        communication_count,
        communication_bytes,
        peak,
    )


def _vectorized_cross_shard_cx(
    shard_state: StatevectorShardState,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    controlled_matrix: torch.Tensor | None = None,
    scale_inactive: bool = False,
    chunk_amplitudes: int,
    process_group: Any | None = None,
    workspace: StatevectorExchangeWorkspace | None = None,
    output: torch.Tensor | None = None,
    kernel_dispatch_evidence: KernelDispatchEvidence | None = None,
) -> tuple[StatevectorShardState, int, int, int]:
    """Exchange the active half for CX or a controlled rank-target block."""

    control, target = (int(qubit) for qubit in qubits)
    control_sharded = control in plan.sharded_qubits
    target_sharded = target in plan.sharded_qubits
    if control_sharded == target_sharded:
        raise ValueError("cross-shard CX requires exactly one sharded qubit")

    if control_sharded:
        if controlled_matrix is not None:
            raise ValueError("packed controlled matrix requires a sharded target")
        position = plan.sharded_qubits.index(control)
        rank_shift = len(plan.sharded_qubits) - position - 1
        rank_control = (shard_state.rank >> rank_shift) & 1
        if rank_control == 0:
            amplitudes = _seeded_output(shard_state.amplitudes, output)
            return (
                replace(shard_state, amplitudes=amplitudes),
                0,
                0,
                (amplitudes.numel() * amplitudes.element_size()),
            )
        x_matrix = torch.tensor(
            ((0, 1), (1, 0)),
            dtype=shard_state.amplitudes.dtype,
            device=shard_state.amplitudes.device,
        )
        return_state, scratch = _vectorized_local_gate(
            shard_state,
            x_matrix,
            (target,),
            plan=plan,
            chunk_amplitudes=chunk_amplitudes,
            output=output,
            kernel_dispatch_evidence=kernel_dispatch_evidence,
        )
        return return_state, 0, 0, scratch

    position = plan.sharded_qubits.index(target)
    rank_shift = len(plan.sharded_qubits) - position - 1
    peer = shard_state.rank ^ (1 << rank_shift)
    global_peer = _group_global_rank(process_group, peer)
    out = _seeded_output(shard_state.amplitudes, output)
    output_bytes = out.numel() * out.element_size()
    rank_bits = len(plan.sharded_qubits)
    control_position = plan.n_qubits - control - 1 - rank_bits
    control_mask = 1 << control_position
    target_bit = (shard_state.rank >> rank_shift) & 1
    if controlled_matrix is not None and scale_inactive:
        _scale_inactive_control_(
            out, control_mask, controlled_matrix[target_bit, target_bit]
        )
    active_count = shard_state.shard.local_amplitudes // 2
    active_chunk = max(1, chunk_amplitudes)
    communication_count = communication_bytes = 0
    peak = output_bytes
    pack_decision, unpack_decision = _triton_control_subspace_tensor_decisions(
        shard_state.amplitudes,
        out,
    )
    pack_control_one = (
        _load_cataloged_tensor_kernel(pack_decision.require_implementation())
        if pack_decision.accelerated
        else None
    )
    unpack_control_one = (
        _load_cataloged_kernel(unpack_decision.require_implementation())
        if unpack_decision.accelerated
        else None
    )
    for chunk_index, start in enumerate(range(0, active_count, active_chunk)):
        end = min(active_count, start + active_chunk)
        sector = None
        if pack_control_one is not None:
            local = pack_control_one(
                shard_state.amplitudes,
                bit_position=control_position,
                compressed_start=start,
                compressed_end=end,
            )
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(pack_decision)
            indices = None
        elif (
            unpack_control_one is None
            and out.is_contiguous()
            and out is shard_state.amplitudes
            and start % control_mask == 0
            and end % control_mask == 0
        ):
            # Aligned compressed intervals cover complete control-one runs.
            # A view avoids allocating an integer index for each amplitude.
            sector = out.view(out.shape[0], -1, 2, control_mask)[
                :, start // control_mask : end // control_mask, 1, :
            ]
            local = sector.contiguous().view(out.shape[0], -1)
            indices = None
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(pack_decision)
        else:
            indices = _zero_basis_local_indices(
                start,
                end,
                (control,),
                n_wires=plan.n_qubits,
                rank_bits=rank_bits,
                device=out.device,
            )
            indices |= control_mask
            local = shard_state.amplitudes[:, indices].contiguous()
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(pack_decision)
        remote = (
            workspace.acquire(local, slot=0)
            if workspace is not None
            else torch.empty_like(local)
        )
        requests = _post_peer_pair(
            local, remote, global_peer, process_group, chunk_index, workspace
        )
        for request in requests:
            _wait_for_exchange(request, local.device)
        if controlled_matrix is not None:
            _combine_controlled_target_(remote, local, controlled_matrix, target_bit)
        if sector is not None:
            sector.copy_(remote.view_as(sector))
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(unpack_decision)
        elif unpack_control_one is not None:
            unpack_control_one(
                remote,
                out,
                bit_position=control_position,
                compressed_start=start,
            )
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(unpack_decision)
        else:
            if indices is None:
                indices = _zero_basis_local_indices(
                    start,
                    end,
                    (control,),
                    n_wires=plan.n_qubits,
                    rank_bits=rank_bits,
                    device=out.device,
                )
                indices |= control_mask
            out[:, indices] = remote
            if kernel_dispatch_evidence is not None:
                kernel_dispatch_evidence.record(unpack_decision)
        communication_count += 1
        sent_bytes = local.numel() * local.element_size()
        communication_bytes += sent_bytes
        if workspace is not None:
            workspace.record_peer_exchange(global_peer, sent_bytes)
        peak = max(
            peak,
            output_bytes
            + _independent_tensor_bytes(local, out)
            + (workspace.reserved_bytes if workspace is not None else remote.nbytes)
            + (0 if indices is None else indices.numel() * indices.element_size()),
        )
    return (
        replace(shard_state, amplitudes=out),
        communication_count,
        communication_bytes,
        peak,
    )


def _vectorized_subgroup_exchange_gate(
    shard_state: StatevectorShardState,
    matrix: torch.Tensor,
    qubits: Sequence[int],
    *,
    plan: DistributedStatevectorPlan,
    chunk_amplitudes: int,
    process_group: Any | None = None,
    workspace: StatevectorExchangeWorkspace | None = None,
    pipeline: bool = True,
    output: torch.Tensor | None = None,
    preserves_control: bool = False,
    preserves_parity: bool = False,
    inactive_identity: bool = False,
    scale_inactive: bool = False,
    kernel_dispatch_evidence: KernelDispatchEvidence | None = None,
) -> tuple[StatevectorShardState, int, int, int]:
    """Apply a cross-shard gate using chunked subgroup exchange."""

    qubits = tuple(int(qubit) for qubit in qubits)
    sharded = tuple(qubit for qubit in qubits if qubit in plan.sharded_qubits)
    local_qubits = tuple(qubit for qubit in qubits if qubit not in plan.sharded_qubits)
    rank_masks = tuple(
        1 << (len(plan.sharded_qubits) - plan.sharded_qubits.index(qubit) - 1)
        for qubit in sharded
    )
    if (
        preserves_control
        and len(qubits) == 2
        and sharded == (qubits[1],)
        and output is shard_state.amplitudes
        and output.is_contiguous()
        and matrix.shape == (4, 4)
        and _can_update_pair_in_place(output, matrix)
        and _cross_shard_cx_packing_enabled()
        and not _runtime_index_validation_enabled()
    ):
        return _vectorized_cross_shard_cx(
            shard_state,
            qubits,
            plan=plan,
            controlled_matrix=matrix,
            scale_inactive=scale_inactive,
            chunk_amplitudes=chunk_amplitudes,
            process_group=process_group,
            workspace=workspace,
            output=output,
            kernel_dispatch_evidence=kernel_dispatch_evidence,
        )
    if preserves_control and len(sharded) == len(qubits) == 2:
        # Peers differ only in the target bit, so both skip or both post.
        # Keep full participation for batched transports, including NCCL.
        offset = 2 if shard_state.rank & rank_masks[0] else 0
        if (
            not offset
            and inactive_identity
            and workspace is not None
            and workspace.direct_gloo
            and output is shard_state.amplitudes
            and _can_update_pair_in_place(output, matrix)
        ):
            return shard_state, 0, 0, output.nbytes + workspace.reserved_bytes
        block = matrix[offset : offset + 2, offset : offset + 2]
        return _vectorized_pair_exchange_gate(
            shard_state,
            block,
            sharded[1],
            plan=plan,
            chunk_amplitudes=chunk_amplitudes,
            process_group=process_group,
            workspace=workspace,
            pipeline=pipeline,
            output=output,
        )
    peers = tuple(
        shard_state.rank
        ^ sum(mask for bit, mask in enumerate(rank_masks) if code & (1 << bit))
        for code in range(1, 2 ** len(rank_masks))
    )
    local_count = shard_state.shard.local_amplitudes
    gate_dim = 2 ** len(qubits)
    local_masks = tuple(
        _wire_mask(plan.n_qubits, qubit) >> len(plan.sharded_qubits)
        for qubit in local_qubits
    )
    alignment = 2 * max(local_masks) if local_masks else 1
    scratch_terms = len(peers) + gate_dim
    max_substate_chunk = max(1, (local_count * plan.world_size - 1) // scratch_terms)
    requested = min(chunk_amplitudes, max_substate_chunk)
    aligned = max(alignment, (requested // alignment) * alignment)
    if (
        len(sharded) == len(local_qubits) == 1
        and output is shard_state.amplitudes
        and plan.distribution == "qubit_address_sharded"
        and not _runtime_index_validation_enabled()
        and _can_update_pair_in_place(output, matrix)
    ):
        return _vectorized_pair_exchange_gate(
            shard_state,
            matrix,
            sharded[0],
            plan=plan,
            chunk_amplitudes=min(aligned, chunk_amplitudes),
            process_group=process_group,
            workspace=workspace,
            pipeline=pipeline,
            output=output,
            mixed=(local_masks[0], qubits[0] == sharded[0]),
            preserves_parity=preserves_parity,
        )
    chunk_amplitudes = aligned
    offsets = torch.tensor(
        [_basis_offset(plan.n_qubits, qubits, basis) for basis in range(gate_dim)],
        dtype=torch.long,
        device=shard_state.amplitudes.device,
    )
    rank_bits = len(plan.sharded_qubits)
    local_offsets = offsets >> rank_bits
    local_clear_mask = ~sum(
        _wire_mask(plan.n_qubits, qubit) >> rank_bits for qubit in local_qubits
    )
    clear_mask = ~sum(_wire_mask(plan.n_qubits, qubit) for qubit in qubits)
    matrix = matrix.to(shard_state.amplitudes)
    out = torch.empty_like(shard_state.amplitudes) if output is None else output
    output_bytes = out.numel() * out.element_size()
    communication_count = communication_bytes = peak = 0
    chunks = tuple(
        (start, min(local_count, start + chunk_amplitudes))
        for start in range(0, local_count, chunk_amplitudes)
    )

    def post(
        chunk_index: int,
    ) -> tuple[int, int, torch.Tensor, dict[int, torch.Tensor], list[Any]]:
        start, end = chunks[chunk_index]
        local = shard_state.amplitudes[:, start:end].contiguous()
        received = {
            peer: (
                workspace.acquire(
                    local,
                    slot=((chunk_index % 2) * len(peers) + slot if pipeline else slot),
                )
                if workspace is not None
                else torch.empty_like(local)
            )
            for slot, peer in enumerate(peers)
        }
        operations: list[dist.P2POp] = []
        for peer in peers:
            global_peer = _group_global_rank(process_group, peer)
            operations.extend(
                (
                    dist.P2POp(
                        dist.isend, local, global_peer, process_group, chunk_index
                    ),
                    dist.P2POp(
                        dist.irecv,
                        received[peer],
                        global_peer,
                        process_group,
                        chunk_index,
                    ),
                )
            )
        return (
            start,
            end,
            local,
            received,
            list(dist.batch_isend_irecv(operations)),
        )

    current = post(0)
    pipelined = pipeline and workspace is not None and len(chunks) > 1
    if pipelined and workspace is not None:
        workspace.pipelined_gate_count += 1
        workspace.subgroup_pipelined_gate_count += 1
    for chunk_index in range(len(chunks)):
        start, end, local, received, requests = current
        for request in requests:
            _wait_for_exchange(request, local.device)
        following = None
        if pipelined and workspace is not None and chunk_index + 1 < len(chunks):
            following = post(chunk_index + 1)
            workspace.pipeline_prefetch_count += 1
        sources = {shard_state.rank: local, **received}
        global_out = _storage_global_indices(shard_state, start, end, plan=plan)
        if plan.distribution == "qubit_address_sharded":
            local_out = torch.arange(
                start, end, dtype=torch.long, device=global_out.device
            )
            local_bases = local_out & local_clear_mask
            required = None
        else:
            local_bases = None
            required = (global_out & clear_mask)[:, None] | offsets[None, :]
        output_basis = _basis_indices_for_wires(
            global_out, n_wires=plan.n_qubits, wires=qubits
        )
        basis_inputs = []
        for basis in range(gate_dim):
            if local_bases is not None:
                local_required = local_bases | local_offsets[basis]
            else:
                assert required is not None
                _, local_required = _owner_and_local(required[:, basis], plan=plan)
            owner = _basis_owner_rank(plan, shard_state.rank, qubits, basis)
            local_required = local_required - start
            if _runtime_index_validation_enabled() and (
                int(local_required.min()) < 0
                or int(local_required.max()) >= end - start
            ):
                raise ValueError(
                    "exchange chunk is not aligned to the gate's local qubits"
                )
            basis_inputs.append(sources[owner][:, local_required])
        updated_output, numeric_scratch_bytes = _combine_gate_basis_blocks_eager(
            basis_inputs, matrix, output_basis
        )
        out[:, start:end] = updated_output
        communication_count += len(peers)
        sent_bytes = local.numel() * local.element_size()
        communication_bytes += len(peers) * sent_bytes
        if workspace is not None:
            for peer in peers:
                global_peer = _group_global_rank(process_group, peer)
                workspace.record_peer_exchange(global_peer, sent_bytes)
        peak = max(
            peak,
            output_bytes
            + _independent_tensor_bytes(local, shard_state.amplitudes)
            + sum(value.numel() * value.element_size() for value in received.values())
            + numeric_scratch_bytes,
        )
        if chunk_index + 1 < len(chunks):
            current = following if following is not None else post(chunk_index + 1)
    return (
        StatevectorShardState(
            rank=shard_state.rank,
            shard=shard_state.shard,
            amplitudes=out,
            global_indices=shard_state.global_indices,
        ),
        communication_count,
        communication_bytes,
        peak,
    )
