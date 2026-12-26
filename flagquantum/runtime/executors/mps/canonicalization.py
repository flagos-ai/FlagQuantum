"""Cross-rank canonicalization for rank-owned PyTorch MPS states."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from ....simulation.mps.canonical_chain import (
    chain_enabled,
    try_canonical_chain,
)
from ....simulation.mps.canonicalization import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
    factor_left_canonical_site,
    factor_right_canonical_site,
    local_mixed_canonical_residual,
    mps_center_norms,
)
from ....simulation.mps.rank_local import tensor_nbytes
from ...distributed.scope_state import _group_global_rank
from .p2p_transport import TORCH_DISTRIBUTED_P2P, MPSTensorTransport

if TYPE_CHECKING:
    from .state import RankOwnedMPSState


@dataclass(frozen=True)
class MPSCanonicalizationMetrics:
    center: int
    residual: float
    state_norms: tuple[float, ...]
    messages_by_rank: tuple[int, ...]
    bytes_by_rank: tuple[int, ...]
    temporary_bytes_by_rank: tuple[int, ...]


def _owner(state: RankOwnedMPSState, wire: int) -> int:
    return state.owner(wire)


def _reference(state: RankOwnedMPSState) -> torch.Tensor:
    return next(iter(state.local_tensors.values()))


def _left_step(
    state: RankOwnedMPSState,
    wire: int,
    *,
    transport: MPSTensorTransport,
    ready: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[int, int, int]:
    left_owner, right_owner = _owner(state, wire), _owner(state, wire + 1)
    messages = communicated = temporary = 0
    if state.rank == left_owner:
        tensor = state.local_tensors[wire]
        canonical, transfer = (
            factor_left_canonical_site(tensor) if ready is None else ready
        )
        state.local_tensors[wire] = canonical
        temporary = tensor_nbytes(canonical) + tensor_nbytes(transfer)
        if left_owner == right_owner:
            right = state.local_tensors[wire + 1]
            updated = absorb_left_canonical_transfer(transfer, right)
            state.local_tensors[wire + 1] = updated
            temporary += tensor_nbytes(updated)
        else:
            transport.send(transfer.unsqueeze(-1), dst=right_owner)
            messages = 1
            communicated = tensor_nbytes(transfer)
    elif state.rank == right_owner:
        right = state.local_tensors[wire + 1]
        transfer = transport.receive(src=left_owner, reference=right).squeeze(-1)
        updated = absorb_left_canonical_transfer(transfer, right)
        state.local_tensors[wire + 1] = updated
        messages = 1
        communicated = tensor_nbytes(transfer)
        temporary = tensor_nbytes(transfer) + tensor_nbytes(updated)
    return messages, communicated, temporary


def _right_step(
    state: RankOwnedMPSState,
    wire: int,
    *,
    transport: MPSTensorTransport,
    ready: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[int, int, int]:
    left_owner, right_owner = _owner(state, wire - 1), _owner(state, wire)
    messages = communicated = temporary = 0
    if state.rank == right_owner:
        tensor = state.local_tensors[wire]
        transfer, canonical = (
            factor_right_canonical_site(tensor)
            if ready is None
            else (ready[1], ready[0])
        )
        state.local_tensors[wire] = canonical
        temporary = tensor_nbytes(canonical) + tensor_nbytes(transfer)
        if left_owner == right_owner:
            left = state.local_tensors[wire - 1]
            updated = absorb_right_canonical_transfer(left, transfer)
            state.local_tensors[wire - 1] = updated
            temporary += tensor_nbytes(updated)
        else:
            transport.send(transfer.unsqueeze(-1), dst=left_owner)
            messages = 1
            communicated = tensor_nbytes(transfer)
    elif state.rank == left_owner:
        left = state.local_tensors[wire - 1]
        transfer = transport.receive(src=right_owner, reference=left).squeeze(-1)
        updated = absorb_right_canonical_transfer(left, transfer)
        state.local_tensors[wire - 1] = updated
        messages = 1
        communicated = tensor_nbytes(transfer)
        temporary = tensor_nbytes(transfer) + tensor_nbytes(updated)
    return messages, communicated, temporary


def _local_steps(
    state: RankOwnedMPSState,
    qubits: range,
    *,
    right: bool,
    grouped: bool,
) -> Iterator[tuple[int, tuple[torch.Tensor, torch.Tensor] | None, int]]:
    """Yield sweep steps, replacing supported local runs with one chain."""

    if not grouped:
        for wire in qubits:
            yield wire, None, 0
        return
    local = state.local_tensors
    offset = 0
    selected = tuple(qubits)
    while offset < len(selected):
        first = selected[offset]
        if first not in local:
            yield first, None, 0
            offset += 1
            continue
        run = []
        for wire in selected[offset : offset + 8]:
            tensor = local.get(wire)
            if tensor is None or tensor.shape != (1, 64, 2, 64):
                break
            run.append(wire)
        result = (
            try_canonical_chain([local[wire] for wire in run], right=right)
            if len(run) >= 2
            else None
        )
        if result is None:
            for wire in run or [first]:
                yield wire, None, 0
            offset += max(1, len(run))
            continue
        for wire, site in zip(run[:-1], result.sites[:-1], strict=True):
            local[wire] = site
        extra = result.working_bytes
        yield run[-1], (result.sites[-1], result.transfer), extra
        offset += len(run)


def _local_mixed_residual(state: RankOwnedMPSState, center: int) -> float:
    residual = local_mixed_canonical_residual(state.local_tensors, center)
    dist.all_reduce(residual, op=dist.ReduceOp.MAX, group=state.process_group)
    return float(residual.cpu())


def canonicalize_rank_owned_mps(
    state: Any,
    *,
    center: int | None = None,
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
) -> MPSCanonicalizationMetrics:
    """Move a sharded MPS center using local QR and boundary transfer matrices."""

    target = state.n_qubits - 1 if center is None else int(center)
    if not 0 <= target < state.n_qubits:
        raise ValueError(f"canonical center must be in [0, {state.n_qubits - 1}]")
    local_messages = local_bytes = local_temporary = 0
    grouped = chain_enabled(_reference(state))
    for wire, ready, extra in _local_steps(
        state,
        range(state.n_qubits - 1),
        right=False,
        grouped=grouped,
    ):
        messages, byte_count, temporary = _left_step(
            state,
            wire,
            transport=transport,
            ready=ready,
        )
        local_messages += messages
        local_bytes += byte_count
        local_temporary = max(local_temporary, temporary + extra)
    for wire, ready, extra in _local_steps(
        state,
        range(state.n_qubits - 1, target, -1),
        right=True,
        grouped=grouped,
    ):
        messages, byte_count, temporary = _right_step(
            state,
            wire,
            transport=transport,
            ready=ready,
        )
        local_messages += messages
        local_bytes += byte_count
        local_temporary = max(local_temporary, temporary + extra)

    # Account for the metrics all-gather, norm broadcast and residual all-reduce.
    local_messages += 3
    local_bytes += 3 * torch.empty((), dtype=torch.int64).element_size()
    local_bytes += state.bsz * torch.empty((), dtype=torch.float64).element_size()
    local_bytes += torch.empty((), dtype=torch.float64).element_size()
    device = _reference(state).device
    # The three counters are host-known integers, so they are scaled onto the
    # device rather than written into a device vector field by field. The
    # gathered table is then read back once instead of three times per rank, so
    # the reporting this function does costs one device-to-host copy rather
    # than one per field per rank.
    counters = torch.stack(
        [
            torch.ones((), dtype=torch.int64, device=device) * local_messages,
            torch.ones((), dtype=torch.int64, device=device) * local_bytes,
            torch.ones((), dtype=torch.int64, device=device) * local_temporary,
        ]
    )
    gathered = [torch.zeros_like(counters) for _ in range(state.world_size)]
    dist.all_gather(gathered, counters, group=state.process_group)
    table = torch.stack(gathered).tolist()
    center_owner = _owner(state, target)
    if state.rank == center_owner:
        norms = mps_center_norms(state.local_tensors[target])
    else:
        norms = torch.empty(state.bsz, dtype=torch.float64, device=device)
    norms = norms.to(dtype=torch.float64)
    dist.broadcast(
        norms,
        src=_group_global_rank(state.process_group, center_owner),
        group=state.process_group,
    )
    return MPSCanonicalizationMetrics(
        center=target,
        residual=_local_mixed_residual(state, target),
        state_norms=tuple(float(value) for value in norms.cpu()),
        messages_by_rank=tuple(int(row[0]) for row in table),
        bytes_by_rank=tuple(int(row[1]) for row in table),
        temporary_bytes_by_rank=tuple(int(row[2]) for row in table),
    )


__all__ = [
    "MPSCanonicalizationMetrics",
    "canonicalize_rank_owned_mps",
]
