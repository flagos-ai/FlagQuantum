"""Cross-rank state exchange, collection, and MPS ownership rebalancing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import Instruction

from ....simulation.mps.rank_local import (
    apply_two_mps_tensors_with_info as _apply_two_mps_tensors_with_info,
)
from ....simulation.mps.rank_local import (
    tensor_nbytes as _tensor_nbytes,
)
from .p2p_transport import TORCH_DISTRIBUTED_P2P, MPSTensorTransport
from .state import RankOwnedMPSState, _owner, _weighted_ownership


@dataclass(frozen=True, slots=True)
class _BoundaryGateWork:
    position: int
    matrix: torch.Tensor | None
    left_wire: int
    right_wire: int
    left_rank: int
    right_rank: int
    reverse: bool


def apply_rank_boundary_gate(
    state: RankOwnedMPSState,
    instruction: Instruction,
    matrix: torch.Tensor,
    *,
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
) -> tuple[int, int, dict[str, Any] | None]:
    """Execute one adjacent two-site gate whose tensors have different owners."""
    first, second = (int(wire) for wire in instruction.wires)
    left_wire, right_wire = sorted((first, second))
    left_rank = state.owner(left_wire)
    right_rank = state.owner(right_wire)
    reference = next(iter(state.local_tensors.values()))
    sent_bytes = 0
    record = None
    if state.rank == right_rank:
        right = state.local_tensors[right_wire]
        sent_bytes += _tensor_nbytes(right)
        transport.send(right, dst=left_rank)
        updated = transport.receive(src=left_rank, reference=right)
        state.local_tensors[right_wire] = updated
        sent_bytes += _tensor_nbytes(updated)
    elif state.rank == left_rank:
        left = state.local_tensors[left_wire]
        right = transport.receive(src=right_rank, reference=reference)
        received_bytes = _tensor_nbytes(right)
        left, right, split_info = _apply_two_mps_tensors_with_info(
            left,
            right,
            matrix,
            state.config,
            reverse=first > second,
        )
        state.local_tensors[left_wire] = left
        record = {
            **dict(split_info),
            "bond": left_wire,
            "source": "rank_boundary_gate",
        }
        transport.send(right, dst=right_rank)
        sent_bytes += received_bytes + _tensor_nbytes(right)
    messages = 2 if state.rank in {left_rank, right_rank} else 0
    return messages, sent_bytes, record


def apply_rank_boundary_gate_batch(
    state: RankOwnedMPSState,
    gates: Sequence[tuple[Instruction, torch.Tensor | None]],
    *,
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
) -> tuple[int, int, tuple[dict[str, Any], ...]]:
    """Run disjoint boundary gates through pipelined two-phase exchanges.

    A rank may own sites on both sides of two gates in this batch. It first
    enqueues every right-hand tensor it must send, then receives and factors
    all gates for which it owns the left site, enqueues their updated right
    tensors, and finally receives the updates for its right-owned sites.
    Requiring pairwise-disjoint sites keeps every factorization on the same
    original tensor pair. The transport must permit sends to return before a
    matching receive is posted, which makes the rank-local ordering
    deadlock-free and preserves FIFO traffic on each directed peer link.
    """

    normalized = tuple(gates)
    if not normalized:
        return 0, 0, ()
    if not bool(getattr(transport, "supports_pipelined_boundary_batches", False)):
        raise ValueError(
            "pipelined boundary batches require nonblocking-send transport"
        )

    work: list[_BoundaryGateWork] = []
    used_wires: set[int] = set()
    used_pairs: set[tuple[int, int]] = set()
    for position, (instruction, matrix) in enumerate(normalized):
        wires = tuple(int(wire) for wire in instruction.wires)
        if len(wires) != 2:
            raise ValueError("rank boundary batches require two-site instructions")
        first, second = wires
        left_wire, right_wire = sorted((first, second))
        if left_wire + 1 != right_wire:
            raise ValueError("rank boundary batches require adjacent sites")
        left_rank = state.owner(left_wire)
        right_rank = state.owner(right_wire)
        if left_rank == right_rank:
            raise ValueError("rank boundary batches require different site owners")
        wire_set = {left_wire, right_wire}
        if not used_wires.isdisjoint(wire_set):
            raise ValueError(
                "a rank boundary batch cannot reuse a site across two gates"
            )
        pair = (left_rank, right_rank)
        if pair in used_pairs:
            raise ValueError(
                "a rank boundary batch cannot send twice on one directed peer link"
            )
        if state.rank == left_rank and not isinstance(matrix, torch.Tensor):
            raise ValueError(
                "the left-owning rank must supply every boundary gate matrix"
            )
        used_wires.update(wire_set)
        used_pairs.add(pair)
        work.append(
            _BoundaryGateWork(
                position=position,
                matrix=matrix,
                left_wire=left_wire,
                right_wire=right_wire,
                left_rank=left_rank,
                right_rank=right_rank,
                reverse=first > second,
            )
        )

    # Phase one: every right-owning rank enqueues its input before any rank
    # waits for one. Interior ranks therefore send to their left while their
    # right neighbour is also free to send, rather than blocking that neighbour.
    byte_count = 0
    for item in work:
        if state.rank == item.right_rank:
            right = state.local_tensors[item.right_wire]
            byte_count += _tensor_nbytes(right)
            transport.send(right, dst=item.left_rank)

    # Phase two: receive and factor every left-owned gate. These gates act on
    # pairwise-disjoint sites, so shared-rank work keeps its tensor pairing.
    received: dict[int, torch.Tensor] = {}
    for item in work:
        if state.rank == item.left_rank:
            received[item.position] = transport.receive(
                src=item.right_rank,
                reference=state.local_tensors[item.left_wire],
            )

    updated_right: dict[int, torch.Tensor] = {}
    records: list[dict[str, Any]] = []
    for item in work:
        if state.rank != item.left_rank:
            continue
        assert isinstance(item.matrix, torch.Tensor)
        right = received[item.position]
        left, transferred_right, split_info = _apply_two_mps_tensors_with_info(
            state.local_tensors[item.left_wire],
            right,
            item.matrix,
            state.config,
            reverse=item.reverse,
        )
        state.local_tensors[item.left_wire] = left
        updated_right[item.position] = transferred_right
        records.append(
            {
                **dict(split_info),
                "bond": item.left_wire,
                "source": "rank_boundary_gate",
            }
        )
        byte_count += _tensor_nbytes(right) + _tensor_nbytes(transferred_right)

    # Return every result before waiting for updates from this rank's left
    # neighbour. With nonblocking sends this closes the two-phase exchange.
    for item in work:
        if state.rank == item.left_rank:
            transport.send(updated_right[item.position], dst=item.right_rank)

    for item in work:
        if state.rank == item.right_rank:
            original = state.local_tensors[item.right_wire]
            updated = transport.receive(
                src=item.left_rank,
                reference=original,
            )
            state.local_tensors[item.right_wire] = updated
            byte_count += _tensor_nbytes(updated)

    messages = sum(
        2 for item in work if state.rank in {item.left_rank, item.right_rank}
    )
    return messages, byte_count, tuple(records)


def global_mps_tensor_bytes(state: RankOwnedMPSState) -> tuple[int, ...]:
    """Collect the current per-site tensor footprint on every rank."""
    reference = next(iter(state.local_tensors.values()))
    sizes = torch.zeros((state.n_qubits,), dtype=torch.int64, device=reference.device)
    one = torch.ones((), dtype=torch.int64, device=reference.device)
    for qubit, tensor in state.local_tensors.items():
        sizes[qubit] = one * _tensor_nbytes(tensor)
    dist.all_reduce(sizes, group=state.process_group)
    return tuple(int(value) for value in sizes.tolist())


def global_mps_bond_dimensions(state: RankOwnedMPSState) -> tuple[int, ...]:
    """Collect the current internal bond dimensions on every rank."""
    reference = next(iter(state.local_tensors.values()))
    dimensions = torch.zeros(
        (max(0, state.n_qubits - 1),), dtype=torch.int64, device=reference.device
    )
    one = torch.ones((), dtype=torch.int64, device=reference.device)
    for qubit, tensor in state.local_tensors.items():
        if qubit < state.n_qubits - 1:
            dimensions[qubit] = one * int(tensor.shape[3])
    dist.all_reduce(dimensions, group=state.process_group)
    return tuple(int(value) for value in dimensions.tolist())


def _mps_owner_lookup(
    ownership: tuple[tuple[int, ...], ...], n_qubits: int
) -> tuple[int, ...]:
    owners = [-1] * n_qubits
    for rank, qubits in enumerate(ownership):
        for qubit in qubits:
            owners[int(qubit)] = rank
    return tuple(owners)


def _mps_gate_rank_work(
    ownership: tuple[tuple[int, ...], ...],
    bond: int,
    site_bytes: tuple[int, ...],
    *,
    boundary_byte_cost: int = 1,
) -> tuple[int, ...]:
    """Estimate one two-site gate's work from the rank that owns each site."""
    owners = _mps_owner_lookup(ownership, len(site_bytes))
    work = [0] * len(ownership)
    left_rank = owners[bond]
    right_rank = owners[bond + 1]
    gate_work = int(site_bytes[bond]) + int(site_bytes[bond + 1])
    if left_rank == right_rank:
        work[left_rank] = gate_work
        return tuple(work)
    boundary_work = boundary_byte_cost * 2 * int(site_bytes[bond + 1])
    work[left_rank] = gate_work + boundary_work
    work[right_rank] = boundary_work
    return tuple(work)


def _mps_migration_rank_work(
    old: tuple[tuple[int, ...], ...],
    new: tuple[tuple[int, ...], ...],
    site_bytes: tuple[int, ...],
    *,
    byte_cost: int = 1,
) -> tuple[int, ...]:
    """Charge each migrated tensor to both its source and destination rank."""
    old_owners = _mps_owner_lookup(old, len(site_bytes))
    new_owners = _mps_owner_lookup(new, len(site_bytes))
    work = [0] * len(old)
    for qubit, (source, target) in enumerate(zip(old_owners, new_owners, strict=True)):
        if source == target:
            continue
        transfer_work = byte_cost * int(site_bytes[qubit])
        work[source] += transfer_work
        work[target] += transfer_work
    return tuple(work)


def _add_rank_work(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(before + delta for before, delta in zip(left, right, strict=True))


def _plan_mps_rebalance(
    instructions: Sequence[Instruction],
    *,
    n_qubits: int,
    world_size: int,
    batch_size: int,
    element_size: int,
    max_bond: int | None,
    cutoff: float,
    threshold: float,
) -> tuple[int, tuple[tuple[int, ...], ...]] | None:
    """Plan the best single migration from exact structural MPS shapes.

    With an untruncated split, every adjacent two-site gate sets the inner bond
    to ``min(2 * left_bond, 2 * right_bond, max_bond)``. The resulting tensor
    shapes are therefore known before execution and do not require a device
    collective or a host readback. The planner sums each rank's contraction
    and boundary work over the whole remaining circuit, adds the migration
    work, and chooses the checkpoint that minimizes the largest rank total.
    """
    if world_size <= 1 or cutoff != 0 or threshold == float("inf"):
        return None
    bonds = [
        min(int(wire) for wire in instruction.wires)
        for instruction in instructions
        if len(instruction.wires) == 2
    ]
    if len(bonds) < 2:
        return None
    initial_ownership = tuple(
        tuple(range(rank * n_qubits // world_size, (rank + 1) * n_qubits // world_size))
        for rank in range(world_size)
    )
    boundary_dimensions = [1] * (n_qubits + 1)
    gate_site_bytes: list[tuple[int, ...]] = []
    gate_bonds: list[int] = []
    for bond in bonds:
        inner = min(
            2 * boundary_dimensions[bond],
            2 * boundary_dimensions[bond + 2],
        )
        if max_bond is not None:
            inner = min(inner, int(max_bond))
        boundary_dimensions[bond + 1] = max(1, inner)
        gate_bonds.append(bond)
        gate_site_bytes.append(
            tuple(
                int(batch_size)
                * 2
                * int(element_size)
                * boundary_dimensions[site]
                * boundary_dimensions[site + 1]
                for site in range(n_qubits)
            )
        )

    initial_gate_work = tuple(
        _mps_gate_rank_work(initial_ownership, bond, sizes)
        for bond, sizes in zip(gate_bonds, gate_site_bytes, strict=True)
    )
    zero_work = tuple(0 for _ in range(world_size))
    prefix: list[tuple[int, ...]] = [zero_work]
    for work in initial_gate_work:
        prefix.append(_add_rank_work(prefix[-1], work))
    baseline_peak = max(prefix[-1])
    best: tuple[int, int, tuple[tuple[int, ...], ...]] | None = None
    for gate_index in range(1, len(gate_site_bytes)):
        site_bytes = gate_site_bytes[gate_index - 1]
        rank_bytes = tuple(
            sum(site_bytes[site] for site in owned) for owned in initial_ownership
        )
        positive = [value for value in rank_bytes if value > 0]
        if not positive or max(positive) / min(positive) < threshold:
            continue
        candidate = _weighted_ownership(site_bytes, world_size)
        if candidate == initial_ownership:
            continue
        suffix = zero_work
        for suffix_index in range(gate_index, len(gate_site_bytes)):
            suffix = _add_rank_work(
                suffix,
                _mps_gate_rank_work(
                    candidate,
                    gate_bonds[suffix_index],
                    gate_site_bytes[suffix_index],
                ),
            )
        migration = _mps_migration_rank_work(
            initial_ownership,
            candidate,
            site_bytes,
        )
        total = _add_rank_work(
            _add_rank_work(prefix[gate_index], suffix),
            migration,
        )
        peak = max(total)
        if peak < baseline_peak and (
            best is None or (peak, gate_index) < (best[0], best[1])
        ):
            best = (peak, gate_index, candidate)
    if best is None:
        return None
    return best[1], best[2]


def migrate_mps_partitions(
    state: RankOwnedMPSState,
    ownership: tuple[tuple[int, ...], ...],
    *,
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
) -> tuple[int, int]:
    """Move site tensors to a new validated ownership plan."""
    old = state.ownership
    reference = next(iter(state.local_tensors.values()))
    messages = byte_count = 0
    for wire in range(state.n_qubits):
        source = _owner(old, wire)
        target = _owner(ownership, wire)
        if source == target:
            continue
        if state.rank == source:
            tensor = state.local_tensors.pop(wire)
            byte_count += _tensor_nbytes(tensor)
            messages += 1
            transport.send(tensor, dst=target)
        elif state.rank == target:
            tensor = transport.receive(src=source, reference=reference)
            state.local_tensors[wire] = tensor
            byte_count += _tensor_nbytes(tensor)
            messages += 1
    state.ownership = ownership
    return messages, byte_count


def rebalance_mps_if_needed(
    state: RankOwnedMPSState,
    threshold: float,
    *,
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
) -> tuple[bool, int, int]:
    """Rebalance rank ownership when the measured byte ratio crosses a threshold."""
    if threshold == float("inf"):
        # No ratio can cross an infinite threshold, so the footprint collective
        # below could only ever return "do not migrate". The compiled site
        # kernel path requires exactly this threshold, because its buckets are
        # sized for the plan and must not move between ranks mid-layer; paying
        # for a collective per two-site gate to re-confirm that would be work
        # the configuration cannot act on.
        return False, 0, 0
    sizes = global_mps_tensor_bytes(state)
    rank_bytes = [sum(sizes[wire] for wire in wires) for wires in state.ownership]
    positive = [value for value in rank_bytes if value > 0]
    if not positive or max(positive) / min(positive) < threshold:
        return False, 0, 0
    ownership = _weighted_ownership(sizes, state.world_size)
    if ownership == state.ownership:
        return False, 0, 0
    messages, byte_count = migrate_mps_partitions(state, ownership, transport=transport)
    return True, messages, byte_count


__all__ = (
    "apply_rank_boundary_gate",
    "global_mps_bond_dimensions",
    "global_mps_tensor_bytes",
    "migrate_mps_partitions",
    "rebalance_mps_if_needed",
)
