"""Cross-rank state exchange, collection, and MPS ownership rebalancing."""

from __future__ import annotations

import struct
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite, prod
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.core.ir.circuit import Instruction

from ....simulation import matrices
from ....simulation.mps.parity import (
    factor_sector,
    merge_sectors,
    sector_diagnostics,
)
from ....simulation.mps.parity import ordered_parity_blocks as parity_blocks
from ....simulation.mps.rank_local import (
    _contract_pair_matrix,
    identity_gauge_site,
    identity_gauge_weight,
    instruction_matrix_for_mps,
)
from ....simulation.mps.rank_local import (
    apply_two_mps_tensors_with_info as _apply_two_mps_tensors_with_info,
)
from ....simulation.mps.rank_local import (
    tensor_nbytes as _tensor_nbytes,
)
from .canonicalization import _TruncationSweep
from .p2p_transport import (
    TORCH_DISTRIBUTED_P2P,
    MPSTensorTransport,
    _CappedGateTransport,
)
from .state import RankOwnedMPSState, _owner, _weighted_ownership, initial_mps_ownership
from .transport import _exchange_split_batch, _known_shape_p2p


@dataclass(frozen=True, slots=True)
class _BoundaryGateWork:
    position: int
    matrix: torch.Tensor | None
    left_wire: int
    right_wire: int
    left_rank: int
    right_rank: int
    reverse: bool


def _prefetch_context(
    transport: _CappedGateTransport | None,
    state: RankOwnedMPSState,
    sweep: _TruncationSweep | None,
    index: int,
    instructions: Sequence[Instruction],
    products: Mapping[int, int],
    migration: tuple[int, object] | None,
    pair_index: int,
    left: int,
) -> AbstractContextManager[None]:
    """Only prefetch at a settled center before a real exchange."""
    site = state.ownership[state.rank][-1] + 1
    if (
        transport is not None
        and not transport.share_splits
        and site < state.n_qubits
        and (
            sweep is None
            or (sweep.first == sweep.last == site - 1 and index + 1 not in products)
        )
        and index + 1 < len(instructions)
        and instructions[index + 1].wires in ((site - 1, site), (site, site - 1))
        and (migration is None or migration[0] != pair_index + 1)
    ):
        # Exact left gauges reverse the usual transfer direction.
        if (
            sweep is not None
            and sweep.cap >= 64
            and sweep.bonds[site - 1] <= sweep.bonds[site + 1]
            and 2 * sweep.bonds[site - 1] <= sweep.cap
        ):
            return nullcontext()
        return transport.prefetch(state.owner(site), site, state.local_tensors[left])
    return nullcontext()


def _one_way_split(
    state: RankOwnedMPSState,
    instruction: Instruction,
    matrix: torch.Tensor | None,
    transport: _CappedGateTransport,
) -> tuple[int, int, dict[str, Any] | None]:
    """Send the site whose owner can reconstruct its own output locally."""
    left, right = sorted(instruction.wires)
    left_owner, right_owner = state.owner(left), state.owner(right)
    if state.rank not in (left_owner, right_owner):
        return 0, 0, None
    send_left = transport.left_before[1] <= transport.before[3]
    sender, receiver = (left, right) if send_left else (right, left)
    local = state.local_tensors
    if sender in local:
        site = local[sender]
        if send_left:
            _known_shape_p2p(
                site.contiguous(),
                peer=right_owner,
                sending=True,
                process_group=state.process_group,
            )
        else:
            transport.send(site, dst=left_owner)
        local[sender] = identity_gauge_site(site, left=send_left)
    else:
        if send_left:
            site = local[right].new_empty(transport.left_before)
            _known_shape_p2p(
                site, peer=left_owner, sending=False, process_group=state.process_group
            )
        else:
            site = transport.receive(src=right_owner, reference=local[left])
        local[receiver] = identity_gauge_weight(
            instruction,
            site if send_left else local[left],
            local[right] if send_left else site,
            matrix,
        )
    # Keep the original report owner and ordering in either direction.
    record = None
    if state.rank == left_owner:
        rank = transport.after[1]
        record = dict(
            bond=left,
            source="rank_boundary_gate",
            rank=rank,
            original_rank=rank,
            discarded_weight=0.0,
            method="identity_left_gauge" if send_left else "identity_right_gauge",
        )
    return 1, _tensor_nbytes(site), record


def _shared_boundary_split(
    state: RankOwnedMPSState,
    instruction: Instruction,
    matrix: torch.Tensor,
    transport: _CappedGateTransport,
) -> tuple[int, int, dict[str, Any] | None]:
    """Factor half the samples on each owner, then restore site ownership."""
    left, right = sorted(instruction.wires)
    first = left in state.local_tensors
    site = left if first else right
    peer = state.owner(right if first else left)
    local = state.local_tensors[site]
    half = state.bsz // 2
    keep = slice(0, half) if first else slice(half, None)
    send = slice(half, None) if first else slice(0, half)
    other = transport.before if first else transport.left_before
    incoming = local.new_empty((half, *other[1:]))
    outgoing = local[send].contiguous()
    _exchange_split_batch(
        outgoing, incoming, peer=peer, first=first, process_group=state.process_group
    )
    size = outgoing.nbytes + incoming.nbytes
    a, b = (local[keep], incoming) if first else (incoming, local[keep])
    if matrix.ndim == 3 and matrix.shape[0] == state.bsz:
        matrix = matrix[keep]
    u, v, info = _apply_two_mps_tensors_with_info(
        a, b, matrix, state.config, reverse=instruction.wires[0] > instruction.wires[1]
    )
    del a, b, incoming
    # Zero cutoff and a fixed cap give both owners the same retained rank.
    # Merge the batch extrema, including the actual driver after a fallback.
    report = (
        torch.tensor(
            [
                info["discarded_weight"],
                info["singular_value_gap"],
                _DRIVERS.index(info.get("svd_driver")),
            ],
            dtype=torch.float64,
            device=local.device,
        )
        if not first
        else torch.empty(3, dtype=torch.float64, device=local.device)
    )
    mine, outgoing = (u, v) if first else (v, u)
    incoming = torch.empty_like(mine, memory_format=torch.contiguous_format)
    _exchange_split_batch(
        outgoing.contiguous(),
        incoming,
        peer=peer,
        first=first,
        process_group=state.process_group,
        diagnostics=report,
    )
    state.local_tensors[site] = torch.cat(
        (mine, incoming) if first else (incoming, mine)
    )
    size += outgoing.nbytes + incoming.nbytes + report.nbytes
    if not first:
        return 5, size, None
    weight, gap, driver = report.tolist()
    record: dict[str, Any] = {**info, "bond": left, "source": "rank_boundary_gate"}
    record["discarded_weight"] = max(weight, info["discarded_weight"])
    record["singular_value_gap"] = min(gap, info["singular_value_gap"])
    if _DRIVERS[int(driver)] != info.get("svd_driver"):
        record.pop("svd_driver", None)
    return 5, size, record


def _local_sector_work(
    state: RankOwnedMPSState,
    instruction: Instruction,
    index: int,
    order: torch.Tensor,
    rotations: dict[int, torch.Tensor],
    completed: dict[int, Mapping[str, Any]],
) -> tuple[int, int]:
    """Resolve a local projection with a single global rank budget.

    A singleton solves both sectors in order. With two ranks the second
    cut is local to rank one. Both ranks agree on the fallback before
    sending any block. The peer returns both factors and the spectrum
    because it owns neither site.
    """
    left = min(instruction.wires)
    k = order.numel() // 2
    owner = state.owner(left)
    here = state.rank == owner
    assist = state.world_size == 2
    peer = 1 - state.rank
    group = state.process_group
    driver = state.config.svd_driver
    sites = state.local_tensors
    blocks = None
    if here:
        ref = sites[left]
        matrix = rotations.get(index)
        if matrix is None:
            matrix = instruction_matrix_for_mps(
                instruction, bsz=1, device=ref.device, dtype=ref.dtype
            )
        pair = _contract_pair_matrix(
            ref, sites[left + 1], matrix, reverse=instruction.wires[0] > left
        )
        blocks = parity_blocks(
            pair, order, compressed="left" if left == k.bit_length() else "right"
        )
        del pair
    count = size = 0
    if assist:
        flag = order.new_tensor([int(blocks is not None)])
        _known_shape_p2p(flag, peer=peer, sending=here, process_group=group)
        if not flag.item():
            return 1, flag.nbytes
        remote = (
            blocks[1]
            if blocks is not None
            else next(iter(sites.values())).new_empty((k, k))
        )
        _known_shape_p2p(remote, peer=peer, sending=here, process_group=group)
        if not here:
            a, t, b, second = factor_sector(remote, driver)
            packet = torch.cat(
                (a.flatten(), b.flatten(), t, t.new_tensor([_DRIVERS.index(second)]))
            )
            _known_shape_p2p(packet, peer=peer, sending=True, process_group=group)
            return 3, flag.nbytes + remote.nbytes + packet.nbytes
        count = 3
        size = flag.nbytes + remote.nbytes
    if blocks is None:
        return 0, 0
    even, odd, rows, cols = blocks
    u, s, v, first = factor_sector(even, driver)
    if assist:
        packet = even.new_empty(2 * k * k + k + 1)
        _known_shape_p2p(packet, peer=peer, sending=False, process_group=group)
        size += packet.nbytes
        a, b, values = torch.split(packet, [k * k, k * k, k + 1])
        a, b = a.view(k, k), b.view(k, k)
        t = values[:-1].real
        second = _DRIVERS[int(values[-1].real.item())]
    else:
        a, t, b, second = factor_sector(odd, driver)
    sites[left], spectrum = merge_sectors(u, a, s, t, rows, left=True)
    sites[left + 1], _ = merge_sectors(v, b, s, t, cols, left=False)
    weight, gap = sector_diagnostics(spectrum, k)
    info: dict[str, Any] = dict(
        method="svd",
        rank=k,
        original_rank=2 * k,
        gradient_method="none",
        discarded_weight=weight,
        singular_value_gap=gap,
    )
    if first is not None and first == second:
        info["svd_driver"] = first
    completed[index] = info
    rotations.pop(index, None)
    return count, size


def _parity_boundary(
    state: RankOwnedMPSState,
    instruction: Instruction,
    matrix: torch.Tensor | None,
    transport: _CappedGateTransport,
    weights_left: bool,
    right_work: Callable[[], None] | None,
) -> tuple[int, int, dict[str, Any] | None]:
    """Solve one exact parity block per owner with a global truncation."""
    left, right = sorted(instruction.wires)
    first = state.rank == 0
    peer = 1 - state.rank
    order = transport.parity_order
    assert order is not None
    local = state.local_tensors
    group = state.process_group
    k = transport.cap
    reverse = instruction.wires[0] > instruction.wires[1]
    odd_chain = state.n_qubits % 2
    if first:
        assert matrix is not None
        other = transport.receive(src=peer, reference=local[left])
        pair = _contract_pair_matrix(local[left], other, matrix, reverse=reverse)
        blocks = parity_blocks(pair, order, compressed="right" if odd_chain else "")
        del pair
        flag = order.new_tensor([int(blocks is not None)])
        if odd_chain:
            flag = torch.cat((flag, blocks[3] if blocks is not None else order))
        _known_shape_p2p(flag, peer=peer, sending=True, process_group=group)
        size = other.nbytes + flag.nbytes
        if blocks is None:
            a, b, info = _apply_two_mps_tensors_with_info(
                local[left],
                other,
                matrix,
                state.config,
                reverse=reverse,
                weights_left=weights_left,
            )
            local[left] = a
            transport.send(b, dst=peer)
            return (
                3,
                size + b.nbytes,
                {**info, "bond": left, "source": "rank_boundary_gate"},
            )
        block, remote = blocks[:2]
        _known_shape_p2p(remote, peer=peer, sending=True, process_group=group)
    else:
        transport.send(local[right], dst=peer)
        flag = order.new_empty(1 + odd_chain * order.numel())
        _known_shape_p2p(flag, peer=peer, sending=False, process_group=group)
        size = local[right].nbytes + flag.nbytes
        if not flag[0].item():
            b = transport.receive(src=peer, reference=local[right])
            local[right] = b
            return 3, size + b.nbytes, None
        if odd_chain:
            order = flag[1:]
        block = local[right].new_empty((k, k))
        _known_shape_p2p(block, peer=peer, sending=False, process_group=group)
    # Factor B.T = Q R on descending cuts. B = R.T Q.T carries the
    # weights left and leaves orthonormal rows on the right.
    u, values, v, driver = factor_sector(
        block.mT if weights_left else block, state.config.svd_driver
    )
    if weights_left:
        u, v = v.mT, u.mT
    outgoing = torch.cat(((v if first else u).reshape(-1), values))
    incoming = torch.empty_like(outgoing)
    code = order.new_tensor([_DRIVERS.index(driver)])
    _exchange_split_batch(
        outgoing,
        incoming,
        peer=peer,
        first=first,
        process_group=group,
        diagnostics=code,
    )
    size += block.nbytes + outgoing.nbytes + incoming.nbytes + code.nbytes
    received = incoming[:-k].reshape(k, k)
    spectrum = incoming[-k:].real
    transport.parity_count += 1
    if not first:
        if right_work is not None:
            right_work()
        local[right], _ = merge_sectors(
            received, v, spectrum, values, order, left=False
        )
        return 6, size, None
    local[left], merged = merge_sectors(u, received, values, spectrum, order, left=True)
    weight, gap = sector_diagnostics(merged, k)
    record: dict[str, Any] = dict(
        bond=left,
        source="rank_boundary_gate",
        method="svd",
        rank=k,
        original_rank=2 * k,
        gradient_method="none",
        discarded_weight=weight,
        singular_value_gap=gap,
    )
    if driver is not None and _DRIVERS[int(code.item())] == driver:
        record["svd_driver"] = driver
    return 6, size, record


def apply_rank_boundary_gate(
    state: RankOwnedMPSState,
    instruction: Instruction,
    matrix: torch.Tensor | None,
    *,
    transport: MPSTensorTransport = TORCH_DISTRIBUTED_P2P,
    identity: bool = False,
    weights_left: bool = False,
    right_work: Callable[[], None] | None = None,
) -> tuple[int, int, dict[str, Any] | None]:
    """Execute one adjacent two-site gate whose tensors have different owners."""
    if (
        isinstance(transport, _CappedGateTransport)
        and transport.parity_order is not None
        and 2 * min(transport.left_before[1], transport.before[3]) > transport.cap
    ):
        return _parity_boundary(
            state, instruction, matrix, transport, weights_left, right_work
        )
    if isinstance(transport, _CappedGateTransport) and transport.shared_projection:
        assert matrix is not None
        return _shared_boundary_split(state, instruction, matrix, transport)
    if identity:
        assert isinstance(transport, _CappedGateTransport)
        return _one_way_split(state, instruction, matrix, transport)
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
        if right_work is not None:
            right_work()
        updated = transport.receive(src=left_rank, reference=right)
        state.local_tensors[right_wire] = updated
        sent_bytes += _tensor_nbytes(updated)
    elif state.rank == left_rank:
        if matrix is None:
            raise ValueError("left owner requires a boundary gate matrix")
        left = state.local_tensors[left_wire]
        right = transport.receive(src=right_rank, reference=reference)
        received_bytes = _tensor_nbytes(right)
        left, right, split_info = _apply_two_mps_tensors_with_info(
            left,
            right,
            matrix,
            state.config,
            reverse=first > second,
            weights_left=weights_left,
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


def _reduce_accounting(state: RankOwnedMPSState, values: list[int]) -> tuple[int, ...]:
    """Stage host-known shape counters once, independent of the site count."""
    device = next(iter(state.local_tensors.values())).device
    counters = torch.tensor(values, dtype=torch.int64, device="cpu").to(
        device, non_blocking=True
    )
    dist.all_reduce(counters, group=state.process_group)
    return tuple(counters.tolist())


def global_mps_tensor_bytes(state: RankOwnedMPSState) -> tuple[int, ...]:
    """Collect the current per-site tensor footprint on every rank."""
    sizes = [0] * state.n_qubits
    for qubit, tensor in state.local_tensors.items():
        sizes[qubit] = _tensor_nbytes(tensor)
    return _reduce_accounting(state, sizes)


def _local_bond_dimensions(state: RankOwnedMPSState) -> list[int]:
    dimensions = [0] * (state.n_qubits - 1)
    for qubit, tensor in state.local_tensors.items():
        if qubit < state.n_qubits - 1:
            dimensions[qubit] = int(tensor.shape[3])
    return dimensions


def global_mps_bond_dimensions(state: RankOwnedMPSState) -> tuple[int, ...]:
    """Collect the current internal bond dimensions on every rank."""
    return _reduce_accounting(state, _local_bond_dimensions(state))


_EXACT_METHODS = ("qr", "exact_autograd", "identity_left_gauge", "identity_right_gauge")
_EXACT_SOURCES = ("rank_local_gate", "rank_boundary_gate")
_EXACT_KEYS = {"rank", "original_rank", "bond", "source", "method", "discarded_weight"}

_SVD_KEYS = _EXACT_KEYS | {"gradient_method", "singular_value_gap"}
_DRIVERS = (None, "gram_eigh_fp64", "gram_eigh", "gesvd", "gesvdj", "gesvda")


def _pack_truncated(record: dict[str, Any]) -> tuple[int, ...] | None:
    driver = record.get("svd_driver")
    keys = _SVD_KEYS if driver is None else _SVD_KEYS | {"svd_driver"}
    if (
        record.keys() != keys
        or record["gradient_method"] != "none"
        or driver not in _DRIVERS
        or record["source"] not in _EXACT_SOURCES
    ):
        return None
    weight, gap = record["discarded_weight"], record["singular_value_gap"]
    if (
        type(weight) is not float
        or type(gap) is not float
        or not (isfinite(weight) and isfinite(gap))
    ):
        return None
    # Reinterpret both doubles without rounding them to the state dtype.
    bits = struct.unpack("=qq", struct.pack("=dd", weight, gap))
    method = len(_EXACT_METHODS) + _DRIVERS.index(driver)
    tag = 2 * method + _EXACT_SOURCES.index(record["source"])
    return (record["bond"], record["rank"], tag, record["original_rank"], *bits)


def _unpack_truncated(row: list[int]) -> dict[str, Any]:
    bond, rank, tag, original, w, g = row
    weight, gap = struct.unpack("=dd", struct.pack("=qq", w, g))
    driver = _DRIVERS[tag // 2 - len(_EXACT_METHODS)]
    return {
        "bond": bond,
        "rank": rank,
        "original_rank": original,
        "source": _EXACT_SOURCES[tag % 2],
        "method": "svd",
        "gradient_method": "none",
        "discarded_weight": weight,
        "singular_value_gap": gap,
        **({"svd_driver": driver} if driver is not None else {}),
    }


@dataclass
class _ForwardReport:
    """Bounded layout and split rows carried by the metrics collective."""

    width: int
    counts: tuple[int, ...]
    records: list[dict[str, Any]]
    stride: int = 3
    layout: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    measured: tuple[list[dict[str, Any]], ...] | None = None

    @classmethod
    def prepare(
        cls,
        state: RankOwnedMPSState,
        slots: list[list[int]],
        records: list[dict[str, Any]],
        *,
        backend: str,
        capped_counts: list[int] | None = None,
    ) -> _ForwardReport | None:
        # Both the partition and slot counts are shared before the sweep.
        # Never choose a collective based on rank-local record contents.
        counts = (
            tuple(map(len, slots)) if capped_counts is None else tuple(capped_counts)
        )
        stride = 3 if capped_counts is None else 6
        width = max(
            len(sites) + 2 + stride * count
            for sites, count in zip(state.ownership, counts, strict=True)
        )
        # Large layout-only rows regressed on Gloo. Retain the separate
        # reduction beyond 4 KiB of extra input per rank on that backend.
        if backend == "gloo" and not any(counts) and width * 8 > 4096:
            return None
        if width * state.world_size > 8192:
            return None
        return cls(width, counts, records, stride)

    def pack(self, state: RankOwnedMPSState) -> list[int]:
        tensors = state.local_tensors
        sites = state.ownership[state.rank]
        row = [sum(_tensor_nbytes(tensors[q]) for q in sites), 1]
        row.extend(tensors[q].shape[-1] for q in sites)
        if len(self.records) != self.counts[state.rank]:
            row[1] = 0
        else:
            for record in self.records:
                if self.stride == 6 and record.get("method") == "svd":
                    packed = _pack_truncated(record)
                    if packed is None:
                        row[1] = 0
                        break
                    row.extend(packed)
                    continue
                if (
                    record.keys() != _EXACT_KEYS
                    or record["method"] not in _EXACT_METHODS
                    or record["source"] not in _EXACT_SOURCES
                    or record["discarded_weight"] != 0.0
                    or record["rank"] != record["original_rank"]
                ):
                    # A zero in any rank's flag requests the lossless JSON
                    # path on every rank, including for non-finite weights.
                    row[1] = 0
                    break
                tag = 2 * _EXACT_METHODS.index(record["method"]) + _EXACT_SOURCES.index(
                    record["source"]
                )
                row.extend((record["bond"], record["rank"], tag))
                if self.stride == 6:
                    row.extend((0, 0, 0))
        return row + [0] * (self.width - len(row))

    def unpack(self, state: RankOwnedMPSState, rows: list[list[int]]) -> None:
        bonds = []
        for sites, row in zip(state.ownership, rows, strict=True):
            bonds.extend(row[2 : 2 + len(sites)])
        self.layout = tuple(bonds[:-1]), tuple(row[0] for row in rows)
        if not all(row[1] for row in rows):
            return
        groups = []
        for sites, row, count in zip(state.ownership, rows, self.counts, strict=True):
            group = []
            offset = 2 + len(sites)
            for i in range(offset, offset + self.stride * count, self.stride):
                bond, rank, tag = row[i : i + 3]
                if tag // 2 >= len(_EXACT_METHODS):
                    group.append(_unpack_truncated(row[i : i + self.stride]))
                    continue
                group.append(
                    {
                        "bond": bond,
                        "discarded_weight": 0.0,
                        "method": _EXACT_METHODS[tag // 2],
                        "original_rank": rank,
                        "rank": rank,
                        "source": _EXACT_SOURCES[tag % 2],
                    }
                )
            groups.append(group)
        self.measured = tuple(groups)


def _global_mps_layout(
    state: RankOwnedMPSState,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Reduce bond dimensions and rank footprints in one collective.

    Each bond belongs to its left site. Each rank also owns exactly one
    trailing counter, so summing the zero-filled slots gathers both tables.
    """
    counters = _local_bond_dimensions(state)
    split = len(counters)
    counters.extend([0] * state.world_size)
    counters[split + state.rank] = sum(
        _tensor_nbytes(tensor) for tensor in state.local_tensors.values()
    )
    layout = _reduce_accounting(state, counters)
    return layout[:split], layout[split:]


def _mps_owner_lookup(
    ownership: tuple[tuple[int, ...], ...], n_qubits: int
) -> tuple[int, ...]:
    owners = [-1] * n_qubits
    for rank, qubits in enumerate(ownership):
        for qubit in qubits:
            owners[int(qubit)] = rank
    return tuple(owners)


def _remaining_rank_work(
    ownership: tuple[tuple[int, ...], ...],
    gate_bytes: list[int],
    transfer_bytes: list[int],
) -> tuple[int, ...]:
    """Charge each gate to its left site and each cut to both neighbors."""
    work = [sum(gate_bytes[sites[0] : sites[-1] + 1]) for sites in ownership]
    for rank, sites in enumerate(ownership[:-1]):
        transfer = transfer_bytes[sites[-1]]
        work[rank] += transfer
        work[rank + 1] += transfer
    return tuple(work)


def _mps_migration_rank_work(
    old: tuple[tuple[int, ...], ...],
    new: tuple[tuple[int, ...], ...],
    site_bytes: Sequence[int],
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


def plan_pauli_product_splits(
    instructions: Sequence[Instruction], n_qubits: int
) -> dict[int, int]:
    """Select two-term rotations only when no wider than a thin exact QR."""
    dims = [1] * (n_qubits + 1)
    splits = {}
    for index, gate in enumerate(instructions):
        if len(gate.wires) != 2:
            continue
        cut = min(gate.wires) + 1
        outer = min(dims[cut - 1], dims[cut + 1])
        if (
            dims[cut] <= outer
            and gate.name in {"rxx", "ryy", "rzz"}
            and gate.matrix is None
            and matrices.gate_entry(gate.name) is getattr(matrices, gate.name + "_mat")
        ):
            dims[cut] *= 2
            splits[index] = dims[cut]
        else:
            dims[cut] = 2 * outer
    return splits


def _balance_sweep_storage(
    ownership: tuple[tuple[int, ...], ...], cap: int
) -> tuple[tuple[int, ...], ...]:
    """Reduce peak final site storage on complete canonical sweeps."""
    world = len(ownership)
    sites = ownership[-1][-1] + 1
    edge = (cap - 1).bit_length()
    if world <= 2 or edge == 0 or sites <= 2 * edge + 1:
        return ownership

    # Each complete sweep doubles interior bonds until the cap. The
    # physical ends bound bond i by 2**min(i, sites-i). A site weighs
    # the product of its two bonds up to a common physical dimension.
    prefix = [0]
    prev = 1
    for i in range(1, sites + 1):
        bond = min(cap, 1 << min(i, sites - i, edge))
        prefix.append(prefix[-1] + prev * bond)
        prev = bond

    cuts = [part[0] for part in ownership] + [sites]
    candidate = cuts.copy()
    # First try moving only cuts with identical bond growth.
    for rank, cut in enumerate(cuts[1:-1], 1):
        if edge < cut < sites - edge:
            target = (prefix[-1] * rank / world - prefix[edge]) / (cap * cap)
            candidate[rank] = min(sites - edge - 1, edge + max(1, round(target)))

    def largest(bounds: list[int]) -> int:
        return max(prefix[b] - prefix[a] for a, b in pairwise(bounds))

    best = cuts
    valid = all(a < b for a, b in pairwise(candidate))
    if valid and largest(candidate) < largest(best):
        best = candidate

    # Each tapered end weighs less than one full site. Give each end
    # its own rank when the interior divides evenly in the measured
    # layouts. The outer boundaries then use one-way exact transfers.
    middle = sites - 2 * edge
    if cap in (128, 256) and (world, middle) in ((4, 4), (8, 6)):
        stride = middle // (world - 2)
        symmetric = [0, *range(edge, sites - edge + 1, stride), sites]
        if largest(symmetric) < largest(best):
            best = symmetric
    if best is cuts:
        return ownership
    return tuple(tuple(range(a, b)) for a, b in pairwise(best))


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
    product_splits: Mapping[int, int] | None = None,
) -> tuple[int, tuple[tuple[int, ...], ...]] | None:
    """Plan the best single migration from exact structural MPS shapes.

    A product split doubles the existing bond and charges each owner for
    its own output. Other gates use the thin split bound. The resulting tensor
    shapes are therefore known before execution and do not require a device
    collective or a host readback. The planner sums each rank's contraction
    and boundary work over the whole remaining circuit, adds the migration
    work, and chooses the checkpoint that minimizes the largest rank total.
    """
    if world_size <= 1 or cutoff != 0 or threshold == float("inf"):
        return None
    bonds = [
        (index, min(int(wire) for wire in instruction.wires))
        for index, instruction in enumerate(instructions)
        if len(instruction.wires) == 2
    ]
    if len(bonds) < 2:
        return None
    initial_ownership = initial_mps_ownership(n_qubits, world_size)
    owners = _mps_owner_lookup(initial_ownership, n_qubits)
    unit = int(batch_size) * 2 * int(element_size)
    dimensions = [1] * (n_qubits + 1)
    gate_bytes = [0] * n_qubits
    transfer_bytes = [0] * n_qubits
    # A split changes just two sites. Retain those deltas instead of a full
    # site table per gate. The last slot in each bond table stays zero.
    updates: list[tuple[int, int, int, bool]] = []
    for index, bond in bonds:
        product = product_splits is not None and index in product_splits
        inner = (
            product_splits[index]
            if product_splits is not None and product
            else 2 * min(dimensions[bond], dimensions[bond + 2])
        )
        if max_bond is not None:
            inner = min(inner, int(max_bond))
        dimensions[bond + 1] = max(1, inner)
        left = unit * dimensions[bond] * dimensions[bond + 1]
        right = unit * dimensions[bond + 1] * dimensions[bond + 2]
        updates.append((bond, left, right, product))
        if product:
            gate_bytes[bond] += left
            gate_bytes[bond + 1] += right
        else:
            gate_bytes[bond] += left + right
            transfer_bytes[bond] += 2 * right

    baseline_peak = max(
        _remaining_rank_work(initial_ownership, gate_bytes, transfer_bytes)
    )
    # Every plan must pay all local gate work. Transfers and migration
    # only add nonnegative costs. A tie keeps the original partition.
    lower_bound = (sum(gate_bytes) + world_size - 1) // world_size
    if baseline_peak <= lower_bound:
        return None
    site_bytes = [unit] * n_qubits
    rank_bytes = [unit * len(sites) for sites in initial_ownership]
    prefix = [0] * world_size
    best: tuple[int, int, tuple[tuple[int, ...], ...]] | None = None
    for gate_index, (bond, left, right, product) in enumerate(updates[:-1], start=1):
        left_rank, right_rank = owners[bond], owners[bond + 1]
        rank_bytes[left_rank] += left - site_bytes[bond]
        rank_bytes[right_rank] += right - site_bytes[bond + 1]
        site_bytes[bond], site_bytes[bond + 1] = left, right
        if product:
            gate_bytes[bond] -= left
            gate_bytes[bond + 1] -= right
            prefix[left_rank] += left
            prefix[right_rank] += right
        else:
            gate_bytes[bond] -= left + right
            transfer_bytes[bond] -= 2 * right
            prefix[left_rank] += left + right
            if left_rank != right_rank:
                prefix[left_rank] += 2 * right
                prefix[right_rank] += 2 * right
        # Executed work cannot move at a later checkpoint. Ties retain
        # the earliest checkpoint because the scan is in gate order.
        if max(prefix) >= (best[0] if best else baseline_peak):
            break
        positive = [value for value in rank_bytes if value > 0]
        if not positive or max(positive) / min(positive) < threshold:
            continue
        candidate = _weighted_ownership(site_bytes, world_size)
        if candidate == initial_ownership:
            continue
        suffix = _remaining_rank_work(candidate, gate_bytes, transfer_bytes)
        migration = _mps_migration_rank_work(
            initial_ownership,
            candidate,
            site_bytes,
        )
        total = _add_rank_work(
            _add_rank_work(tuple(prefix), suffix),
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


@dataclass(frozen=True, slots=True)
class _MigrationBatch:
    source: int
    target: int
    wires: tuple[int, ...]
    shapes: tuple[tuple[int, int, int, int], ...]
    sizes: tuple[int, ...]


def _plan_migration_batches(
    bonds: Sequence[tuple[int, int]],
    splits: Mapping[int, int],
    checkpoint: int,
    ownership: tuple[tuple[int, ...], ...],
    n_qubits: int,
    batch_size: int,
    element_size: int,
) -> tuple[_MigrationBatch, ...]:
    """Recover exact shapes at the checkpoint without reading device tensors."""
    dims = [1] * (n_qubits + 1)
    for index, wire in bonds[:checkpoint]:
        dims[wire + 1] = splits.get(index, 2 * min(dims[wire], dims[wire + 2]))
    old = initial_mps_ownership(n_qubits, len(ownership))
    sources = _mps_owner_lookup(old, n_qubits)
    batches = []
    for target, sites in enumerate(ownership):
        start = 0
        while start < len(sites):
            source = sources[sites[start]]
            if source == target:
                start += 1
                continue
            # Keep global qubit order, including when a site crosses several
            # ranks. Oversized sites travel alone without a packing copy.
            end = start
            shapes = []
            sizes: list[int] = []
            total = 0
            while end < len(sites) and end - start < 64:
                q = sites[end]
                if sources[q] != source:
                    break
                shape = (batch_size, dims[q], 2, dims[q + 1])
                size = prod(shape)
                if sizes and (total + size) * element_size > 1024 * 1024:
                    break
                shapes.append(shape)
                sizes.append(size)
                total += size
                end += 1
            batches.append(
                _MigrationBatch(
                    source, target, sites[start:end], tuple(shapes), tuple(sizes)
                )
            )
            start = end
    return tuple(batches)


def _migrate_exact_batches(
    state: RankOwnedMPSState,
    ownership: tuple[tuple[int, ...], ...],
    batches: tuple[_MigrationBatch, ...],
    process_group: object | None,
) -> tuple[int, int]:
    """Keep logical site counters while transferring one payload per batch."""
    local = state.local_tensors
    reference = next(iter(local.values()))
    messages = byte_count = 0
    for batch in batches:
        sending = state.rank == batch.source
        if not sending and state.rank != batch.target:
            continue
        count = len(batch.wires)
        if sending:
            tensors = [local[q] for q in batch.wires]
            if any(
                t.shape != shape for t, shape in zip(tensors, batch.shapes, strict=True)
            ):
                raise RuntimeError(
                    "MPS migration tensor differs from its planned shape"
                )
            payload = (
                tensors[0].contiguous()
                if count == 1
                else torch.cat([t.reshape(-1) for t in tensors])
            )
        else:
            payload = reference.new_empty(sum(batch.sizes))
        _known_shape_p2p(
            payload,
            peer=batch.target if sending else batch.source,
            sending=sending,
            process_group=process_group,
            logical_count=count,
        )
        messages += count
        byte_count += _tensor_nbytes(payload)
        if sending:
            for wire in batch.wires:
                del local[wire]
            del tensors
        elif count == 1:
            local[batch.wires[0]] = payload.view(batch.shapes[0])
        else:
            for q, shape, part in zip(
                batch.wires,
                batch.shapes,
                torch.split(payload, list(batch.sizes)),
                strict=True,
            ):
                local[q] = part.view(shape)
        del payload
    state.ownership = ownership
    return messages, byte_count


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
