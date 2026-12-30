"""Joint rank-local transposes using disjoint final-destination sectors."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from flagquantum.runtime.distributed.scope_state import _group_global_rank

from ...environment import get_bool
from .split import SplitReceive, bind_split
from .topology import joint_pipeline

if TYPE_CHECKING:
    from ctypes import c_void_p

    from flagquantum.simulation.statevector.triton.sharding import Batch

    from ...forward_sweep import _ShardedForwardSweep
    from ...layout import StatevectorLayoutSwap


_MIN_PIPELINE_ELEMENTS = 1 << 24
_MIN_COMPACT_ELEMENTS = 1 << 28


def compact_joint_buffers(sweep: _ShardedForwardSweep) -> bool:
    """Require every transport boundary to split along the free leading axis."""
    state = sweep.shard_state.amplitudes
    if (
        state.numel() < _MIN_COMPACT_ELEMENTS
        or state.dtype != torch.complex64
        or sweep.world_size != 8
        or sweep.local_world_size != 4
        or not sweep.forward_only
    ):
        return False

    from ...forward import _ket_checkpoint_mode
    from ..planning.cost import ShardCost
    from .topology import joint_boundary

    if _ket_checkpoint_mode() == "all":
        return False
    model = ShardCost.for_topology(
        sweep.ir.n_wires - 3, world_size=8, local_world_size=4, state_dtype=state.dtype
    )
    full_group = False
    projection = sweep.local_projection
    for index, swaps in sweep.swaps_before.items():
        if projection is not None and index == projection.stop:
            continue
        if joint_boundary(model, 3, swaps) is None:
            return False
        plan = bind_joint(sweep, tuple(swaps))
        if plan is None or plan.parts != 2 * ((1 << len(swaps)) - 1):
            return False
        full_group |= len(swaps) == 3
    # Subgroup-only sweeps can lose more overlap than they save in storage.
    return full_group


@dataclass(frozen=True)
class _Fusion:
    function: c_void_p
    indices: tuple[int, ...]
    order: tuple[int, ...]
    flip: int


def _consumer(
    sweep: _ShardedForwardSweep,
    swaps: tuple[StatevectorLayoutSwap, ...],
    sectors: list[tuple[int, tuple[int | slice, ...]]],
    local: int,
) -> _Fusion | None:
    state = sweep.shard_state.amplitudes
    width = len(swaps)
    size = state.numel() >> width
    if (
        width not in (2, 3)
        or size % 128
        or local > 30
        or state.dtype != torch.complex64
        or state.device.type != "cuda"
        or not sweep.local_compilation
        or torch.is_grad_enabled()
        or sweep.layout_send_buffer is None
        or sweep.layout_receive_buffer is None
        or not sweep._local_1q.accelerated
        or any(
            t.data_ptr() % 16
            for t in (state, sweep.layout_receive_buffer, sweep.layout_send_buffer)
        )
    ):
        return None
    start = swaps[0].before_instruction
    gates = sweep.ir.instructions
    incoming = sorted(swaps, key=lambda x: x.local_physical_qubit)
    wires = tuple(x.sharded_logical_qubit for x in incoming)
    indices = {}
    for i in range(start, start + width):
        if i >= len(gates) or (i > start and i in sweep.swaps_before):
            return None
        g = gates[i]
        m = sweep.matrices[i]
        if (
            len(g.wires) != 1
            or g.metadata
            or g.matrix is not None
            or m.shape != (2, 2)
            or m.device != state.device
            or m.dtype != state.dtype
            or not m.is_contiguous()
            or m.data_ptr() % 16
        ):
            return None
        indices[g.wires[0]] = i
    if indices.keys() != set(wires):
        return None
    end = start + width
    fan = gates[end : end + width]
    # Without the fan, consuming rotations here can split a longer local
    # tile. Leave that region intact for the normal shard partitioner.
    if not (
        len(fan) == width
        and sweep._local_cx.accelerated
        and all(
            g.name == "cx"
            and not g.metadata
            and g.matrix is None
            and end + j not in sweep.swaps_before
            for j, g in enumerate(fan)
        )
        and {g.wires[0] for g in fan} == set(wires)
        and len({g.wires[1] for g in fan}) == 1
    ):
        return None
    target = sweep.persistent_mapping[fan[0].wires[1]]
    if not width <= target < local:
        return None
    flip = 1 << (local - 1 - target)
    from flagquantum.simulation.statevector.triton.sharding import resolve_shard_kernel

    fn = resolve_shard_kernel(
        state.device,
        "shard-joint2" if width == 2 else "shard-joint3",
        sweep.shard_functions,
    )
    if fn is None:
        return None
    # Peer bits become local bits in physical order, independent of send order.
    order = tuple(
        sum(
            ((rank >> (sweep.ir.n_wires - 1 - x.sharded_physical_qubit)) & 1)
            << (width - 1 - j)
            for j, x in enumerate(incoming)
        )
        for rank in (sweep.rank, *(p for p, _ in sectors))
    )
    return _Fusion(fn, tuple(indices[w] for w in wires), order, flip)


@dataclass(frozen=True)
class JointExchange:
    swaps: tuple[StatevectorLayoutSwap, ...]
    shape: tuple[int, ...]
    # Group-relative destination, source/destination index in the local shard.
    sectors: tuple[tuple[int, tuple[slice | int, ...]], ...]
    sent: int
    direct: bool
    fusion: _Fusion | None = None
    first_half: int | None = None
    sector_patterns: int = 0
    position_bits: tuple[int, ...] = ()
    retained_pattern: int = 0
    split: SplitReceive | None = None

    @property
    def consumed(self) -> int:
        if self.split is not None:
            return 3
        return 2 * len(self.swaps) if self.fusion else 0

    @property
    def parts(self) -> int:
        return len(self.sectors)

    def _submit_half(
        self,
        sweep: _ShardedForwardSweep,
        batch: Batch,
        half: int,
        stream: int,
    ) -> None:
        destination = None
        if getattr(batch, "out_of_place", False):
            scratch = getattr(sweep, "cx_segment_scratch", None)
            if scratch is None:
                raise RuntimeError("pipelined out-of-place CX requires scratch storage")
            destination = scratch.chunk(2, dim=1)[half]
        batch.submit_half(
            sweep.shard_state.amplitudes.chunk(2, dim=1)[half],
            stream,
            destination,
        )

    def _single_wave(self, sweep: _ShardedForwardSweep, staging: torch.Tensor) -> None:
        """Pack before receiving into the old state, then swap buffer roles."""
        from flagquantum.simulation.statevector.triton.sharding import (
            move_joint_sectors,
        )

        state = sweep.shard_state.amplitudes
        width = len(self.swaps)
        size = state.numel() >> width
        send = staging.view(-1, size)
        recv = state.view(-1, size)
        # The final slot holds the rank's own sector. Its bits are ordered
        # by local physical qubit, just like the packed peer patterns.
        patterns = self.sector_patterns | (self.retained_pattern << (3 * self.parts))

        def move(target: torch.Tensor, flat: torch.Tensor, pack: bool) -> None:
            if move_joint_sectors(
                target,
                flat.view(-1),
                count=self.parts + 1,
                patterns=patterns,
                positions=self.position_bits,
                pack=pack,
                cache=getattr(sweep, "shard_functions", None),
            ):
                return
            # Missing AOT kernels must not change the peer schedule.
            blocks = target.view(self.shape)
            selector: list[int | slice] = [slice(None)] * len(self.shape)
            for i in range(width):
                selector[2 * i + 1] = (self.retained_pattern >> i) & 1
            for j, slot in enumerate(flat.unbind()):
                view = blocks[
                    tuple(selector) if j == self.parts else self.sectors[j][1]
                ]
                if pack:
                    slot.view_as(view).copy_(view)
                else:
                    view.copy_(slot.view_as(view))

        move(state, send, True)
        group = sweep.process_group
        ops: list[dist.P2POp] = []
        for j, (peer, _) in enumerate(self.sectors):
            peer = _group_global_rank(group, peer)
            ops.extend(
                (
                    dist.P2POp(dist.isend, send[j], peer, group),
                    dist.P2POp(dist.irecv, recv[j], peer, group),
                )
            )
        works = dist.batch_isend_irecv(ops)
        recv[-1].copy_(send[-1])
        for work in works:
            work.wait()
        move(staging, recv, False)
        sweep.shard_state = replace(sweep.shard_state, amplitudes=staging)
        sweep.joint_staging = state
        sweep.layout_send_buffer, sweep.layout_receive_buffer = state.chunk(2, dim=1)

    def submit(
        self,
        sweep: _ShardedForwardSweep,
        *,
        batch: Batch | None = None,
        stream: int = 0,
        previous: tuple[Batch, int] | None = None,
    ) -> bool:
        state = sweep.shard_state.amplitudes
        staging = getattr(sweep, "joint_staging", None)
        if (
            staging is not None
            and not self.direct
            and self.position_bits
            and self.first_half is None
            and batch is None
            and self.parts == (1 << len(self.swaps)) - 1
        ):
            self._single_wave(sweep, staging)
            self._account(sweep)
            return False
        blocks = state.view(self.shape)
        group = sweep.process_group
        # Keep both logical halves separate even when the staging buffers
        # require more than one submission per half.
        capacity = (self.parts + 1) // 2
        # The retained sector counts toward the region size, not staging.
        slots_per_buffer = 1 << (capacity - 1).bit_length()
        assert (
            sweep.layout_send_buffer is not None
            and sweep.layout_receive_buffer is not None
        )
        sector = state.numel() // (2 * slots_per_buffer)
        # Seven triple-exchange slots fit three pair-exchange slots with
        # half a slot left over. Expose only complete, disjoint sectors.
        send = sweep.layout_send_buffer.view(-1).unfold(0, sector, sector)[:capacity]
        recv = sweep.layout_receive_buffer.view(-1).unfold(0, sector, sector)[:capacity]
        # Contiguous sectors need no packing. Both half-shard buffers
        # can receive, so all peers fit in a single grouped submission.
        fusion = self.fusion
        direct = self.direct
        sources = send.unbind()
        slots = (*recv.unbind(), *sources) if direct else recv.unbind()
        starts: tuple[int, ...]
        if len(slots) < capacity:
            # Each half contains 3 or 7 peers. Never mix halves in a batch:
            # packed kernels address one region and the consumer depends
            # on all receives in the first half being complete.
            assert self.first_half == 0 and self.parts == 2 * capacity
            starts = (0, len(slots), capacity, capacity + len(slots))
        else:
            starts = tuple(range(0, self.parts, len(slots)))
        for start in starts:
            ops: list[dist.P2POp] = []
            targets = []
            end = start + len(slots)
            if start < capacity and not direct:
                end = min(end, capacity)
            wave = self.sectors[start:end]
            packed = False
            if not direct and self.position_bits and state.device.type == "cuda":
                from flagquantum.simulation.statevector.triton.sharding import (
                    move_joint_sectors,
                )

                # When the highest bit is free, each wave is a complete
                # exchange on one half. Offset the base for the second wave.
                region = state
                if self.parts == 2 * ((1 << len(self.swaps)) - 1):
                    region = state.chunk(2, dim=1)[int(start >= capacity)]
                count = len(wave)
                patterns = (self.sector_patterns >> (3 * start)) & (
                    (1 << (3 * count)) - 1
                )
                packed = move_joint_sectors(
                    region,
                    send[:count].view(-1),
                    count=count,
                    patterns=patterns,
                    positions=self.position_bits,
                    pack=True,
                    cache=getattr(sweep, "shard_functions", None),
                )
            for j, (peer, selector) in enumerate(wave):
                peer = _group_global_rank(group, peer)
                # A packed wave needs no per-peer state views unless the
                # receive kernel is unavailable after the transfer.
                dst = slots[fusion.order[j + 1] if fusion else j]
                if packed:
                    source = sources[j]
                else:
                    view = blocks[selector]
                    source = view.view(-1) if direct else sources[j]
                    if not direct:
                        source.view_as(view).copy_(view)
                    if not fusion:
                        targets.append((view, dst))
                ops.extend(
                    (
                        dist.P2POp(dist.isend, source, peer, group),
                        dist.P2POp(dist.irecv, dst, peer, group),
                    )
                )
            works = dist.batch_isend_irecv(ops)
            if start == 0 and previous is not None:
                # The first wave owns only the lower half. Finish producing
                # the upper half while NCCL reads the packed lower sectors.
                producer, count_pending = previous
                producer.finish_suffix(state.chunk(2, dim=1)[1], stream, count_pending)
            if start == capacity and batch is not None:
                assert self.first_half is not None
                self._submit_half(sweep, batch, self.first_half, stream)
            if fusion:
                # Only the unsent sector needs a copy, independent of NCCL.
                keep = fusion.order[0]
                slots[keep].copy_(state.view(len(slots), -1)[keep])
            for work in works:
                work.wait()
            if self.split is not None:
                from flagquantum.simulation.statevector.triton.sharding import (
                    receive_split,
                )

                half = state.chunk(2, dim=1)[int(start >= capacity)]
                receive_split(self.split.function, recv, half, self.split.scalars)
                sweep.kernel_dispatch_evidence.record(
                    replace(sweep._local_1q, feature="joint_cry_cz_rx")
                )
            elif fusion:
                from flagquantum.simulation.statevector.triton.sharding import (
                    receive_joint,
                )

                receive_joint(
                    fusion.function,
                    state,
                    recv,
                    send,
                    tuple(sweep.matrices[i] for i in fusion.indices),
                    fusion.flip,
                )
                sweep.kernel_dispatch_evidence.record(
                    replace(sweep._local_1q, feature="joint_rotations_cx")
                )
            else:
                unpacked = False
                if packed:
                    unpacked = move_joint_sectors(
                        region,
                        recv[:count].view(-1),
                        count=count,
                        patterns=patterns,
                        positions=self.position_bits,
                        pack=False,
                        cache=getattr(sweep, "shard_functions", None),
                    )
                    if not unpacked:
                        targets = [
                            (blocks[selector], slots[j])
                            for j, (_, selector) in enumerate(wave)
                        ]
                if not unpacked:
                    for view, incoming in targets:
                        view.copy_(incoming.view_as(view))
        if batch is not None:
            assert self.first_half is not None
            self._submit_half(sweep, batch, 1 - self.first_half, stream)
            if sweep.exchange_workspace is not None:
                sweep.exchange_workspace.pipeline_prefetch_count += 1
                sweep.exchange_workspace.pipelined_gate_count += 1
        self._account(sweep)
        return fusion is not None or self.split is not None

    def _account(self, sweep: _ShardedForwardSweep) -> None:
        group = sweep.process_group
        state = sweep.shard_state.amplitudes
        assert (
            sweep.layout_send_buffer is not None
            and sweep.layout_receive_buffer is not None
        )
        mapping = sweep.persistent_mapping
        for swap in self.swaps:
            a, b = swap.local_logical_qubit, swap.sharded_logical_qubit
            mapping[a], mapping[b] = mapping[b], mapping[a]
        sweep.communication_count += self.parts
        sweep.communication_bytes += self.sent
        workspace = getattr(sweep, "exchange_workspace", None)
        record = getattr(workspace, "record_peer_exchange", None)
        if callable(record) and self.parts > 0:
            sent_per_message = self.sent // self.parts
            for peer, _ in self.sectors:
                peer = _group_global_rank(group, peer)
                record(peer, sent_per_message)
        sweep.peak_scratch = max(
            sweep.peak_scratch,
            state.nbytes
            + sweep.layout_send_buffer.nbytes
            + sweep.layout_receive_buffer.nbytes,
        )


def bind_joint(
    sweep: _ShardedForwardSweep,
    swaps: tuple[StatevectorLayoutSwap, ...],
    *,
    fuse: bool = False,
) -> JointExchange | None:
    """Each non-self bit pattern has one peer, paired by the same XOR mask."""
    state = sweep.shard_state.amplitudes
    n = sweep.ir.n_wires
    local = n - sweep.plan.rank_address_bits
    width = len(swaps)
    if (
        not 2 <= width <= sweep.plan.rank_address_bits
        or state.shape[0] != 1
        or not state.is_contiguous()
        or len({x.local_physical_qubit for x in swaps}) != width
        or len({x.sharded_physical_qubit for x in swaps}) != width
    ):
        return None
    axes = sorted(
        (x.local_physical_qubit, n - 1 - x.sharded_physical_qubit) for x in swaps
    )
    # Each selected qubit becomes an index axis. Adjacent unselected
    # dimensions stay collapsed, even for 30-bit shards.
    dims: list[int] = []
    prev = -1
    for wire, _ in axes:
        dims.extend((1 << (wire - prev - 1), 2))
        prev = wire
    dims.append(1 << (local - prev - 1))
    sectors = []
    for pattern in range(1, 1 << width):
        peer = sweep.rank
        for i, (_, bit) in enumerate(axes):
            peer ^= ((pattern >> i) & 1) << bit
        selector: list[int | slice] = [slice(None)] * len(dims)
        for i, (_, bit) in enumerate(axes):
            selector[2 * i + 1] = (peer >> bit) & 1
        sectors.append((peer, tuple(selector)))
    direct = all(wire == i for i, (wire, _) in enumerate(axes))
    shape = tuple(dims)
    sent = len(sectors) * (state.numel() >> width) * state.element_size()
    fusion = _consumer(sweep, swaps, sectors, local) if direct and fuse else None
    first_half = None
    # Sending all cross-host sectors in the first wave serializes the
    # slowest links ahead of local traffic. Mix both link types instead.
    mix_links = (
        width == 3
        and local in (24, 25)
        and sweep.plan.rank_address_bits == 3
        and sweep.local_world_size == 4
        and sweep.forward_only
        and state.dtype == torch.complex64
        and axes[0] == (0, 2)
        and "FQ_STATEVECTOR_JOINT_PIPELINE" not in os.environ
    )
    if (
        not mix_links
        and not direct
        and state.numel() >= _MIN_PIPELINE_ELEMENTS
        and joint_pipeline(
            two_by_two=sweep.plan.rank_address_bits == 2
            and sweep.local_world_size == 2,
            dtype=state.dtype,
        )
    ):
        if axes[0][0] == 0:
            # Pattern bit zero flips the high local bit. Exchange the
            # opposite half first (all peers with odd XOR patterns).
            first_half = 1 - ((sweep.rank >> axes[0][1]) & 1)
            sectors = sectors[::2] + sectors[1::2]
        else:
            # Both halves talk to every peer. Split the first free axis
            # so each wave still fits in the existing half-shard buffers.
            first_half = 0
            middle = shape[0] // 2
            sectors = [
                (peer, (part, *selector[1:]))
                for part in (slice(0, middle), slice(middle, None))
                for peer, selector in sectors
            ]
    # The sector kernels encode one selected rank position per slot in
    # three bits, so only width-two and width-three joint exchanges can
    # use the packed copy path. Wider exchanges retain disjoint views and
    # use ordinary tensor copies.
    pack_sectors = width <= 3 and get_bool("FQ_STATEVECTOR_SECTOR_COPY", True)
    position_bits = tuple(local - 1 - wire for wire, _ in axes) if pack_sectors else ()
    sector_patterns = 0
    if position_bits:
        rank_position_bits = tuple(bit for _, bit in axes)
        sector_patterns = sum(
            sum(
                ((peer >> position) & 1) << i
                for i, position in enumerate(rank_position_bits)
            )
            << (3 * i)
            for i, (peer, _) in enumerate(sectors)
        )
    exchange = JointExchange(
        swaps,
        shape,
        tuple(sectors),
        sent,
        direct,
        fusion,
        first_half,
        sector_patterns,
        position_bits,
        sum(((sweep.rank >> bit) & 1) << i for i, (_, bit) in enumerate(axes)),
    )
    if fuse and first_half == 0 and position_bits and not direct:
        split = bind_split(sweep, exchange)
        if split is not None:
            return replace(exchange, split=split)
    return exchange
