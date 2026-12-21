"""Bind pairwise transpose geometry without retaining rank-local state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from flagquantum.simulation.kernels.dispatch import _load_cataloged_tensor_kernel

from ...environment import get_bool
from ...forward import _ket_checkpoint_mode

if TYPE_CHECKING:
    from ...forward_sweep import _ShardedForwardSweep
    from ...kernel_dispatch import KernelDecision
    from ...layout import StatevectorLayoutSwap


@dataclass(frozen=True)
class Exchange:
    swap: StatevectorLayoutSwap
    bit: int
    shape: tuple[int, int, int]
    sent: int
    parts: int
    apply: Callable[..., torch.Tensor | None] | None
    decision: KernelDecision
    fused_cx: bool = False
    rank_bit: int | None = None
    sliced: bool = False

    @property
    def consumed(self) -> int:
        return 1 + int(self.fused_cx) if self.apply is not None else 0

    def submit(self, sweep: _ShardedForwardSweep) -> bool:
        state = sweep.shard_state.amplitudes
        slots = sweep.layout_slots
        rank = sweep.rank
        other = 1 - rank
        if self.rank_bit is not None:
            peer = rank ^ (1 << self.rank_bit)
            group = sweep.process_group
            if group is not None:
                peer = dist.get_global_rank(group, peer)
            other = 1 - ((rank >> self.rank_bit) & 1)
            view = state.view(self.shape)[:, other, :]
            source = view
            if self.shape[0] != 1:
                assert sweep.layout_send_buffer is not None
                source = sweep.layout_send_buffer.view_as(view)
                source.copy_(view)
            assert sweep.layout_receive_buffer is not None
            incoming = sweep.layout_receive_buffer
            pending = []
            for src, dst in zip(
                source.view(-1).chunk(self.parts),
                incoming.chunk(self.parts, 1),
                strict=True,
            ):
                ops = [
                    dist.P2POp(dist.isend, src, peer, group),
                    dist.P2POp(dist.irecv, dst.view(-1), peer, group),
                ]
                pending.append(dist.batch_isend_irecv(ops))
            # Both halves are queued on the NCCL stream before the first
            # compute-stream dependency. Each tile owns whole butterflies.
            if self.parts == 2 and (
                self.shape[0] > 1 or self.fused_cx or self.sliced or self.apply is None
            ):
                blocks = (
                    state.view(2, -1).chunk(2, 1)
                    if self.shape[0] == 1
                    else state.chunk(2, 1)
                )
                views = view.chunk(2, int(self.shape[0] == 1))
                for works, block, dst, tile in zip(
                    pending, blocks, incoming.chunk(2, 1), views, strict=True
                ):
                    for work in works:
                        work.wait()
                    self.finish(sweep, block, dst, tile)
                if sweep.exchange_workspace is not None:
                    sweep.exchange_workspace.pipeline_prefetch_count += 1
                    sweep.exchange_workspace.pipelined_gate_count += 1
            else:
                for works in pending:
                    for request in works:
                        request.wait()
                self.finish(sweep, state, incoming, view)
        elif self.parts == 1:
            assert slots is not None
            block = state
            view = state.view(self.shape)[:, other, :]
            packed = torch.view_as_real(slots).view(-1)
            if self.shape[0] == 1:
                # The producer already wrote NCCL's contiguous input. Keep
                # the receive slots separate until the consumer has run.
                source = torch.view_as_real(view).view(-1)
            else:
                slots[rank].view_as(view).copy_(view)
                source = packed.chunk(2)[rank]
            all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            all_gather(packed, source, group=sweep.process_group)
            self.finish(sweep, block, slots[other], view)
        else:
            # A chunk owns whole butterflies. NCCL can transfer the second
            # chunk while the compute stream consumes the first.
            assert slots is not None
            all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
            gathers = []
            for block, pair in zip(
                state.chunk(2, 1), slots.view(2, 2, -1), strict=True
            ):
                view = block.view(-1, 2, self.shape[2])[:, other, :]
                pair[rank].view_as(view).copy_(view)
                packed = torch.view_as_real(pair).view(-1)
                gather_work = all_gather(
                    packed,
                    packed.chunk(2)[rank],
                    group=sweep.process_group,
                    async_op=True,
                )
                assert gather_work is not None
                gathers.append((gather_work, block, pair[other], view))
            for gather, block, incoming, view in gathers:
                gather.wait()
                self.finish(sweep, block, incoming, view)
            if sweep.exchange_workspace is not None:
                sweep.exchange_workspace.pipeline_prefetch_count += 1
                sweep.exchange_workspace.pipelined_gate_count += 1
        sweep.communication_count += self.parts
        sweep.communication_bytes += self.sent
        workspace = getattr(sweep, "exchange_workspace", None)
        record = getattr(workspace, "record_peer_exchange", None)
        if callable(record) and self.parts > 0:
            if self.rank_bit is not None:
                peer = rank ^ (1 << self.rank_bit)
            else:
                peer = other
            if sweep.process_group is not None:
                peer = dist.get_global_rank(sweep.process_group, peer)
            sent_per_message = self.sent // self.parts
            for _ in range(self.parts):
                record(peer, sent_per_message)
        sweep.peak_scratch = max(sweep.peak_scratch, 4 * self.sent)
        mapping = sweep.persistent_mapping
        a, b = self.swap.local_logical_qubit, self.swap.sharded_logical_qubit
        mapping[a], mapping[b] = mapping[b], mapping[a]
        if self.apply is not None:
            sweep.kernel_dispatch_evidence.record(self.decision)
            return True
        return False

    def finish(
        self,
        sweep: _ShardedForwardSweep,
        block: torch.Tensor,
        incoming: torch.Tensor,
        view: torch.Tensor,
    ) -> None:
        if self.apply is None:
            view.copy_(incoming.view_as(view))
        else:
            self.apply(
                block,
                incoming,
                sweep.matrices[self.swap.before_instruction],
                bit_position=self.bit,
                exchanged_bit_value=1 - ((sweep.rank >> (self.rank_bit or 0)) & 1),
            )


def bind(
    sweep: _ShardedForwardSweep, swap: StatevectorLayoutSwap, decision: KernelDecision
) -> Exchange | None:
    state = sweep.shard_state.amplitudes
    if (
        (sweep.layout_slots is None and sweep.world_size == 2)
        or state.shape[0] != 1
        or not state.is_contiguous()
        or _ket_checkpoint_mode() == "all"
    ):
        return None
    rank_bit = (
        sweep.ir.n_wires - 1 - swap.sharded_physical_qubit
        if sweep.world_size > 2
        else None
    )
    local = sweep.ir.n_wires - sweep.plan.rank_address_bits
    bit = local - swap.local_physical_qubit - 1
    outer = state.numel() >> (bit + 1)
    sent = state.numel() * state.element_size() // 2
    # Geometry and configuration alone determine collective count. A peer
    # may lack a compiled transpose kernel or miss its preparation cache.
    split = (
        (rank_bit is not None or outer % 2 == 0)
        and sent >= 128 << 20
        and get_bool("FQ_STATEVECTOR_SHARD_PIPELINE", False)
    )
    apply: Callable[..., torch.Tensor | None] | None = (
        _load_cataloged_tensor_kernel(decision.require_implementation())
        if decision.accelerated
        else None
    )
    index = swap.before_instruction
    # Never split through the target of a fused CX. The schedule must
    # agree even when only one rank has the receive cubin.
    if (
        split
        and rank_bit is not None
        and outer == 1
        and index + 1 < len(sweep.ir.instructions)
    ):
        following = sweep.ir.instructions[index + 1]
        if following.name == "cx" and sweep.persistent_mapping[following.wires[1]] == 1:
            split = False
    if (
        apply is not None
        and outer == 1
        and index + 1 < len(sweep.ir.instructions)
        and index + 1 not in sweep.swaps_before
        and sweep._local_cx.accelerated
        and sweep.matrices[index].data_ptr() % 16 == 0
    ):
        gate = sweep.ir.instructions[index + 1]
        if (
            gate.name == "cx"
            and not gate.metadata
            and gate.matrix is None
            and gate.wires[0] == swap.sharded_logical_qubit
            and gate.wires[1] != swap.local_logical_qubit
            and sweep.persistent_mapping[gate.wires[1]] < local
        ):
            from flagquantum.simulation.statevector.triton.sharding import (
                receive_cx,
                resolve_shard_kernel,
            )

            fn = resolve_shard_kernel(
                state.device, "shard-receive-cx", sweep.shard_functions
            )
            if fn is not None:
                target = local - 1 - sweep.persistent_mapping[gate.wires[1]]

                def fused(
                    state: torch.Tensor,
                    incoming: torch.Tensor,
                    matrix: torch.Tensor,
                    *,
                    bit_position: int,
                    exchanged_bit_value: int,
                ) -> None:
                    receive_cx(
                        fn, state, incoming, matrix, 1 - exchanged_bit_value, target
                    )

                return Exchange(
                    swap,
                    bit,
                    (outer, 2, 1 << bit),
                    sent,
                    2 if split else 1,
                    fused,
                    replace(decision, feature="transpose_1q_cx"),
                    fused_cx=True,
                    rank_bit=rank_bit,
                )
    sliced = False
    if (
        split
        and rank_bit is not None
        and outer == 1
        and apply is not None
        and sweep.matrices[index].data_ptr() % 16 == 0
    ):
        from functools import partial

        from flagquantum.simulation.statevector.triton.sharding import (
            receive_slice,
            resolve_shard_kernel,
        )

        transpose = resolve_shard_kernel(
            state.device, "shard-transpose", sweep.shard_functions
        )
        if transpose is not None:
            apply = partial(receive_slice, transpose)
            sliced = True
    return Exchange(
        swap,
        bit,
        (outer, 2, 1 << bit),
        sent,
        2 if split else 1,
        apply,
        decision,
        rank_bit=rank_bit,
        sliced=sliced,
    )
