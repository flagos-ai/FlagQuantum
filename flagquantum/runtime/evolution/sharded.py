"""Group-scoped execution of a single partitioned density hierarchy."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
import torch.distributed as dist

from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.simulation.dynamics.dqme.evolution import Problem
from flagquantum.simulation.dynamics.dqme.generator import can_fuse
from flagquantum.simulation.dynamics.dqme.shard import (
    Partition,
    evolve_local,
    partition,
)
from flagquantum.simulation.dynamics.integrators import SUBSTEPS_PER_INTERVAL
from flagquantum.simulation.dynamics.integrators.adaptive import RK4Interval

from ..distributed.context import TorchDistributedContext
from ..distributed.scope_state import active_distributed_context
from .tiers import TierSearch, has_live_inputs


def scope() -> TorchDistributedContext:
    ctx = active_distributed_context()
    if ctx is None or not ctx.initialized or ctx.world_size < 2:
        raise CapabilityError(
            "shard_hierarchy requires a multi-rank fq.distributed scope"
        )
    return ctx


def group_budget(
    ctx: TorchDistributedContext,
    budget: int | None,
    signature: tuple[int, ...],
) -> int | None:
    """Agree on a common storage limit before choosing any variable collectives."""
    value = torch.tensor(
        [*signature, -1 if budget is None else min(budget, 2**63 - 1)],
        device=ctx.device,
        dtype=torch.long,
    )
    peers = [torch.empty_like(value) for _ in range(ctx.world_size)]
    dist.all_gather(peers, value, group=ctx.process_group)
    rows = torch.stack(peers).cpu().tolist()
    if any(row[:-1] != rows[0][:-1] for row in rows):
        raise ValueError("all ranks must use identical DQME planning dimensions")
    limits = [int(row[-1]) for row in rows if row[-1] >= 0]
    return min(limits, default=None)


def select_distribution(
    *,
    modes: int,
    tier: int,
    blocks: int,
    edges: int,
    block_bytes: int,
    ranks: int,
    cuda: bool,
    dense_bytes: int,
    budget: int | None,
) -> tuple[bool, str, dict[str, int]]:
    """Compare per-stage work and halo bounds without constructing a partition."""
    # Each directed edge can send at most one block. Peer deduplication
    # also limits every source block to one copy per other rank.
    # In prefix order the largest child offset for a mode with k modes
    # left is C(k+tier-1,tier). Sum over k by the hockey-stick identity.
    # At each rank boundary at most that many edges per mode can cross.
    offsets = blocks * modes // (tier + 1)
    halo = min(2 * edges, blocks * (ranks - 1), 2 * offsets * (ranks - 1)) * block_bytes
    saved = 2 * edges * block_bytes * (ranks - 1) // ranks
    # H800 fixed RK4 crossover was marginal at 27,132 blocks and clear
    # at 77,520. Avoid splitting below one CSR tile per CUDA rank.
    floor = max(32768, 1024 * ranks) if cuda else 1024
    info = dict(
        ranks=ranks,
        modes=modes,
        tier=tier,
        blocks=blocks,
        edges=edges,
        minimum_work_blocks=floor,
        halo_upper_bytes_per_stage=halo,
        ideal_saved_edge_bytes_per_rank=saved,
    )
    if blocks < ranks:
        return False, "insufficient_blocks_for_ranks", info
    if budget is not None and dense_bytes > budget:
        return True, "local_storage_exceeds_budget", info
    if blocks < floor:
        return False, "small_hierarchy", info
    if halo >= saved:
        return False, "halo_bound_exceeds_savings", info
    return True, "large_hierarchy", info


@dataclass(frozen=True, eq=False)
class Shard:
    context: TorchDistributedContext
    part: Partition
    block_bytes: int
    samples: int
    differentiable: bool
    checkpoint_intervals: int
    interval_bytes: int
    scalar_bytes: int
    fused_bytes: int
    policy: TierSearch | None = None
    probing: bool = False

    @property
    def local_bytes(self) -> int:
        return self.part.size * self.block_bytes

    @property
    def minimum_bytes(self) -> int:
        return (
            _storage(self.part, self.block_bytes, self.scalar_bytes)
            + self.fused_bytes
            + max(0, self.checkpoint_intervals - 1) * self.local_bytes
        )

    def summary(self, *, cuda_graph: bool, adaptive: bool = False) -> dict[str, Any]:
        c = self.context
        p = self.part
        stages = 4 * SUBSTEPS_PER_INTERVAL
        warmup = stages if cuda_graph and self.samples > 1 else 0
        saved = int(not cuda_graph and self.samples > 1)
        calls = (self.samples - 1) * stages + warmup - saved
        replay = max(0, self.checkpoint_intervals * stages - saved)
        info: dict[str, Any] = dict(
            world_size=c.world_size,
            local_world_size=c.local_world_size,
            node_count=c.node_count,
            rank=c.rank,
            backend=c.backend,
            rank_ownership=[p.start, p.stop],
            block_order="occupation_prefix",
            local_state_bytes=self.local_bytes,
            halo_bytes=sum(p.incoming) * self.block_bytes,
            halo_exchange="async_overlap_local_generator",
            coupling_kernel="triton_csr" if self.fused_bytes else "torch_index_add",
            coupling_csr_bytes=self.fused_bytes,
            gradient_mode="first_order" if self.differentiable else "disabled",
            gradient_checkpointing=self.checkpoint_intervals > 0,
            checkpoint_intervals=self.checkpoint_intervals,
            estimated_saved_bytes_per_interval=self.interval_bytes,
            communication=dict(
                initial_exchanges_avoided=saved,
                recompute_exchanges=replay,
                recompute_send_bytes=replay * sum(p.outgoing) * self.block_bytes,
                recompute_receive_bytes=replay * sum(p.incoming) * self.block_bytes,
                loss_seed_reduction="reduce_to_owner" if self.differentiable else None,
                backward_exchanges=calls if self.differentiable else 0,
                backward_send_bytes=(
                    calls * sum(p.incoming) * self.block_bytes
                    if self.differentiable
                    else 0
                ),
                backward_receive_bytes=(
                    calls * sum(p.outgoing) * self.block_bytes
                    if self.differentiable
                    else 0
                ),
                backward_reductions=2 if self.differentiable else 0,
                exchanges=calls,
                warmup_exchanges=warmup,
                send_bytes=calls * sum(p.outgoing) * self.block_bytes,
                receive_bytes=calls * sum(p.incoming) * self.block_bytes,
                physical_broadcast_bytes=self.samples * self.block_bytes,
            ),
            distribution_semantics="sharded_across_ranks",
            scalability_claim_allowed=False,
            blockers=["scaling_not_established"]
            + (["graph_forward_only"] if cuda_graph else []),
        )

        if adaptive:
            info["communication"] = dict(
                adaptive=True,
                exchanges_per_attempt=11,
                send_bytes_per_attempt=11 * sum(p.outgoing) * self.block_bytes,
                receive_bytes_per_attempt=11 * sum(p.incoming) * self.block_bytes,
                error_reductions_per_attempt=1,
                backward_exchanges_per_accepted_pair=8 if self.differentiable else 0,
                physical_broadcast_bytes=self.samples * self.block_bytes,
            )
            info["estimated_saved_bytes_per_interval"] = None
            info["estimated_saved_bytes_per_accepted_pair"] = self.interval_bytes
        return info


def _checkpoint_count(intervals: int, available: int, boundary: int, saved: int) -> int:
    """Retain the largest eager suffix that fits after reserving replay space."""
    if intervals * saved <= available:
        return 0
    # Recompute a prefix so the eager suffix is freed first in backward.
    room = available - intervals * boundary - saved
    return max(0, intervals - max(0, room) // max(1, saved - boundary))


def prepare(
    p: Problem,
    budget: int | None,
    checkpointing: bool | Literal["auto"],
    policy: TierSearch | None = None,
) -> Shard:
    ctx = scope()
    block_bytes = p.initial.numel() * p.initial.element_size()
    # Reject impossible allocations before enumerating the hierarchy graph.
    n = p.auxiliary_count
    start = (ctx.rank * n + ctx.world_size - 1) // ctx.world_size
    stop = ((ctx.rank + 1) * n + ctx.world_size - 1) // ctx.world_size
    check_memory(ctx, (stop - start) * block_bytes, budget)
    if p.workspace:
        p.workspace.select(p.mode_counts, p.max_tier, ctx.rank, ctx.world_size)
        if p.workspace.partition is None:
            p.workspace.partition = partition(p, ctx.rank, ctx.world_size)
        local = p.workspace.partition
    else:
        local = partition(p, ctx.rank, ctx.world_size)
    live = has_live_inputs(p)
    intervals = len(p.times) - 1
    boundary = local.size * block_bytes
    edges = sum(map(len, local.domain.edges))
    fused_bytes = 0
    if can_fuse(p.initial, local.domain, live):
        # Each owned endpoint receives a source and two complex weights.
        for links in local.domain.edges:
            if len(links):
                directed = int((links[:, :2] < local.size).sum())
                fused_bytes += 8 * (local.size + 1) + directed * (
                    16 + 2 * p.initial.element_size()
                )
    # Both paths retain stage inputs and left/right products. The fused
    # adjoint reuses its CSR data instead of saving gathered edge matrices.
    stages = 4 * SUBSTEPS_PER_INTERVAL
    edge_buffers = 0 if fused_bytes else 4 * edges
    saved = (
        stages
        * block_bytes
        * (
            2 * local.size
            + 3 * len(local.domain.edges) * local.domain.total
            + edge_buffers
        )
    )
    count = intervals if live and checkpointing is True else 0
    if live and checkpointing == "auto" and budget is not None:
        fixed = _storage(local, block_bytes, p.initial.element_size()) + fused_bytes
        # Adaptive intervals may retain more than one accepted pair. Their
        # stage count is unknown at planning time, so checkpoint all of them.
        count = (
            intervals
            if p.rk_tolerance is not None
            else _checkpoint_count(intervals, budget - fixed, boundary, saved)
        )
    # All ranks participate even when budgets, flags or gradient inputs differ.
    # Reject incompatible modes together before the first variable exchange.
    mode = 2 if checkpointing == "auto" else int(checkpointing)
    mode += 3 * int(policy is not None)
    request = torch.tensor([count, mode, -mode], device=ctx.device, dtype=torch.int64)
    dist.all_reduce(request, op=dist.ReduceOp.MAX, group=ctx.process_group)
    count, high, negative_low = request.tolist()
    if high != -negative_low:
        raise ValueError(
            "all ranks must use identical gradient_checkpointing and tier selection"
        )
    return Shard(
        ctx,
        local,
        block_bytes,
        len(p.times),
        live,
        count,
        saved if live else 0,
        p.initial.element_size(),
        fused_bytes,
        policy,
    )


def _storage(part: Partition, block: int, scalar: int) -> int:
    return part.domain.total * (block + scalar) + sum(map(len, part.domain.edges)) * (
        16 + 3 * scalar
    )


def check_memory(c: TorchDistributedContext, amount: int, budget: int | None) -> None:
    """All ranks must refuse together when even one shard exceeds its budget."""
    fits = torch.tensor(
        int(budget is None or amount <= budget), device=c.device, dtype=torch.int32
    )
    dist.all_reduce(fits, op=dist.ReduceOp.MIN, group=c.process_group)
    if not fits.item():
        raise PlanningError("a hierarchy shard exceeds memory_limit_bytes")


def _verify(
    p: Problem,
    c: TorchDistributedContext,
    cuda_graph: bool,
    checkpointing: int,
    policy: TierSearch | None,
    training: bool,
    probing: bool,
) -> None:
    """Check identical physical inputs before variable-size collectives."""
    digest = hashlib.sha256(
        str(
            (
                policy,
                training,
                probing,
                p.rk_tolerance,
                p.mode_counts,
                p.max_tier,
                len(p.collapse),
                cuda_graph,
                checkpointing,
                has_live_inputs(p),
            )
        ).encode()
    )
    for value in (
        p.times,
        p.initial,
        *p.coefficients,
        p.hamiltonian,
        *p.couplings,
        *p.collapse,
    ):
        if isinstance(value, torch.Tensor):
            digest.update(str((value.shape, value.dtype, value.requires_grad)).encode())
            raw = (
                value.detach()
                .resolve_conj()
                .resolve_neg()
                .cpu()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
            )
            # The distributed CPU test environment only installs PyTorch.
            for offset in range(0, raw.numel(), 65536):
                digest.update(bytes(raw[offset : offset + 65536].tolist()))
        else:
            digest.update(repr(value.terms).encode())
    token = torch.tensor(list(digest.digest()), device=c.device, dtype=torch.uint8)
    tokens = [torch.empty_like(token) for _ in range(c.world_size)]
    dist.all_gather(tokens, token, group=c.process_group)
    if any(not torch.equal(token, other) for other in tokens):
        raise ValueError("all ranks must supply identical DQME inputs")


def verify_search(p: Problem, ctx: TorchDistributedContext, policy: TierSearch) -> None:
    """Check the search even if the first trial runs locally on every rank."""
    if scope() is not ctx:
        raise CapabilityError(
            "execute automatic DQME in its original distributed scope"
        )
    _verify(p, ctx, False, 0, policy, has_live_inputs(p), False)


def run_shard(
    p: Problem,
    shard: Shard,
    *,
    cuda_graph: bool,
    rk_steps: list[RK4Interval] | None = None,
) -> torch.Tensor:
    ctx = scope()
    if ctx is not shard.context:
        raise CapabilityError(
            "execute the sharded plan in its original distributed scope"
        )
    from .graph import capture_interval

    _verify(
        p,
        ctx,
        cuda_graph,
        shard.checkpoint_intervals,
        shard.policy,
        shard.differentiable,
        shard.probing,
    )
    differentiable = has_live_inputs(p)
    if differentiable:
        if cuda_graph:
            raise CapabilityError("CUDA graph replay is forward only")
        from . import shard_grad

        if ctx.process_group is None:
            ctx = replace(ctx, process_group=dist.group.WORLD)
        p = shard_grad.bind_inputs(p, ctx)
    part = shard.part
    group = ctx.process_group

    def exchange(payload: torch.Tensor) -> Callable[[], torch.Tensor]:
        received = payload.new_empty(sum(part.incoming), *payload.shape[1:])
        work = dist.all_to_all_single(
            torch.view_as_real(received),
            torch.view_as_real(payload.detach()),
            list(part.incoming),
            list(part.outgoing),
            group=group,
            async_op=True,
        )

        if work is None:
            raise RuntimeError("asynchronous halo exchange returned no work handle")

        def finish() -> torch.Tensor:
            # NCCL inserts a dependency on the current compute stream.
            # Gloo waits on the host before exposing received data.
            work.wait()
            if differentiable:
                return shard_grad.receive(ctx, part, payload, received)
            return received

        return finish

    def global_error(delta: torch.Tensor) -> torch.Tensor:
        return global_max(delta.abs().amax(), ctx)

    result, finite = evolve_local(
        p,
        part,
        exchange,
        capture=capture_interval if cuda_graph else None,
        checkpoint_intervals=shard.checkpoint_intervals if differentiable else 0,
        error_norm=global_error,
        rk_steps=rk_steps,
    )
    valid = finite.to(torch.int32)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
    if not valid.item():
        raise ValueError("nonfinite sharded DQME trajectory")
    if differentiable:
        return shard_grad.readout(ctx, result)
    src = 0 if group is None else dist.get_global_rank(group, 0)
    dist.broadcast(torch.view_as_real(result), src=src, group=group)
    return result


def global_max(value: torch.Tensor, context: TorchDistributedContext) -> torch.Tensor:
    """Make every rank take the same branch, including nonfinite retries."""
    maximum = torch.nan_to_num(value, nan=float("inf"), posinf=float("inf"))
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=context.process_group)
    return maximum
