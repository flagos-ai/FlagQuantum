"""Group-scoped execution of a single partitioned density hierarchy."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist

from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.simulation.dynamics.dqme.evolution import PreparedRK4, Problem
from flagquantum.simulation.dynamics.dqme.generator import Domain, can_fuse
from flagquantum.simulation.dynamics.dqme.parity import ParityLayout, preserves_parity
from flagquantum.simulation.dynamics.dqme.shard import (
    Partition,
    evolve_local,
    shared_partition,
)
from flagquantum.simulation.dynamics.integrators import SUBSTEPS_PER_INTERVAL
from flagquantum.simulation.dynamics.integrators.adaptive import RK4Interval

from ..distributed.context import (
    TorchDistributedContext,
    _prefix_group,
    _track_collective_cache,
)
from ..distributed.scope_state import _new_group_admissible, active_distributed_context
from .prepared import direct_storage
from .tiers import TierSearch, has_live_inputs

if TYPE_CHECKING:
    from .dqme import DQMEPlan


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


def _traffic(
    modes: int,
    tier: int,
    blocks: int,
    edges: int,
    block_bytes: int,
    ranks: int,
    graded: bool = False,
) -> tuple[int, int]:
    # Each directed edge can send at most one block. Peer deduplication
    # also limits every source block to one copy per other rank.
    # In prefix order the largest child offset for a mode with k modes
    # left is C(k+tier-1,tier). Sum over k by the hockey-stick identity.
    # At each rank boundary at most that many edges per mode can cross.
    offsets = edges if graded else blocks * modes // (tier + 1)
    halo = min(2 * edges, blocks * (ranks - 1), 2 * offsets * (ranks - 1)) * block_bytes
    saved = 2 * edges * block_bytes * (ranks - 1) // ranks
    return halo, saved


def select_candidate(
    plan: DQMEPlan, p: Problem, ctx: TorchDistributedContext
) -> tuple[bool, str, dict[str, int]]:
    """Agree on kernel availability before selecting a collective path."""
    blocks, edges = p.auxiliary_count, p.edge_count
    scalar = p.initial.element_size()
    size = p.initial.numel() * scalar
    dense = direct_storage(blocks, edges, scalar, size, 1, bool(p.fermionic))
    projected = paired = False
    if (
        p.fermionic
        and ctx.backend == "nccl"
        and ctx.node_count == 1
        and plan.tier_search is None
        and plan.memory_limit_bytes is None
    ):
        # Independent capabilities share one collective. Multi-orbital
        # sectors reduce traffic without using the two-level projection.
        flags = torch.tensor(
            [
                int(p.initial.shape == (2, 2) and plan.local_kernel == "triton_csr"),
                int(preserves_parity(p)),
            ],
            device=ctx.device,
        )
        dist.all_reduce(flags, op=dist.ReduceOp.MIN, group=ctx.process_group)
        projected, paired = map(bool, flags.tolist())
    use, reason, estimate = select_distribution(
        modes=sum(p.mode_counts),
        tier=p.max_tier,
        blocks=blocks,
        edges=edges,
        block_bytes=size,
        ranks=ctx.world_size,
        cuda=p.initial.is_cuda,
        dense_bytes=dense,
        graded=bool(p.fermionic),
        budget=plan.memory_limit_bytes,
        projected=projected,
        paired=paired,
        cuda_graph=plan.cuda_graph,
    )
    estimate["dense_bytes"] = dense
    return use, reason, estimate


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
    graded: bool = False,
    projected: bool = False,
    paired: bool = False,
    cuda_graph: bool = False,
) -> tuple[bool, str, dict[str, int]]:
    """Compare per-stage work and halo bounds without constructing a partition."""
    wire = block_bytes // 2 if paired else block_bytes
    halo, saved = _traffic(modes, tier, blocks, edges, wire, ranks, graded)
    # H800 fixed RK4 crossover was marginal at 27,132 blocks and clear
    # at 77,520. Avoid splitting below one CSR tile per CUDA rank.
    floor = max(32768, 1024 * ranks) if cuda else 1024
    # A projected two-level block is much cheaper than a generic dense map.
    # Eager launches have a higher crossover. Two peers save at most half
    # the local work even with graph replay.
    if projected:
        floor = max(floor, 96 * 1024 if cuda_graph and ranks >= 4 else 192 * 1024)
    if projected and paired:
        # Compact local stages leave less compute to amortize the exchange.
        if not cuda_graph or ranks < 4:
            floor = max(floor, 256 * 1024)
        elif ranks < 8:
            floor = max(floor, 128 * 1024)
    info = dict(
        parity_eligible=int(paired),
        two_level_projection=int(projected),
        cuda_graph=int(cuda_graph),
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


def _can_narrow(ctx: TorchDistributedContext) -> bool:
    return (
        ctx.backend == "nccl"
        and ctx.world_size > 2
        and ctx.node_count == 1
        and _new_group_admissible()
    )


def choose_workers(
    ctx: TorchDistributedContext,
    p: Problem,
    budget: int | None,
    estimate: dict[str, int],
) -> int:
    """Bound the useful width of an already admitted automatic shard."""
    ranks = ctx.world_size
    # Explicit memory limits retain the original per-rank storage guarantee.
    # Adaptive time stepping needs every rank in its retry/error reductions.
    if budget is not None or p.rk_tolerance is not None or not _can_narrow(ctx):
        return ranks
    blocks = estimate["blocks"]
    edges = estimate["edges"]
    size = p.initial.numel() * p.initial.element_size()
    if estimate.get("parity_eligible"):
        size //= 2
    # Heuristic for narrow CUDA matrices. Reverse halo exchange and the
    # gradient reductions require more work per rank to amortize launch cost.
    training = p.require_gradients or has_live_inputs(p)
    target = 24576 if training else 16384
    if estimate.get("two_level_projection") and estimate["cuda_graph"]:
        target = 12288
    work = blocks * min(4, max(1, size // 64))
    estimate.update(target_work_per_worker=target, gradient_exchange=int(training))
    width = ranks
    while True:
        halo, saved = _traffic(
            estimate["modes"], p.max_tier, blocks, edges, size, width, bool(p.fermionic)
        )
        # Reserve headroom for the reverse exchange in training. Compare
        # against forward savings only, a conservative communication bound.
        if width == 2 or (
            work >= width * target and halo * (1 + int(training)) < saved
        ):
            estimate.update(
                halo_upper_bytes_per_stage=halo, ideal_saved_edge_bytes_per_rank=saved
            )
            break
        width = max(2, width // 2)
    return width


@dataclass(frozen=True, eq=False)
class Shard:
    context: TorchDistributedContext
    part: Partition
    workers: int
    block_bytes: int
    samples: int
    differentiable: bool
    checkpoint_intervals: int
    interval_bytes: int
    scalar_bytes: int
    fused_bytes: int
    policy: TierSearch | None = None
    probing: bool = False
    parity: ParityLayout | None = None

    @property
    def storage_bytes(self) -> int:
        return self.block_bytes if self.parity is None else self.block_bytes // 2

    @property
    def local_bytes(self) -> int:
        return self.part.size * self.storage_bytes

    @property
    def minimum_bytes(self) -> int:
        return (
            _storage(self.part, self.storage_bytes, self.scalar_bytes)
            + self.fused_bytes
            + (0 if self.parity is None else self.parity.bits.nbytes)
            + max(0, self.checkpoint_intervals - 1) * self.local_bytes
        )

    def summary(self, *, cuda_graph: bool, adaptive: bool = False) -> dict[str, Any]:
        c = self.context
        p = self.part
        stages = 4 * SUBSTEPS_PER_INTERVAL
        warmup = stages if cuda_graph and self.samples > 1 else 0
        saved = int(not cuda_graph and self.samples > 1)
        calls = (self.samples - 1) * stages - saved
        replay = max(0, self.checkpoint_intervals * stages - saved)
        if c.rank >= self.workers:
            calls = saved = replay = warmup = 0
        wire = self.storage_bytes
        info: dict[str, Any] = dict(
            halo_encoding="dense" if self.parity is None else "fermion_parity",
            halo_block_bytes=wire,
            world_size=c.world_size,
            active_ranks=self.workers,
            owns_hierarchy=c.rank < self.workers,
            local_world_size=c.local_world_size,
            node_count=c.node_count,
            rank=c.rank,
            backend=c.backend,
            rank_ownership=[p.start, p.stop],
            block_order="occupation_prefix",
            local_state_bytes=self.local_bytes,
            halo_bytes=sum(p.incoming) * wire,
            halo_exchange="async_overlap_local_generator",
            coupling_kernel=(
                ("triton_csr" if self.fused_bytes else "torch_index_add")
                if p.size
                else None
            ),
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
                    calls * sum(p.incoming) * wire if self.differentiable else 0
                ),
                backward_receive_bytes=(
                    calls * sum(p.outgoing) * wire if self.differentiable else 0
                ),
                backward_reductions=2 if self.differentiable else 0,
                exchanges=calls,
                warmup_exchanges=warmup,
                exchanges_on_graph_reuse=calls if cuda_graph else None,
                send_bytes=calls * sum(p.outgoing) * wire,
                receive_bytes=calls * sum(p.incoming) * wire,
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
    *,
    workers: int | None = None,
    estimate: dict[str, int] | None = None,
) -> Shard:
    ctx = scope()
    block_bytes = p.initial.numel() * p.initial.element_size()
    # Reject impossible allocations before enumerating the hierarchy graph.
    n = p.auxiliary_count
    width = ctx.world_size if workers is None else workers
    start = min(n, (ctx.rank * n + width - 1) // width)
    stop = min(n, ((ctx.rank + 1) * n + width - 1) // width)
    check_memory(ctx, (stop - start) * block_bytes, budget)
    if p.workspace:
        p.workspace.select(p.mode_counts, p.max_tier, ctx.rank, width)
    if ctx.rank >= width:
        local = Partition(n, n, (), (), (), Domain(0, 0, []), False)
    elif p.workspace:
        if p.workspace.partition is None:
            p.workspace.partition = shared_partition(p, ctx.rank, width)
        local = p.workspace.partition
    else:
        align: bool | Literal["orbital"] = bool(
            estimate and estimate.get("two_level_projection") and width >= 4
        )
        if (
            estimate
            and estimate.get("parity_eligible")
            and estimate.get("cuda_graph")
            and p.initial.size(-1) in (4, 8, 16)
            and all(p.fermionic)
            and 4 <= width <= 8
        ):
            align = "orbital"
        local = shared_partition(p, ctx.rank, width, align=align)
    live = has_live_inputs(p)
    intervals = len(p.times) - 1
    boundary = local.size * block_bytes
    edges = sum(map(len, local.domain.edges))
    fused_bytes = 0
    if can_fuse(p.initial, local.domain, live):
        # Each owned endpoint receives a source and two complex weights.
        for i, links in enumerate(local.domain.edges):
            if len(links):
                directed = int((links[:, :2] < local.size).sum())
                fused_bytes += 8 * (local.size + 1) * (
                    2 if p.fermionic and p.fermionic[i] else 1
                ) + directed * (16 + 2 * p.initial.element_size())
    # Both paths retain stage inputs and left/right products. The fused
    # adjoint reuses its CSR data instead of saving gathered edge matrices.
    stages = 4 * SUBSTEPS_PER_INTERVAL
    edge_buffers = 0 if fused_bytes else 4 * edges
    saved = (
        stages
        * block_bytes
        * (
            2 * local.size
            + 3 * (len(local.domain.edges) + sum(p.fermionic)) * local.domain.total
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
    pack = budget is None and policy is None and preserves_parity(p)
    request = torch.tensor(
        [
            int(not pack),
            count,
            mode,
            -mode,
            width,
            -width,
            sum(local.outgoing),
            sum(local.incoming),
            local.domain.total,
            edges,
        ],
        device=ctx.device,
        dtype=torch.int64,
    )
    dist.all_reduce(request, op=dist.ReduceOp.MAX, group=ctx.process_group)
    (
        dense,
        count,
        high,
        negative_low,
        largest,
        negative_smallest,
        sent,
        received,
        rows,
        links,
    ) = request.tolist()
    wire = block_bytes if dense else block_bytes // 2
    if estimate is not None:
        estimate.update(
            peak_send_bytes_per_stage=sent * wire,
            peak_receive_bytes_per_stage=received * wire,
            peak_rows_with_halo=rows,
            peak_local_links=links,
        )
    if largest != -negative_smallest:
        raise ValueError("all ranks must use identical DQME worker counts")
    if high != -negative_low:
        raise ValueError(
            "all ranks must use identical gradient_checkpointing and tier selection"
        )
    return Shard(
        ctx,
        local,
        width,
        block_bytes,
        len(p.times),
        live,
        count,
        saved if live else 0,
        p.initial.element_size(),
        fused_bytes,
        policy,
        parity=None if dense else ParityLayout.build(p, local),
    )


def _storage(part: Partition, block: int, scalar: int) -> int:
    return part.domain.total * (block + scalar) + sum(map(len, part.domain.edges)) * (
        (32 + 4 * scalar) if part.graded else (16 + 3 * scalar)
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
    workers: int | None = None,
    replay: bool = False,
    packed: bool = False,
) -> bool:
    """Check identical physical inputs before variable-size collectives."""
    digest = hashlib.sha256(
        str(
            (
                policy,
                training,
                probing,
                workers,
                packed,
                p.rk_tolerance,
                p.mode_counts,
                p.fermionic,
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
    token = torch.tensor(
        [*digest.digest(), int(replay)], device=c.device, dtype=torch.uint8
    )
    tokens = [torch.empty_like(token) for _ in range(c.world_size)]
    dist.all_gather(tokens, token, group=c.process_group)
    if any(not torch.equal(token[:-1], other[:-1]) for other in tokens):
        raise ValueError("all ranks must supply identical DQME inputs")
    # NCCL warmup and capture issue collectives too. A cache miss on one
    # rank must invalidate graph replay on every participant.
    return cuda_graph and all(bool(other[-1]) for other in tokens)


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
    prepared: PreparedRK4 | None = None,
    rk_steps: list[RK4Interval] | None = None,
) -> torch.Tensor:
    ctx = scope()
    if ctx is not shard.context:
        raise CapabilityError(
            "execute the sharded plan in its original distributed scope"
        )
    from .graph import capture_interval

    reuse = _verify(
        p,
        ctx,
        cuda_graph,
        shard.checkpoint_intervals,
        shard.policy,
        shard.differentiable,
        shard.probing,
        shard.workers,
        prepared is not None and prepared.replay is not None,
        shard.parity is not None,
    )
    if shard.parity is not None and not preserves_parity(p):
        raise ValueError("DQME parity changed, rebuild the sharded plan")
    if prepared is not None and not reuse:
        prepared.replay = None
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
    worker = ctx
    if shard.workers < ctx.world_size:
        transport = _prefix_group(ctx, shard.workers)
        worker = replace(ctx, world_size=shard.workers, process_group=transport)

    def exchange(payload: torch.Tensor) -> Callable[[], torch.Tensor]:
        received = payload.new_empty(sum(part.incoming), *payload.shape[1:])
        work = dist.all_to_all_single(
            torch.view_as_real(received),
            torch.view_as_real(payload.detach()),
            list(part.incoming),
            list(part.outgoing),
            group=worker.process_group,
            async_op=True,
        )

        if work is None:
            raise RuntimeError("asynchronous halo exchange returned no work handle")

        def finish() -> torch.Tensor:
            # NCCL inserts a dependency on the current compute stream.
            # Gloo waits on the host before exposing received data.
            work.wait()
            if differentiable:
                return shard_grad.receive(worker, part, payload, received)
            return received

        return finish

    def global_error(delta: torch.Tensor) -> torch.Tensor:
        return global_max(delta.abs().amax(), ctx)

    if ctx.rank < shard.workers:
        if cuda_graph and prepared is not None and prepared.replay is None:
            _track_collective_cache(prepared)
        result, finite = evolve_local(
            p,
            part,
            exchange,
            capture=capture_interval if cuda_graph else None,
            prepared=prepared,
            parity=shard.parity,
            checkpoint_intervals=shard.checkpoint_intervals if differentiable else 0,
            error_norm=global_error,
            rk_steps=rk_steps,
        )
    else:
        # Readout broadcasts the owner's trajectory. A zero dependency keeps
        # non-workers in the parent input-gradient reduction during backward.
        result = (p.initial * 0).expand(len(p.times), *p.initial.shape).contiguous()
        finite = torch.ones((), dtype=torch.bool, device=p.initial.device)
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
