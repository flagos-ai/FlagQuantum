"""Group-scoped execution of a single partitioned density hierarchy."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.errors import CapabilityError, PlanningError
from flagquantum.simulation.dynamics.dqme.evolution import Problem
from flagquantum.simulation.dynamics.dqme.shard import (
    Partition,
    evolve_local,
    partition,
)
from flagquantum.simulation.dynamics.integrators import SUBSTEPS_PER_INTERVAL

from ..distributed.context import TorchDistributedContext
from ..distributed.scope_state import active_distributed_context


def scope() -> TorchDistributedContext:
    ctx = active_distributed_context()
    if ctx is None or not ctx.initialized or ctx.world_size < 2:
        raise CapabilityError(
            "shard_hierarchy requires a multi-rank fq.distributed scope"
        )
    return ctx


@dataclass(frozen=True, eq=False)
class Shard:
    context: TorchDistributedContext
    part: Partition
    block_bytes: int
    samples: int

    @property
    def local_bytes(self) -> int:
        return self.part.size * self.block_bytes

    def summary(self) -> dict[str, Any]:
        c = self.context
        p = self.part
        calls = (self.samples - 1) * 4 * SUBSTEPS_PER_INTERVAL
        return dict(
            world_size=c.world_size,
            local_world_size=c.local_world_size,
            node_count=c.node_count,
            rank=c.rank,
            backend=c.backend,
            rank_ownership=[p.start, p.stop],
            block_order="occupation_prefix",
            local_state_bytes=self.local_bytes,
            halo_bytes=sum(p.incoming) * self.block_bytes,
            communication=dict(
                exchanges=calls,
                send_bytes=calls * sum(p.outgoing) * self.block_bytes,
                receive_bytes=calls * sum(p.incoming) * self.block_bytes,
                physical_broadcast_bytes=self.samples * self.block_bytes,
            ),
            distribution_semantics="sharded_across_ranks",
            scalability_claim_allowed=False,
            blockers=["forward_only", "scaling_not_established"],
        )


def prepare(p: Problem, budget: int | None) -> Shard:
    ctx = scope()
    block_bytes = p.initial.numel() * p.initial.element_size()
    # Reject impossible allocations before enumerating the hierarchy graph.
    n = p.auxiliary_count
    start = (ctx.rank * n + ctx.world_size - 1) // ctx.world_size
    stop = ((ctx.rank + 1) * n + ctx.world_size - 1) // ctx.world_size
    check_memory(ctx, (stop - start) * block_bytes, budget)
    local = partition(p, ctx.rank, ctx.world_size)
    return Shard(ctx, local, block_bytes, len(p.times))


def check_memory(c: TorchDistributedContext, amount: int, budget: int | None) -> None:
    """All ranks must refuse together when even one shard exceeds its budget."""
    fits = torch.tensor(
        int(budget is None or amount <= budget), device=c.device, dtype=torch.int32
    )
    dist.all_reduce(fits, op=dist.ReduceOp.MIN, group=c.process_group)
    if not fits.item():
        raise PlanningError("a hierarchy shard exceeds memory_limit_bytes")


def _verify(p: Problem, c: TorchDistributedContext) -> None:
    """Check identical physical inputs before variable-size collectives."""
    digest = hashlib.sha256(str((p.mode_counts, p.max_tier, len(p.collapse))).encode())
    for value in (
        p.times,
        p.initial,
        *p.coefficients,
        p.hamiltonian,
        *p.couplings,
        *p.collapse,
    ):
        if isinstance(value, torch.Tensor):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(
                value.detach()
                .resolve_conj()
                .resolve_neg()
                .cpu()
                .contiguous()
                .numpy()
                .tobytes()
            )
        else:
            digest.update(repr(value.terms).encode())
    token = torch.tensor(list(digest.digest()), device=c.device, dtype=torch.uint8)
    tokens = [torch.empty_like(token) for _ in range(c.world_size)]
    dist.all_gather(tokens, token, group=c.process_group)
    if any(not torch.equal(token, other) for other in tokens):
        raise ValueError("all ranks must supply identical DQME inputs")


def run_shard(p: Problem, shard: Shard) -> torch.Tensor:
    ctx = scope()
    if ctx is not shard.context:
        raise CapabilityError(
            "execute the sharded plan in its original distributed scope"
        )
    _verify(p, ctx)
    part = shard.part
    group = ctx.process_group

    def exchange(payload: torch.Tensor) -> torch.Tensor:
        received = payload.new_empty(sum(part.incoming), *payload.shape[1:])
        dist.all_to_all_single(
            torch.view_as_real(received),
            torch.view_as_real(payload),
            list(part.incoming),
            list(part.outgoing),
            group=group,
        )
        return received

    result, finite = evolve_local(p, part, exchange)
    valid = finite.to(torch.int32)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN, group=group)
    if not valid.item():
        raise ValueError("nonfinite sharded DQME trajectory")
    src = 0 if group is None else dist.get_global_rank(group, 0)
    dist.broadcast(torch.view_as_real(result), src=src, group=group)
    return result
