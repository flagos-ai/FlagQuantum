"""Validation for runtime-only hybrid parallel process-group topology."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from flagquantum.errors import ExecutionError, ValidationError

if TYPE_CHECKING:
    from ..parallel import HybridParallelPlan


def _resolve_parallel_context_process_group(
    *,
    state_process_group: Any | None,
    plan: HybridParallelPlan,
) -> Any | None:
    import torch.distributed as dist

    from ..distributed.scope_state import (
        active_distributed_context,
        active_process_group,
    )

    scope = active_distributed_context()
    effective_state_group = state_process_group
    if scope is not None and not scope.initialized:
        if plan.world_size != 1:
            raise ExecutionError(
                "multi-rank parallel plan conflicts with a single-rank "
                "fq.distributed scope"
            )
        if plan.state_parallel_size != 1:
            raise ValidationError(
                "state process-group size does not match "
                f"plan.state_parallel_size: 1 != {plan.state_parallel_size}"
            )
        return None
    if scope is not None and effective_state_group is None:
        effective_state_group = active_process_group()

    if not dist.is_initialized():
        if plan.world_size != 1:
            raise ExecutionError(
                "multi-rank parallel plan requires an initialized process group"
            )
        return effective_state_group

    actual_world_size = (
        int(scope.world_size) if scope is not None else int(dist.get_world_size())
    )
    if actual_world_size != plan.world_size:
        raise ValidationError(
            "global process-group size does not match plan.world_size: "
            f"{actual_world_size} != {plan.world_size}"
        )
    group_size = dist.get_world_size(effective_state_group)
    if group_size != plan.state_parallel_size:
        raise ValidationError(
            "state process-group size does not match "
            f"plan.state_parallel_size: {group_size} != {plan.state_parallel_size}"
        )
    actual_rank = int(scope.rank) if scope is not None else int(dist.get_rank())
    if scope is not None and scope.process_group is not None:
        scope_members = tuple(
            int(rank) for rank in dist.get_process_group_ranks(scope.process_group)
        )
        scope_rank_of = {
            global_rank: local_rank
            for local_rank, global_rank in enumerate(scope_members)
        }
    else:
        scope_rank_of = {rank: rank for rank in range(actual_world_size)}
    if effective_state_group is None:
        group_ranks = tuple(range(actual_world_size))
    else:
        get_ranks = getattr(dist, "get_process_group_ranks", None)
        if get_ranks is None:
            raise ExecutionError(
                "PyTorch must expose get_process_group_ranks to validate "
                "hybrid parallel topology"
            )
        members = tuple(int(rank) for rank in get_ranks(effective_state_group))
        try:
            group_ranks = tuple(scope_rank_of[rank] for rank in members)
        except KeyError as error:
            raise ValidationError(
                "state process group is not contained in the active "
                "fq.distributed process group"
            ) from error
    expected = next(
        (group for group in plan.state_groups if actual_rank in group), None
    )
    if expected is None or tuple(group_ranks) != tuple(expected):
        raise ValidationError(
            "state process-group ranks do not match the plan topology: "
            f"actual={group_ranks}, expected={expected}"
        )
    return effective_state_group
