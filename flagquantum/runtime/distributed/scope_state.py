"""Active FlagQuantum distributed scope for the current execution context."""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .context import TorchDistributedContext


_ACTIVE_DISTRIBUTED_CONTEXT: ContextVar[TorchDistributedContext | None] = ContextVar(
    "flagquantum_active_distributed_context", default=None
)


def active_distributed_context() -> TorchDistributedContext | None:
    """Return the distributed context entered by ``fq.distributed``, if any."""

    return _ACTIVE_DISTRIBUTED_CONTEXT.get()


def active_process_group() -> Any | None:
    """Return the process group bound by the active scope, if it has transport."""

    context = _ACTIVE_DISTRIBUTED_CONTEXT.get()
    if context is None or not context.initialized:
        return None
    return context.process_group


def active_world_size() -> int | None:
    """Return the rank count declared by the active scope, if any."""

    context = _ACTIVE_DISTRIBUTED_CONTEXT.get()
    return None if context is None else int(context.world_size)


def active_rank() -> int | None:
    """Return the group-local rank declared by the active scope, if any."""

    context = _ACTIVE_DISTRIBUTED_CONTEXT.get()
    return None if context is None else int(context.rank)


def has_active_distributed_context() -> bool:
    """Return whether execution is inside an ``fq.distributed`` scope."""

    return _ACTIVE_DISTRIBUTED_CONTEXT.get() is not None


def _resolve_process_group(process_group: Any | None = None) -> Any | None:
    """Resolve an explicit group, falling back to the active scope's group."""

    return active_process_group() if process_group is None else process_group


def _collective_enabled(process_group: Any | None = None) -> bool:
    """Return whether a collective may use the resolved communication group.

    An initialized single-rank ``fq.distributed`` scope has no process group of
    its own and must mask any unrelated default group installed by the caller.
    """

    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return False
    context = active_distributed_context()
    if process_group is None and context is not None:
        return bool(context.initialized and context.process_group is not None)
    return True


def _collective_rank(process_group: Any | None = None) -> int:
    """Return a group-local rank, using the active scope when no group is given."""

    import torch.distributed as dist

    context = active_distributed_context()
    if not _collective_enabled(process_group):
        return int(context.rank) if process_group is None and context is not None else 0
    group = _resolve_process_group(process_group)
    if group is None:
        return int(dist.get_rank())
    return int(dist.get_rank(group=group))


def _collective_world_size(process_group: Any | None = None) -> int:
    """Return a group-local rank count, using the active scope when possible."""

    import torch.distributed as dist

    context = active_distributed_context()
    if not _collective_enabled(process_group):
        if process_group is None and context is not None:
            return int(context.world_size)
        scoped_world_size = active_world_size()
        return 1 if scoped_world_size is None else scoped_world_size
    group = _resolve_process_group(process_group)
    if group is None:
        return int(dist.get_world_size())
    return int(dist.get_world_size(group=group))


def _collective_local_world_size(world_size: int, process_group: Any | None) -> int:
    """Recognize full-world groups without guessing a subgroup's host layout."""
    import torch.distributed as dist

    from .placement import resolve_local_world_size

    group = _resolve_process_group(process_group)
    scope = active_distributed_context()
    if (
        scope is not None
        and scope.initialized_by_flagquantum
        and group is scope.process_group
    ):
        # An owned scope creates a new group containing all ranks in order.
        return max(1, min(world_size, scope.local_world_size))
    return resolve_local_world_size(
        world_size, subgroup=group is not None and group is not dist.group.WORLD
    )


def _group_global_rank(process_group: Any | None, rank: int) -> int:
    """Translate a group-local rank to the global rank expected by collectives."""

    import torch.distributed as dist

    if not _collective_enabled(process_group):
        return int(rank)
    group = _resolve_process_group(process_group)
    if group is None:
        return int(rank)
    return int(dist.get_global_rank(group, int(rank)))


def _collective_backend(process_group: Any | None = None) -> str | None:
    """Return the resolved backend name while collectives are live, else None."""

    import torch.distributed as dist

    if not _collective_enabled(process_group):
        return None
    group = _resolve_process_group(process_group)
    if group is None:
        return str(dist.get_backend()).strip().lower()
    return str(dist.get_backend(group=group)).strip().lower()


def _group_global_ranks(process_group: Any | None, ranks: Any) -> tuple[int, ...]:
    """Translate several group-local ranks to default-group global ranks."""

    return tuple(_group_global_rank(process_group, int(rank)) for rank in ranks)


def _new_group_admissible() -> bool:
    """Return whether ``torch.distributed.new_group`` is safe in this scope.

    ``torch.distributed.new_group`` is collective over the default process
    group. A scope that binds a proper subgroup, or a single-rank scope that
    masks an unrelated default group, cannot create a new group without
    involving ranks outside its transport.
    """

    import torch.distributed as dist

    context = active_distributed_context()
    if context is None:
        return True
    if not context.initialized or context.process_group is None:
        return False
    if not dist.is_available() or not dist.is_initialized():
        return False
    try:
        return int(dist.get_world_size(context.process_group)) >= int(
            dist.get_world_size()
        )
    except Exception:
        return False


def _require_new_group_admissible(operation: str) -> None:
    """Fail closed when a scope is narrower than the default process group."""

    if _new_group_admissible():
        return
    context = active_distributed_context()
    if context is not None and not context.initialized:
        detail = "a single-rank fq.distributed scope creates no transport"
    else:
        detail = "the active process group is narrower than the default world group"
    raise RuntimeError(
        f"{operation} cannot create a process group: {detail}; "
        "torch.distributed.new_group is collective over the default world group"
    )


def _bind_active_distributed_context(
    context: TorchDistributedContext,
) -> Token[TorchDistributedContext | None]:
    return _ACTIVE_DISTRIBUTED_CONTEXT.set(context)


def _reset_active_distributed_context(
    token: Token[TorchDistributedContext | None],
) -> None:
    _ACTIVE_DISTRIBUTED_CONTEXT.reset(token)


__all__ = (
    "active_distributed_context",
    "active_process_group",
    "active_rank",
    "active_world_size",
    "has_active_distributed_context",
)
