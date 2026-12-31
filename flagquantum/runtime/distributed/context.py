"""Process-group lifecycle and placement context for distributed execution."""

from __future__ import annotations

import datetime
import hashlib
import os
import socket
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol
from weakref import WeakValueDictionary

import torch
import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.compute.local.pytorch import cuda_set_device
from flagquantum.errors import CapabilityError, ValidationError
from flagquantum.runtime.distributed import placement as _placement

from .._env import env_int, first_env_int, optional_env_int
from .flagos_runtime import activate_flagos_device, is_flagos_request
from .identity import DistributedIdentity, build_distributed_identity
from .scope_state import (
    _bind_active_distributed_context,
    _require_new_group_admissible,
    _reset_active_distributed_context,
    active_distributed_context,
)


@dataclass(frozen=True)
class TorchDistributedContext:
    """torch.distributed execution context used by FlagQuantum distributed modes."""

    rank: int
    world_size: int
    local_rank: int
    backend: str
    device: torch.device
    initialized: bool
    initialized_by_flagquantum: bool = False
    node_rank: int = 0
    local_world_size: int = 1
    node_count: int = 1
    hostname: str = ""
    identity: DistributedIdentity | None = None
    process_group: Any | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "local_world_size": self.local_world_size,
            "node_rank": self.node_rank,
            "node_count": self.node_count,
            "hostname": self.hostname,
            "backend": self.backend,
            "device": str(self.device),
            "initialized": self.initialized,
            "initialized_by_flagquantum": self.initialized_by_flagquantum,
            "distributed_identity": (
                self.identity.to_dict() if self.identity is not None else None
            ),
        }


def torch_distributed_is_available() -> bool:
    """Return whether torch.distributed can be used in this runtime."""

    return bool(dist.is_available())


def _default_device_type() -> str:
    return "cuda" if get_platform_runtime("cuda").is_available() else "cpu"


def _infer_backend(
    device: torch.device | str | None = None,
    backend: str | None = None,
    *,
    logical_device_type: str | None = None,
) -> str:
    explicit = str(backend).strip().lower() if backend is not None else None
    device_type = (
        logical_device_type or torch.device(device or _default_device_type()).type
    )
    if device_type == "flagos":
        if explicit not in (None, "flagos"):
            raise ValueError(
                "flagos distributed execution requires backend='flagos'; "
                f"received {backend!r}"
            )
        return "flagos"
    if explicit == "flagos":
        raise ValueError("backend='flagos' requires device='flagos:<local_rank>'")
    if explicit is not None:
        return explicit
    return (
        "nccl"
        if device_type == "cuda" and get_platform_runtime("cuda").is_available()
        else "gloo"
    )


def _normalized_active_backend() -> str:
    return str(dist.get_backend()).strip().lower()


_PUBLIC_BACKENDS = frozenset({"auto", "flagos", "nccl", "gloo"})


def _validate_positive_int(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValidationError(f"{name} must be a positive integer")
    return value


def _validate_rank(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"{name} must be a non-negative integer")
    return value


def _environment_int(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValidationError(
            f"{name} environment variable must be an integer"
        ) from error
    if parsed < 0:
        raise ValidationError(f"{name} environment variable must be non-negative")
    return parsed


def _agree_with_environment(
    name: str,
    explicit: int | None,
    environment_name: str,
) -> None:
    environment = _environment_int(environment_name)
    if explicit is not None and environment is not None and explicit != environment:
        raise ValidationError(
            f"{name}={explicit} conflicts with {environment_name}={environment}"
        )


def _normalize_public_backend(backend: str | None) -> str:
    if backend is None:
        return "auto"
    if not isinstance(backend, str):
        raise ValidationError("backend must be a string or None")
    normalized = backend.strip().lower() or "auto"
    if normalized not in _PUBLIC_BACKENDS:
        raise CapabilityError(
            f"backend={backend!r} is unsupported; expected auto, flagos, nccl, or gloo"
        )
    return normalized


def _group_backend(process_group: Any | None) -> str:
    try:
        value = dist.get_backend(process_group)
    except Exception as error:
        raise ValidationError(
            "process_group must be a valid torch.distributed ProcessGroup"
        ) from error
    normalized = str(value).strip().lower().split(":", 1)[-1]
    if normalized not in {"flagos", "nccl", "gloo"}:
        raise CapabilityError(
            f"backend={normalized!r} is unsupported for process_group"
        )
    return normalized


def _group_rank(process_group: Any | None) -> int:
    try:
        return int(dist.get_rank(process_group))
    except Exception as error:
        raise ValidationError(
            "process_group must be a valid torch.distributed ProcessGroup"
        ) from error


def _group_world_size(process_group: Any | None) -> int:
    try:
        return int(dist.get_world_size(process_group))
    except Exception as error:
        raise ValidationError(
            "process_group must be a valid torch.distributed ProcessGroup"
        ) from error


def _resolve_device_request(
    device: torch.device | str | None,
    *,
    backend: str,
    local_rank: int,
) -> tuple[torch.device, str | None]:
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        if backend == "flagos":
            return torch.device("cpu"), "flagos"
        if backend == "nccl":
            return torch.device("cuda", local_rank), None
        if backend == "gloo":
            return torch.device("cpu"), None
        default_type = _default_device_type()
        if default_type == "cuda":
            return torch.device("cuda", local_rank), None
        return torch.device("cpu"), None
    if isinstance(device, str):
        text = device.strip().lower()
        if text.startswith("flagos"):
            suffix = text.partition(":")[2]
            if suffix and (not suffix.isdigit() or int(suffix) != local_rank):
                raise ValidationError(
                    f"device={device!r} conflicts with local_rank={local_rank}"
                )
            return torch.device("cpu"), "flagos"
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValidationError(
            f"device={device!r} is not a valid torch device"
        ) from error
    if resolved.type == "flagos":
        if resolved.index is not None and int(resolved.index) != local_rank:
            raise ValidationError(
                f"device={device!s} conflicts with local_rank={local_rank}"
            )
        return torch.device("cpu"), "flagos"
    if resolved.type == "cuda":
        if not get_platform_runtime("cuda").is_available():
            raise CapabilityError(f"device={device!r} is unavailable on this host")
        if resolved.index is None:
            resolved = torch.device("cuda", local_rank)
    return resolved, None


def _validate_backend_device_pair(
    backend: str,
    device: torch.device,
    *,
    logical_type: str | None,
) -> None:
    effective_type = logical_type or device.type
    if backend == "nccl" and effective_type != "cuda":
        raise CapabilityError(
            "backend='nccl' is incompatible with "
            f"device={device!s}; nccl requires a CUDA device"
        )
    if backend == "flagos" and effective_type != "flagos":
        raise CapabilityError(
            "backend='flagos' is incompatible with "
            f"device={device!s}; use device='flagos:<local_rank>'"
        )
    if backend == "gloo" and effective_type != "cpu":
        raise CapabilityError(
            "backend='gloo' is incompatible with "
            f"device={device!s}; gloo scopes require a CPU device"
        )


def _resolve_scope_backend(
    requested: str,
    *,
    process_group: Any | None,
    device: torch.device | None,
    logical_type: str | None,
) -> str:
    if process_group is not None:
        group_backend = _group_backend(process_group)
        if requested != "auto" and requested != group_backend:
            raise ValidationError(
                f"backend={requested!r} conflicts with process_group backend "
                f"{group_backend!r}"
            )
        return group_backend
    if requested != "auto":
        return requested
    effective_type = logical_type or (
        device.type if device is not None else _default_device_type()
    )
    if effective_type == "flagos":
        return "flagos"
    if effective_type == "cuda" and get_platform_runtime("cuda").is_available():
        return "nccl"
    return "gloo"


def _activate_scope_device(
    device: torch.device,
    *,
    backend: str,
    local_rank: int,
    logical_type: str | None,
) -> tuple[torch.device, Mapping[str, Any]]:
    effective_type = logical_type or device.type
    flagos_requested = backend == "flagos" or effective_type == "flagos"
    if flagos_requested:
        if backend != "flagos":
            raise CapabilityError(
                f"backend={backend!r} is incompatible with device={device!s}"
            )
        try:
            resolved, identity = activate_flagos_device(local_rank)
        except (RuntimeError, ValueError) as error:
            raise CapabilityError(
                f"device='flagos:{local_rank}' is unavailable: {error}"
            ) from error
        return resolved, identity
    _validate_backend_device_pair(backend, device, logical_type=logical_type)
    if device.type == "cuda":
        if not get_platform_runtime("cuda").is_available():
            raise CapabilityError(
                f"device={device!s} is unavailable because torch.cuda is not available"
            )
        index = device.index if device.index is not None else local_rank
        cuda_set_device(index)
        return torch.device("cuda", index), {}
    return device, {}


def _validate_launcher_configuration(
    *,
    rank: int | None,
    world_size: int | None,
    local_rank: int | None,
) -> tuple[int, int, int]:
    rank = _validate_rank("rank", rank)
    world_size = _validate_positive_int("world_size", world_size)
    local_rank = _validate_rank("local_rank", local_rank)
    _agree_with_environment("rank", rank, "RANK")
    _agree_with_environment("world_size", world_size, "WORLD_SIZE")
    _agree_with_environment("local_rank", local_rank, "LOCAL_RANK")

    environment_world = _environment_int("WORLD_SIZE")
    environment_rank = _environment_int("RANK")
    environment_local_rank = _environment_int("LOCAL_RANK")
    if environment_world == 0:
        raise ValidationError("WORLD_SIZE environment variable must be positive")
    launcher_fields = (
        (environment_world, "WORLD_SIZE"),
        (environment_rank, "RANK"),
        (environment_local_rank, "LOCAL_RANK"),
    )
    present_fields = [name for value, name in launcher_fields if value is not None]
    if present_fields and len(present_fields) != len(launcher_fields):
        missing = next(name for value, name in launcher_fields if value is None)
        raise ValidationError(
            "launcher environment is incomplete: "
            f"{', '.join(present_fields)} present but {missing} is missing"
        )
    environment_has_launch = any(
        value is not None
        for value in (environment_world, environment_rank, environment_local_rank)
    )
    if world_size is None and (rank is not None or local_rank is not None):
        raise ValidationError(
            "world_size is required when rank or local_rank is specified"
        )
    resolved_world_size = (
        world_size if world_size is not None else environment_world or 1
    )
    resolved_rank = rank if rank is not None else environment_rank or 0
    resolved_local_rank = (
        local_rank
        if local_rank is not None
        else (
            environment_local_rank
            if environment_local_rank is not None
            else resolved_rank
        )
    )
    if (
        resolved_world_size > 1
        and world_size is not None
        and rank is None
        and not environment_has_launch
    ):
        raise ValidationError("rank is required when world_size is greater than one")
    if resolved_rank >= resolved_world_size:
        raise ValidationError(
            f"rank={resolved_rank} must be less than world_size={resolved_world_size}"
        )
    if resolved_local_rank >= resolved_world_size:
        raise ValidationError(
            f"local_rank={resolved_local_rank} must be less than "
            f"world_size={resolved_world_size}"
        )
    return resolved_rank, resolved_world_size, resolved_local_rank


def _context_matches_active_scope(
    active: TorchDistributedContext,
    *,
    backend: str | None,
    world_size: int | None,
    rank: int | None,
    local_rank: int | None,
    device: torch.device | str | None,
) -> TorchDistributedContext:
    world_size = _validate_positive_int("world_size", world_size)
    rank = _validate_rank("rank", rank)
    local_rank = _validate_rank("local_rank", local_rank)
    requested_backend = None
    if backend is not None:
        normalized_backend = _normalize_public_backend(backend)
        if normalized_backend != "auto":
            requested_backend = normalized_backend
        else:
            requested_backend = None
    if requested_backend is not None and requested_backend != active.backend:
        raise ValidationError(
            f"backend={backend!r} conflicts with active distributed scope "
            f"backend={active.backend!r}"
        )
    if world_size is not None and int(world_size) != active.world_size:
        raise ValidationError(
            f"world_size={world_size} conflicts with active distributed scope "
            f"world_size={active.world_size}"
        )
    if rank is not None and int(rank) != active.rank:
        raise ValidationError(
            f"rank={rank} conflicts with active distributed scope rank={active.rank}"
        )
    if local_rank is not None and int(local_rank) != active.local_rank:
        raise ValidationError(
            f"local_rank={local_rank} conflicts with active distributed scope "
            f"local_rank={active.local_rank}"
        )
    if device is not None and str(device).strip().lower() != "auto":
        requested_device, logical_type = _resolve_device_request(
            device,
            backend=active.backend,
            local_rank=active.local_rank,
        )
        if logical_type == "flagos":
            if active.backend != "flagos":
                raise ValidationError(
                    f"device={device!s} conflicts with active distributed scope "
                    f"backend={active.backend!r}"
                )
            return active
        if active.backend == "flagos" or requested_device.type == "flagos":
            raise ValidationError(
                f"device={device!s} conflicts with active distributed scope "
                f"device={active.device!s}"
            )
        requested_index = requested_device.index
        active_index = active.device.index
        if requested_device.type != active.device.type or (
            requested_index is not None
            and active_index is not None
            and requested_index != active_index
        ):
            raise ValidationError(
                f"device={device!s} conflicts with active distributed scope "
                f"device={active.device!s}"
            )
    return active


class _CollectiveCache(Protocol):
    def release_collectives(self) -> None: ...


# Never extend a plan's lifetime. A retained result may outlive its transport,
# but a graph containing NCCL calls must be dropped before communicator teardown.
_COLLECTIVE_CACHES: ContextVar[WeakValueDictionary[int, _CollectiveCache] | None] = (
    ContextVar("collective_caches", default=None)
)


def _track_collective_cache(cache: _CollectiveCache) -> None:
    caches = _COLLECTIVE_CACHES.get()
    if caches is not None:
        caches[id(cache)] = cache


@contextmanager
def _collective_cache_lifetime() -> Iterator[None]:
    caches: WeakValueDictionary[int, _CollectiveCache] = WeakValueDictionary()
    token = _COLLECTIVE_CACHES.set(caches)
    try:
        yield
    finally:
        _COLLECTIVE_CACHES.reset(token)
        for cache in list(caches.values()):
            cache.release_collectives()


# A child transport must survive the forward call for autograd and must
# be destroyed before its parent. Reuse it across solves in this scope.
_PREFIX_GROUPS: ContextVar[dict[int, Any] | None] = ContextVar(
    "prefix_groups", default=None
)


@contextmanager
def _prefix_group_lifetime() -> Iterator[None]:
    groups: dict[int, Any] = {}
    token = _PREFIX_GROUPS.set(groups)
    try:
        yield
    finally:
        _PREFIX_GROUPS.reset(token)
        for group in reversed(groups.values()):
            if group != dist.GroupMember.NON_GROUP_MEMBER and dist.is_initialized():
                dist.destroy_process_group(group)


def _prefix_group(context: TorchDistributedContext, size: int) -> Any:
    """Collectively obtain the first size ranks of a full-world scope."""
    groups = _PREFIX_GROUPS.get()
    if (
        groups is None
        or active_distributed_context() is not context
        or not 1 < size < context.world_size
    ):
        raise RuntimeError("invalid distributed prefix group request")
    _require_new_group_admissible("prefix group")
    if size not in groups:
        parent = context.process_group
        assert parent is not None
        ranks = [dist.get_global_rank(parent, i) for i in range(size)]
        groups[size] = dist.new_group(ranks=ranks, backend=context.backend)
    return groups[size]


def _destroy_scope_groups(
    *,
    owned_group: Any | None,
    initialized_default: bool,
) -> None:
    """Destroy only process groups created by the scope."""

    if not dist.is_available():
        return
    if owned_group is not None and dist.is_initialized():
        dist.destroy_process_group(owned_group)
    if initialized_default and dist.is_initialized():
        dist.destroy_process_group()


@contextmanager
def distributed(
    *,
    backend: str | None = None,
    process_group: Any | None = None,
    world_size: int | None = None,
    rank: int | None = None,
    local_rank: int | None = None,
    device: torch.device | str | None = None,
) -> Iterator[TorchDistributedContext]:
    """Bind a validated distributed execution scope for the enclosed block.

    Caller-owned process groups are attached without taking ownership. When
    ``process_group`` is omitted, a multi-rank scope creates and destroys only
    the group owned by the scope. A single-rank scope creates no transport.
    """

    if active_distributed_context() is not None:
        raise ValidationError("fq.distributed scopes cannot be nested")
    if not dist.is_available():
        raise CapabilityError("torch.distributed is unavailable in this PyTorch build")

    requested_backend = _normalize_public_backend(backend)
    if process_group is not None and not dist.is_initialized():
        raise ValidationError(
            "process_group requires an initialized torch.distributed runtime"
        )
    if process_group is not None:
        explicit_rank = _validate_rank("rank", rank)
        explicit_world_size = _validate_positive_int("world_size", world_size)
        explicit_local_rank = _validate_rank("local_rank", local_rank)
        group_world_size = _group_world_size(process_group)
        group_rank = _group_rank(process_group)
        if explicit_world_size is not None and explicit_world_size != group_world_size:
            raise ValidationError(
                f"world_size={explicit_world_size} conflicts with process_group "
                f"world size {group_world_size}"
            )
        if explicit_rank is not None and explicit_rank != group_rank:
            raise ValidationError(
                f"rank={explicit_rank} conflicts with process_group rank {group_rank}"
            )
        resolved_rank = group_rank
        resolved_world_size = group_world_size
        resolved_local_rank = (
            explicit_local_rank if explicit_local_rank is not None else group_rank
        )
        if resolved_local_rank >= resolved_world_size:
            raise ValidationError(
                f"local_rank={resolved_local_rank} must be less than "
                f"world_size={resolved_world_size}"
            )
    else:
        resolved_rank, resolved_world_size, resolved_local_rank = (
            _validate_launcher_configuration(
                rank=rank,
                world_size=world_size,
                local_rank=local_rank,
            )
        )

    logical_type = (
        "flagos"
        if isinstance(device, str) and device.strip().lower().startswith("flagos")
        else None
    )
    parsed_device: torch.device | None = None
    if (
        device is not None
        and str(device).strip().lower() != "auto"
        and logical_type != "flagos"
    ):
        try:
            parsed_device = torch.device(device)
        except (RuntimeError, TypeError, ValueError) as error:
            raise ValidationError(
                f"device={device!r} is not a valid torch device"
            ) from error

    owned_group: Any | None = None
    initialized_default = False
    try:
        if process_group is not None:
            group_backend = _group_backend(process_group)
            if requested_backend != "auto" and requested_backend != group_backend:
                raise ValidationError(
                    f"backend={backend!r} conflicts with process_group backend "
                    f"{group_backend!r}"
                )
            resolved_backend = group_backend
        else:
            resolved_backend = _resolve_scope_backend(
                requested_backend,
                process_group=None,
                device=parsed_device,
                logical_type=logical_type,
            )

        resolved_device, logical_type = _resolve_device_request(
            device,
            backend=resolved_backend,
            local_rank=resolved_local_rank,
        )
        if (
            resolved_device.type == "cuda"
            and local_rank is not None
            and resolved_device.index is not None
            and resolved_device.index != resolved_local_rank
        ):
            raise ValidationError(
                f"device={resolved_device!s} conflicts with "
                f"local_rank={resolved_local_rank}"
            )
        resolved_device, platform_identity = _activate_scope_device(
            resolved_device,
            backend=resolved_backend,
            local_rank=resolved_local_rank,
            logical_type=logical_type,
        )

        if process_group is None and resolved_world_size > 1:
            if not dist.is_initialized():
                dist.init_process_group(
                    backend=resolved_backend,
                    init_method="env://",
                    rank=resolved_rank,
                    world_size=resolved_world_size,
                )
                initialized_default = True
            else:
                active_world_size = int(dist.get_world_size())
                active_rank = int(dist.get_rank())
                if active_world_size != resolved_world_size:
                    raise ValidationError(
                        "world_size="
                        f"{resolved_world_size} conflicts with the existing default "
                        f"process group world size {active_world_size}"
                    )
                if active_rank != resolved_rank:
                    raise ValidationError(
                        f"rank={resolved_rank} conflicts with the existing default "
                        f"process group rank {active_rank}"
                    )
            active_backend = _normalized_active_backend()
            if active_backend != resolved_backend:
                raise ValidationError(
                    f"backend={resolved_backend!r} conflicts with the existing "
                    f"default process group backend={active_backend!r}"
                )
            new_group = getattr(dist, "new_group", None)
            if new_group is None:
                raise CapabilityError(
                    "torch.distributed.new_group is unavailable for owned scopes"
                )
            owned_group = new_group(
                ranks=list(range(resolved_world_size)),
                backend=resolved_backend,
            )

        active_group = process_group if process_group is not None else owned_group
        initialized = process_group is not None or resolved_world_size > 1
        local_world_size = max(
            1,
            min(
                resolved_world_size,
                _placement.resolve_local_world_size(resolved_world_size),
            ),
        )
        node_rank = _resolve_node_rank(resolved_rank, local_world_size)
        node_count = _placement.resolve_node_count(
            resolved_world_size, local_world_size
        )
        context = TorchDistributedContext(
            rank=resolved_rank,
            world_size=resolved_world_size,
            local_rank=resolved_local_rank,
            backend=resolved_backend,
            device=resolved_device,
            initialized=initialized,
            initialized_by_flagquantum=owned_group is not None or initialized_default,
            node_rank=node_rank,
            local_world_size=local_world_size,
            node_count=node_count,
            hostname=socket.gethostname(),
            identity=build_distributed_identity(
                outer_backend=resolved_backend,
                logical_device=(
                    f"flagos:{resolved_local_rank}"
                    if resolved_backend == "flagos"
                    else str(resolved_device)
                ),
                rank=resolved_rank,
                world_size=resolved_world_size,
                process_group_initialized=initialized,
                platform_identity=platform_identity,
            ),
            process_group=active_group,
        )
        token = _bind_active_distributed_context(context)
        try:
            with _prefix_group_lifetime(), _collective_cache_lifetime():
                yield context
        except BaseException:
            _reset_active_distributed_context(token)
            try:
                _destroy_scope_groups(
                    owned_group=owned_group,
                    initialized_default=initialized_default,
                )
            except Exception:
                pass
            raise
        else:
            _reset_active_distributed_context(token)
            _destroy_scope_groups(
                owned_group=owned_group,
                initialized_default=initialized_default,
            )
    except BaseException:
        if "context" not in locals():
            try:
                _destroy_scope_groups(
                    owned_group=owned_group,
                    initialized_default=initialized_default,
                )
            except Exception:
                pass
        raise


def _resolve_node_rank(rank: int, local_world_size: int) -> int:
    node_rank = first_env_int("GROUP_RANK", "NODE_RANK")
    if node_rank is not None:
        return max(0, node_rank)
    return int(rank) // max(1, int(local_world_size))


def _rank_node(rank: int, local_world_size: int) -> int:
    return int(rank) // max(1, int(local_world_size))


def _communication_tier(src_rank: int, dst_rank: int, *, local_world_size: int) -> str:
    return (
        "intra_node"
        if _rank_node(src_rank, local_world_size)
        == _rank_node(dst_rank, local_world_size)
        else "inter_node"
    )


def _hostname_sha256(hostname: str) -> str:
    """Identify a host without naming it, so placement evidence is publishable."""

    return hashlib.sha256(hostname.encode("utf-8")).hexdigest() if hostname else ""


def _rank_placement_summary(
    context: TorchDistributedContext | None, *, world_size: int | None = None
) -> dict[str, Any]:
    """The placement a distributed result reports, in publishable form.

    This summary is recorded in result evidence, and result evidence is checked
    in, so it identifies a host by digest rather than by name: two ranks on one
    host and two ranks on two hosts stay distinguishable, and no result summary
    has to be rewritten before it can be shared.
    """

    resolved_world_size = int(
        world_size if world_size is not None else (context.world_size if context else 1)
    )
    local_world_size = context.local_world_size if context else resolved_world_size
    node_count = (
        context.node_count
        if context
        else _placement.resolve_node_count(resolved_world_size, local_world_size)
    )
    return {
        "rank": context.rank if context else 0,
        "local_rank": context.local_rank if context else 0,
        "world_size": resolved_world_size,
        "local_world_size": local_world_size,
        "node_rank": context.node_rank if context else 0,
        "node_count": node_count,
        "hostname_sha256": _hostname_sha256(context.hostname if context else ""),
        "device": str(context.device) if context else "cpu",
        "distributed_identity": (
            context.identity.to_dict()
            if context is not None and context.identity is not None
            else None
        ),
    }


def init_torch_distributed(
    *,
    backend: str | None = None,
    init_method: str = "env://",
    rank: int | None = None,
    world_size: int | None = None,
    local_rank: int | None = None,
    device: torch.device | str | None = None,
    force_initialize: bool = False,
    timeout_seconds: float | None = None,
) -> TorchDistributedContext:
    """Initialize or attach to a torch.distributed process group."""

    active = active_distributed_context()
    if active is not None:
        return _context_matches_active_scope(
            active,
            backend=backend,
            world_size=world_size,
            rank=rank,
            local_rank=local_rank,
            device=device,
        )
    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available in this PyTorch build.")
    env_world_size = env_int("WORLD_SIZE", 1)
    env_rank = env_int("RANK", 0)
    env_local_rank = optional_env_int("LOCAL_RANK")
    world_size = int(world_size if world_size is not None else env_world_size)
    rank = int(rank if rank is not None else env_rank)
    local_rank = int(
        local_rank
        if local_rank is not None
        else env_local_rank if env_local_rank is not None else rank
    )
    local_world_size = _placement.resolve_local_world_size(world_size)
    node_rank = _resolve_node_rank(rank, local_world_size)
    node_count = _placement.resolve_node_count(world_size, local_world_size)
    hostname = socket.gethostname()
    platform_identity: Mapping[str, Any] = {}
    flagos_requested = is_flagos_request(device, backend, local_rank=local_rank)
    if flagos_requested:
        resolved_device, platform_identity = activate_flagos_device(local_rank)
    else:
        resolved_device = torch.device(device or _default_device_type())
    if resolved_device.type == "cuda":
        cuda_set_device(local_rank)
        resolved_device = torch.device("cuda", local_rank)
    resolved_backend = _infer_backend(
        resolved_device,
        backend,
        logical_device_type="flagos" if flagos_requested else resolved_device.type,
    )

    if dist.is_initialized():
        active_backend = _normalized_active_backend()
        if active_backend != resolved_backend:
            raise RuntimeError(
                "active torch.distributed backend does not match the requested "
                f"route: active={active_backend!r}, requested={resolved_backend!r}"
            )

    initialized_by_flagquantum = False
    if (world_size > 1 or force_initialize) and not dist.is_initialized():
        dist.init_process_group(
            backend=resolved_backend,
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=(
                None
                if timeout_seconds is None
                else datetime.timedelta(seconds=float(timeout_seconds))
            ),
        )
        initialized_by_flagquantum = True
    if dist.is_initialized():
        rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
        local_world_size = _placement.resolve_local_world_size(world_size)
        node_rank = _resolve_node_rank(rank, local_world_size)
        node_count = _placement.resolve_node_count(world_size, local_world_size)
    identity = build_distributed_identity(
        outer_backend=resolved_backend,
        logical_device=(
            f"flagos:{local_rank}" if flagos_requested else str(resolved_device)
        ),
        rank=rank,
        world_size=world_size,
        process_group_initialized=dist.is_initialized(),
        platform_identity=platform_identity,
    )
    initialized = dist.is_initialized()
    process_group: Any | None = None
    if initialized:
        world_group = getattr(dist.group, "WORLD", None)
        process_group_type = getattr(dist, "ProcessGroup", None)
        if world_group is not None and (
            process_group_type is None or isinstance(world_group, process_group_type)
        ):
            process_group = world_group
    return TorchDistributedContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        backend=resolved_backend,
        device=resolved_device,
        initialized=initialized,
        initialized_by_flagquantum=initialized_by_flagquantum,
        node_rank=node_rank,
        local_world_size=local_world_size,
        node_count=node_count,
        hostname=hostname,
        identity=identity,
        process_group=process_group,
    )


def destroy_torch_distributed() -> None:
    """Destroy the active torch.distributed process group if initialized."""

    if active_distributed_context() is not None:
        return
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
