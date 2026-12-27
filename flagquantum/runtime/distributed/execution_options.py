"""Option resolution for distributed runtime execution entrypoints."""

from __future__ import annotations

from typing import Any

import torch

from flagquantum.core._qubit_aliases import warn_qubit_alias
from flagquantum.errors import ExecutionError, ValidationError
from flagquantum.runtime._env import env_int

from .backend_policy import DistributedBackendPolicy
from .placement import resolve_local_world_size
from .scope_state import (
    _resolve_process_group,
    active_distributed_context,
    active_world_size,
)


def _distributed_world_size_from_options(
    options: dict[str, Any],
    *,
    backend_policy: DistributedBackendPolicy,
    default: int = 1,
) -> int:
    """Resolve world size from explicit options, torchrun, or local policy."""

    explicit_world_size: int | None = None
    if "world_size" in options and "world_sz" in options:
        world_size = max(1, int(options["world_size"]))
        world_sz = max(1, int(options["world_sz"]))
        if world_size != world_sz:
            raise ValidationError(
                f"world_size={world_size} conflicts with world_sz={world_sz}"
            )
        explicit_world_size = world_size
    elif "world_size" in options:
        explicit_world_size = max(1, int(options["world_size"]))
    elif "world_sz" in options:
        explicit_world_size = max(1, int(options["world_sz"]))

    scoped_world_size = active_world_size()
    if explicit_world_size is not None:
        if scoped_world_size is not None and explicit_world_size != scoped_world_size:
            raise ValidationError(
                f"world_size={explicit_world_size} conflicts with active "
                f"fq.distributed world_size={scoped_world_size}"
            )
        return explicit_world_size
    if scoped_world_size is not None:
        return max(1, scoped_world_size)
    env_world_size = env_int("WORLD_SIZE", 0)
    if backend_policy.profile == "production" and env_world_size > 0:
        return max(1, env_world_size)
    if backend_policy.profile == "development" and backend_policy.local_world_size > 1:
        return max(1, int(backend_policy.local_world_size))
    return max(1, int(default))


def _distributed_local_world_size(
    *,
    world_size: int,
    backend_policy: DistributedBackendPolicy,
    explicit_policy: bool,
    process_group: Any | None,
) -> int:
    # An inferred policy defaults to WORLD_SIZE, which spans all hosts.
    override = backend_policy.source.get("FQ_LOCAL_WORLD_SIZE")
    if explicit_policy or (override and override.strip()):
        return max(1, min(world_size, backend_policy.local_world_size))
    scope = active_distributed_context()
    if scope is not None and process_group is scope.process_group:
        return max(1, min(world_size, scope.local_world_size))
    return resolve_local_world_size(world_size, subgroup=process_group is not None)


def _production_statevector_options(
    device_options: dict[str, Any],
    *,
    world_size: int,
    measure: bool,
) -> dict[str, Any]:
    process_group = _resolve_process_group(device_options.get("process_group"))
    scope = active_distributed_context()
    if process_group is not None and not torch.distributed.is_initialized():
        raise ExecutionError(
            "process_group requires an initialized torch.distributed runtime"
        )
    if (
        world_size > 1
        and process_group is None
        and not torch.distributed.is_initialized()
    ):
        raise ExecutionError(
            "production distributed statevector execution requires an initialized "
            "torch.distributed process group"
        )
    if process_group is not None:
        actual_world_size = int(torch.distributed.get_world_size(process_group))
    elif scope is not None and not scope.initialized:
        actual_world_size = 1
    elif torch.distributed.is_initialized():
        actual_world_size = int(torch.distributed.get_world_size())
    else:
        actual_world_size = 1
    if actual_world_size != world_size:
        raise ExecutionError(
            "planned distributed world size does not match the active process group: "
            f"{world_size} != {actual_world_size}"
        )
    if measure:
        raise ExecutionError(
            "measure=True is not supported by the rank-local production result; "
            "use a supported distributed observable execution path"
        )
    option_names = {
        "exchange_buffer_bytes",
        "compact_index_threshold",
        "process_group",
        "fuse_cross_shard_gates",
        "pipeline_pair_exchange",
    }
    resolved = {
        name: device_options[name] for name in option_names if name in device_options
    }
    # Runtime owns these production SV aliases through the 0.3.x migration.
    # Remove the legacy branches in 0.4.0 once the migration window closes.
    for option, legacy in (
        ("qubit_layout", "wire_layout"),
        ("preferred_local_qubits", "preferred_local_wires"),
        ("persistent_qubit_layout", "persistent_wire_layout"),
    ):
        if option in device_options and legacy in device_options:
            raise ExecutionError(f"Specify only one of {option} and {legacy}")
        if option in device_options:
            resolved[option] = device_options[option]
        elif legacy in device_options:
            warn_qubit_alias(legacy, option, stacklevel=5)
            resolved[option] = device_options[legacy]
    if process_group is not None:
        resolved["process_group"] = process_group
    return resolved
