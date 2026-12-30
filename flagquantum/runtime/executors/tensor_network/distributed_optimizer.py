"""Rank-owned optimizer updates for distributed tensor-network training."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local import get_platform_runtime
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import _resolve_process_group

#: How each sliced-reverse gradient reduction leaves the reduced gradient
#: distributed. `owner_reduce` zeroes every non-owned gradient, so the reduced
#: contribution for a parameter exists only on the rank that owns it;
#: `all_reduce` leaves the full reduced vector on every rank. Only the first is
#: an ownership statement, and it is read from the reduction that ran rather
#: than asserted beside it.
_GRADIENT_DISTRIBUTION_BY_REDUCTION: dict[str, str] = {
    "owner_reduce": "sharded_across_ranks",
    "all_reduce": "replicated_after_all_reduce",
}

#: The gradient reductions the sliced reverse executes. One definition, so the
#: executor that runs the collective and the evidence that describes it cannot
#: disagree about which reductions exist.
GRADIENT_REDUCTION_MODES = frozenset(_GRADIENT_DISTRIBUTION_BY_REDUCTION)


@dataclass(frozen=True)
class DistributedTNOptimizerStepResult:
    """Evidence from one rank-owned SGD update and parameter synchronization."""

    rank: int
    world_size: int
    local_world_size: int
    learning_rate: float
    owned_parameter_indices: tuple[int, ...]
    ownership: tuple[dict[str, Any], ...]
    gradient_reduction: str
    collective_count: int
    collective_payload_bytes_per_rank: int
    execution_seconds: float

    @property
    def gradient_distribution_semantics(self) -> str:
        """How the reduction left the reduced gradient across the ranks."""

        return _GRADIENT_DISTRIBUTION_BY_REDUCTION[self.gradient_reduction]

    @property
    def gradient_ownership_semantics(self) -> str:
        """Whether a reduced gradient is owned by one rank or held by all."""

        return self.gradient_distribution_semantics

    @property
    def gradient_ownership(self) -> tuple[dict[str, Any], ...]:
        """The per-rank gradient ownership map, empty when gradients replicate.

        A replicated gradient has no owner to report: publishing the update
        ownership here instead would describe a different tensor.
        """

        if self.gradient_ownership_semantics != "sharded_across_ranks":
            return ()
        return self.ownership

    def summary(self) -> dict[str, Any]:
        node_count = _placement.resolve_node_count(
            self.world_size, self.local_world_size
        )
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "local_world_size": self.local_world_size,
            "node_count": node_count,
            "rank_placement": {
                "rank": self.rank,
                "local_rank": self.rank % max(1, self.local_world_size),
                "world_size": self.world_size,
                "local_world_size": self.local_world_size,
                "node_rank": self.rank // max(1, self.local_world_size),
                "node_count": node_count,
            },
            "optimizer_name": "rank_owned_sgd",
            "learning_rate": self.learning_rate,
            "training_step_count": 1,
            "owned_parameter_indices": self.owned_parameter_indices,
            "parameter_ownership_semantics": "sharded_across_ranks",
            "gradient_ownership_semantics": self.gradient_ownership_semantics,
            "gradient_distribution_semantics": self.gradient_distribution_semantics,
            "gradient_reduction": self.gradient_reduction,
            "gradient_ownership": self.gradient_ownership,
            "optimizer_update_semantics": "sharded_across_ranks",
            "optimizer_update_ownership_semantics": "sharded_across_ranks",
            "optimizer_update_ownership": self.ownership,
            "parameter_distribution_after_step": "replicated_for_next_forward",
            "parameter_writeback_route": "owner_update_then_packed_all_gather",
            "optimizer_state_distribution": "rank_owned",
            "collective_count": self.collective_count,
            "collective_payload_bytes_per_rank": (
                self.collective_payload_bytes_per_rank
            ),
            "execution_seconds": self.execution_seconds,
        }


def plan_tn_parameter_owners(
    parameter_count: int,
    world_size: int,
) -> tuple[int, ...]:
    """Assign contiguous, balanced parameter ranges to ranks."""

    count = int(parameter_count)
    ranks = int(world_size)
    if count <= 0:
        raise ValueError("parameter_count must be positive")
    if ranks <= 0:
        raise ValueError("world_size must be positive")
    if count <= 65536:
        return _scalar_owners(count, ranks)
    return tuple(min(ranks - 1, index * ranks // count) for index in range(count))


@lru_cache(maxsize=8)
def _scalar_owners(count: int, ranks: int) -> tuple[int, ...]:
    """Reuse the same immutable partition throughout a training step."""
    return tuple(index * ranks // count for index in range(count))


def plan_tn_parameter_ownership(
    parameter_count: int,
    world_size: int,
) -> tuple[dict[str, Any], ...]:
    """One ownership record per rank, covering every parameter exactly once.

    Parameter ownership, gradient ownership, and update ownership are the same
    partition on this path: the rank that owns a parameter is the rank whose
    gradient survives the reduction and the rank that applies the update. The
    record is built here once so the three maps a result publishes cannot drift
    apart, and it carries ``owned_parameter_count`` so a consumer can check the
    partition covers the parameter list without parsing index tuples.
    """

    owners = plan_tn_parameter_owners(parameter_count, world_size)
    return _ownership_from_owners(owners, int(world_size))


def _ownership_from_owners(
    owners: tuple[int, ...], world_size: int
) -> tuple[dict[str, Any], ...]:
    """Partition the monotonic owner vector once, including empty ranks."""
    result = []
    start = 0
    for owner in range(world_size):
        stop = bisect_right(owners, owner, lo=start)
        result.append(
            {
                "rank": owner,
                "parameter_indices": tuple(range(start, stop)),
                "owned_parameter_count": stop - start,
                "ownership": "rank_owned_optimizer_update",
                "writeback_route": "owner_update_then_packed_all_gather",
            }
        )
        start = stop
    return tuple(result)


def _packed_owner_layout(
    tensors: Sequence[torch.Tensor], owners: Sequence[int], world_size: int
) -> tuple[int, tuple[int, ...]]:
    """Return a fixed-width rank chunk and each tensor's offset in that chunk."""

    used = [0] * world_size
    offsets: list[int] = []
    for tensor, owner in zip(tensors, owners, strict=True):
        offsets.append(used[owner])
        used[owner] += int(tensor.numel())
    return max(used), tuple(offsets)


@dataclass
class _ScalarUpdates:
    """Keep the last validated all-gather in optimizer order within one call."""

    values: torch.Tensor | None = None

    # Chain and staged grid replay keep a validated scalar tuple throughout
    # the call. After the first gather the vector is the optimizer state.
    replay_parameters: tuple[torch.Tensor, ...] | None = None

    # Initial leaves are readable for the first update but must never be
    # published if that update fails before the first successful gather.
    initial: torch.Tensor | None = None

    def publish(self, parameters: Sequence[torch.Tensor]) -> None:
        if self.values is not None:
            with torch.no_grad():
                torch._foreach_copy_(list(parameters), self.values.unbind())
            self.values = None


def execute_rank_owned_tn_sgd_step(
    parameters: Sequence[torch.Tensor],
    gradients: Sequence[torch.Tensor] | torch.Tensor,
    *,
    learning_rate: float,
    gradient_reduction: str,
    process_group: Any | None = None,
    _updates: _ScalarUpdates | None = None,
) -> DistributedTNOptimizerStepResult:
    """Apply each SGD update on one owner rank, then gather parameter values.

    ``gradient_reduction`` names the sliced-reverse reduction that produced
    ``gradients``, and it decides what this step may report about them: an
    owner-scoped reduction leaves only the owned gradient materialized, while a
    full all-reduce leaves the whole reduced vector on every rank. Only the
    assigned owner consumes a given gradient and mutates that parameter.
    All ranks validate the gathered values before writing back the parameters
    needed for their distinct slices in the next forward pass.
    """

    # Argument checks precede the process-group check: a reduction this step
    # cannot describe is knowable before any resource is required, and the
    # evidence it would publish is the reason it exists.
    if gradient_reduction not in GRADIENT_REDUCTION_MODES:
        raise ValueError(
            "gradient_reduction must be one of "
            f"{sorted(GRADIENT_REDUCTION_MODES)}, got {gradient_reduction!r}"
        )
    if not dist.is_initialized():
        raise RuntimeError("rank-owned TN optimizer requires a process group")
    process_group = _resolve_process_group(process_group)
    if len(parameters) != len(gradients):
        raise ValueError("parameters and gradients must have equal length")
    if not parameters:
        raise ValueError("rank-owned TN optimizer requires parameters")
    step_size = float(learning_rate)
    if not torch.isfinite(torch.tensor(step_size)) or step_size <= 0.0:
        raise ValueError("learning_rate must be finite and positive")

    world_size = int(dist.get_world_size(group=process_group))
    rank = int(dist.get_rank(group=process_group))
    owners = plan_tn_parameter_owners(len(parameters), world_size)
    ownership = _ownership_from_owners(owners, world_size)
    owned: tuple[int, ...] = ownership[rank]["parameter_indices"]

    # The scalar reduction has already assembled a device vector. Check
    # its common dtype and device against each parameter without creating
    # thousands of gradient views just to restack them.
    scalar_gradients: torch.Tensor | None
    reference = parameters[0]
    packed_values = None
    if _updates is not None:
        packed_values = _updates.values
        if packed_values is None and _updates.replay_parameters is parameters:
            packed_values = _updates.initial
    if isinstance(gradients, torch.Tensor) and gradients.ndim == 1:
        device, dtype = gradients.device, gradients.dtype
        if (
            _updates is not None
            and _updates.replay_parameters is parameters
            and packed_values is not None
        ):
            if packed_values.device != device:
                raise ValueError("gradient device mismatch for packed parameters")
            if packed_values.dtype != dtype:
                raise ValueError("gradient dtype mismatch for packed parameters")
            if packed_values.shape != gradients.shape:
                raise ValueError("gradient shape mismatch for packed parameters")
        else:
            for index, parameter in enumerate(parameters):
                if parameter.ndim != 0:
                    raise ValueError(f"gradient shape mismatch for parameter {index}")
                if parameter.device != device:
                    raise ValueError(f"gradient device mismatch for parameter {index}")
                if parameter.dtype != dtype:
                    raise ValueError(f"gradient dtype mismatch for parameter {index}")
        scalar_parameters = True
        scalar_gradients = gradients
    else:
        for index, (parameter, gradient) in enumerate(
            zip(parameters, gradients, strict=True)
        ):
            if parameter.shape != gradient.shape:
                raise ValueError(f"gradient shape mismatch for parameter {index}")
            if parameter.device != gradient.device:
                raise ValueError(f"gradient device mismatch for parameter {index}")
            if parameter.dtype != gradient.dtype:
                raise ValueError(f"gradient dtype mismatch for parameter {index}")
        if any(
            parameter.device != reference.device or parameter.dtype != reference.dtype
            for parameter in parameters
        ):
            raise ValueError(
                "packed rank-owned SGD requires one parameter dtype and device"
            )
        scalar_parameters = all(parameter.ndim == 0 for parameter in parameters)
        scalar_gradients = torch.stack(tuple(gradients)) if scalar_parameters else None
    if scalar_gradients is not None:
        finite = torch.isfinite(scalar_gradients).all()
    else:
        finite = torch.stack(
            tuple(torch.isfinite(item).all() for item in gradients)
        ).all()
    if scalar_parameters:
        chunk_size = (len(parameters) + world_size - 1) // world_size
        offsets: tuple[int, ...] = ()
    else:
        chunk_size, offsets = _packed_owner_layout(parameters, owners, world_size)
    platform = get_platform_runtime(reference.device.type)

    # Replay training has just read the loss on the host. Queue the
    # finite check and owner update on that same stream without waiting
    # for unrelated CUDA work. The gathered finite flag fences both.
    packed_replay = (
        _updates is not None
        and _updates.replay_parameters is parameters
        and scalar_gradients is not None
    )
    if reference.is_cuda and not packed_replay:
        platform.synchronize(reference.device)
    started = perf_counter()
    with torch.no_grad():
        local_chunk = torch.zeros(
            chunk_size, dtype=reference.dtype, device=reference.device
        )
        # Stage updates without changing caller tensors. Each owner has a
        # contiguous range of parameters, including potentially empty ranges.
        if scalar_gradients is not None and owned:
            span = slice(owned[0], owned[-1] + 1)
            if packed_values is not None:
                torch.add(
                    packed_values[span],
                    scalar_gradients[span],
                    alpha=-step_size,
                    out=local_chunk[: len(owned)],
                )
            else:
                local_chunk[: len(owned)] = torch.stack(
                    [parameters[index] for index in owned]
                ).add_(scalar_gradients[span], alpha=-step_size)
        else:
            for index in owned:
                start = offsets[index]
                target = local_chunk[start : start + parameters[index].numel()]
                target.copy_(parameters[index].reshape(-1))
                target.add_(gradients[index].reshape(-1), alpha=-step_size)
        # A rank that raises before the gather strands its peers. Propagate
        # invalid gradients through the existing payload, even when the
        # reporting rank owns only padding. Empty tensors are always finite.
        if chunk_size and (reference.is_floating_point() or reference.is_complex()):
            local_chunk[:1].masked_fill_(~finite, float("nan"))
        gathered = torch.empty(
            world_size * chunk_size,
            dtype=reference.dtype,
            device=reference.device,
        )
        all_gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        all_gather(gathered, local_chunk, group=process_group)
        if not bool(torch.isfinite(gathered).all()):
            if not bool(finite):
                raise ValueError("optimizer gradients contain a nonfinite value")
            raise RuntimeError("parameters became nonfinite after owner all-gather")
        if scalar_parameters:
            # Equal owner ranges need no padding removal. With uneven
            # ranges the ownership records also cover empty ranks.
            if len(parameters) == world_size * chunk_size:
                values = gathered
            else:
                values = torch.cat(
                    [
                        gathered[
                            i * chunk_size : i * chunk_size
                            + record["owned_parameter_count"]
                        ]
                        for i, record in enumerate(ownership)
                    ]
                )
            if _updates is None:
                torch._foreach_copy_(list(parameters), values.unbind())
            else:
                _updates.values = values
        else:
            for index, (parameter, owner) in enumerate(
                zip(parameters, owners, strict=True)
            ):
                start = owner * chunk_size + offsets[index]
                parameter.copy_(
                    gathered[start : start + parameter.numel()].view_as(parameter)
                )
    # Removing padding queues a concatenation after the finite check.
    if reference.is_cuda and not (
        packed_replay and len(parameters) == world_size * chunk_size
    ):
        platform.synchronize(reference.device)
    elapsed = perf_counter() - started
    return DistributedTNOptimizerStepResult(
        rank=rank,
        world_size=world_size,
        local_world_size=_placement.resolve_local_world_size(world_size),
        learning_rate=step_size,
        owned_parameter_indices=owned,
        ownership=ownership,
        gradient_reduction=gradient_reduction,
        collective_count=1,
        collective_payload_bytes_per_rank=chunk_size * reference.element_size(),
        execution_seconds=elapsed,
    )
