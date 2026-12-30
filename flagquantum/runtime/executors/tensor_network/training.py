"""Owner-sharded tensor-network training over rank-owned contraction slices.

The forward and reverse of one logical tensor-network workload run on the rank
that owns each slice, the value and the gradients are reduced across ranks, and
one owner rank consumes each gradient for the optimizer update. That is the
same division of labour the distributed sliced reverse already implements; what
this module adds is the training lifecycle around it -- a step loop, an
objective, and a checkpoint a restarted run can resume from.

The caller owns process-group initialization and cleanup, exactly as the
statevector and MPS training entries do, so failures reach the launcher instead
of being hidden behind a locally simulated rank.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local.pytorch import cuda_device_properties, cuda_free_bytes
from flagquantum.runtime.distributed import placement as _placement
from flagquantum.runtime.distributed.scope_state import (
    _collective_backend,
    _collective_enabled,
    _resolve_process_group,
)
from flagquantum.simulation.tensor_network.local import ensure_local_tensor_network_plan
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkContractionPlan,
    TensorNetworkExpectationPlan,
)
from flagquantum.simulation.tensor_network.observables import (
    _bind_expectation,
)

from .branch_replay import prepare_branches
from .chain_replay import prepare_chain
from .cpu_pair import _grid_three_m
from .distributed_optimizer import (
    _ScalarUpdates,
    execute_rank_owned_tn_sgd_step,
    plan_tn_parameter_owners,
    plan_tn_parameter_ownership,
)
from .distributed_sliced_reverse import _execute_validated_sliced_reverse
from .grid_replay import _GridReplay
from .sliced_tasks import plan_distributed_tn_slice_tasks
from .staged_replay import (
    _stage_candidate,
    cached_stage_slicing,
    lacks_stage_partition,
    prepare_staged_grid,
)
from .state import _claim_evidence_type, _communication_tiers
from .training_cone import training_cone
from .training_cut_search import _WIDE_GRID_BITS
from .training_cuts import (
    _training_layout,
    automatic_training_cuts,
    training_batch_width,
)
from .training_fusion import factor_cx_layers

TN_TRAINING_CHECKPOINT_SCHEMA = "flagquantum.tn_training_checkpoint.v1"

#: The objective is a single Pauli-product expectation, so the reverse seeds the
#: scalar output with ones. A Hermitian observable has a real expectation value,
#: which makes that seed the derivative of the value the training run minimizes.
_TN_OBJECTIVE = "pauli_product_expectation_value"


@dataclass(frozen=True)
class ShardedTensorNetworkTrainingResult:
    """Owner-sharded tensor-network training evidence for one run.

    ``distribution_semantics`` describes the whole path: distinct slices are
    contracted on distinct ranks, the value and every gradient are reduced
    across them, and the optimizer update is consumed by one owner per
    parameter. ``scalability_claim_allowed`` stays false because a run like this
    is evidence about semantics, not about capacity.
    """

    losses: tuple[float, ...]
    completed_steps: int
    start_step: int
    world_size: int
    local_world_size: int
    node_count: int
    rank: int
    gradient_reduction: str
    gradient_distribution_semantics: str
    parameter_ownership_semantics: str
    gradient_ownership: tuple[Mapping[str, Any], ...]
    optimizer_update_ownership: tuple[Mapping[str, Any], ...]
    task_plan_identity: str
    slice_tasks: int
    slice_labels: tuple[int, ...]
    tasks_by_rank: Mapping[int, int]
    local_memory_bytes_by_rank: tuple[int, ...]
    owned_parameter_bytes_by_rank: tuple[int, ...]
    parameter_owner_ranks: tuple[int, ...]
    parameter_ownership: tuple[Mapping[str, Any], ...]
    step_records: tuple[Mapping[str, Any], ...]
    optimizer_name: str
    learning_rate: float
    objective: str
    checkpoint_files: tuple[str, ...]
    checkpoint_storage_semantics: str
    nonfinite_parameter_gradient_count: int
    communication_bytes: int
    scalability_blockers: tuple[str, ...]

    @property
    def final_loss(self) -> float:
        return self.losses[-1]

    def summary(self) -> dict[str, Any]:
        process_group = _resolve_process_group()
        return {
            "state_mode": "distributed_tensor_network_training",
            "objective": self.objective,
            "losses": self.losses,
            "final_loss": self.final_loss,
            "completed_steps": self.completed_steps,
            "start_step": self.start_step,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_world_size": self.local_world_size,
            "node_count": self.node_count,
            "rank_placement": {
                "rank": self.rank,
                "world_size": self.world_size,
                "local_world_size": self.local_world_size,
                "node_count": self.node_count,
                "node_rank": self.rank // self.local_world_size,
                "local_rank": self.rank % self.local_world_size,
            },
            "distribution_semantics": "sharded_across_ranks",
            "claim_evidence_type": _claim_evidence_type(
                backend=_collective_backend(process_group),
                initialized=_collective_enabled(process_group),
            ),
            "forward_distribution_semantics": "sharded_across_ranks",
            "backward_distribution_semantics": "sharded_across_ranks",
            "gradient_reduction": self.gradient_reduction,
            "gradient_distribution_semantics": self.gradient_distribution_semantics,
            "gradient_ownership_semantics": self.gradient_distribution_semantics,
            "parameter_ownership_semantics": self.parameter_ownership_semantics,
            "gradient_ownership": tuple(dict(item) for item in self.gradient_ownership),
            "optimizer_update_ownership": tuple(
                dict(item) for item in self.optimizer_update_ownership
            ),
            "training_step_count": self.completed_steps - self.start_step,
            "optimizer_update_semantics": "sharded_across_ranks",
            "optimizer_update_ownership_semantics": "sharded_across_ranks",
            "task_plan_identity": self.task_plan_identity,
            "slice_tasks": self.slice_tasks,
            "slice_labels": self.slice_labels,
            "tasks_by_rank": dict(self.tasks_by_rank),
            "local_memory_bytes_by_rank": self.local_memory_bytes_by_rank,
            "owned_parameter_bytes_by_rank": self.owned_parameter_bytes_by_rank,
            "parameter_owner_ranks": self.parameter_owner_ranks,
            "parameter_ownership": tuple(
                dict(item) for item in self.parameter_ownership
            ),
            "step_records": tuple(dict(item) for item in self.step_records),
            "optimizer_name": self.optimizer_name,
            "learning_rate": self.learning_rate,
            "checkpoint_files": self.checkpoint_files,
            "checkpoint_storage_semantics": self.checkpoint_storage_semantics,
            "nonfinite_parameter_gradient_count": (
                self.nonfinite_parameter_gradient_count
            ),
            "communication_bytes": self.communication_bytes,
            "communication_tiers": _communication_tiers(
                reduction_tensor_bytes=self.communication_bytes,
                rank_placement={
                    "node_count": self.node_count,
                    "local_world_size": self.local_world_size,
                },
                model="collective_topology_dependent",
                collective="all_reduce_sum",
            ),
            "replicated_autograd": False,
            "full_state_materialized": False,
            "scalability_claim_allowed": False,
            "scalability_blockers": self.scalability_blockers,
        }


def _checkpoint_path(directory: Path, rank: int) -> Path:
    return directory / f"rank-{rank}-tn-training.pt"


def _checksum_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def _tensor_digest(parameters: Sequence[torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for parameter in parameters:
        value = parameter.detach().to("cpu").contiguous()
        digest.update(str(tuple(value.shape)).encode())
        digest.update(str(value.dtype).encode())
        # Stream only the logical tensor bytes, including for storage views.
        raw = value.reshape(-1).view(torch.uint8)
        for start in range(0, raw.numel(), 65536):
            chunk = raw[start : start + 65536]
            digest.update(bytes(chunk.tolist()))
    return digest.hexdigest()


def _write_checkpoint(
    directory: Path,
    *,
    rank: int,
    step: int,
    parameters: Sequence[torch.Tensor],
    learning_rate: float,
    task_plan_identity: str,
    world_size: int,
    local_world_size: int,
    node_count: int,
) -> str:
    """Write one rank's parameters, fully written before it becomes visible.

    Each rank holds the replicated parameter values the owner all-gather left
    behind, so a rank-local file is the whole resumed state. The checksum is
    written after the payload is in place, because a restart that trusted a
    payload the writer never finished would resume a trajectory that never ran.
    """

    directory.mkdir(parents=True, exist_ok=True)
    path = _checkpoint_path(directory, rank)
    payload = {
        "schema_version": TN_TRAINING_CHECKPOINT_SCHEMA,
        "step": int(step),
        "rank": int(rank),
        "world_size": int(world_size),
        "local_world_size": int(local_world_size),
        "node_count": int(node_count),
        "learning_rate": float(learning_rate),
        "task_plan_identity": task_plan_identity,
        "parameters": {
            index: parameter.detach().to("cpu").clone()
            for index, parameter in enumerate(parameters)
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    _checksum_path(path).write_text(
        json.dumps(
            {
                "schema_version": TN_TRAINING_CHECKPOINT_SCHEMA,
                "step": int(step),
                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "parameter_sha256": _tensor_digest(parameters),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return str(path)


def _read_checkpoint(
    directory: Path,
    *,
    rank: int,
    world_size: int,
    learning_rate: float,
    task_plan_identity: str,
) -> tuple[int, dict[int, torch.Tensor]]:
    """Return ``(next_step, parameters)`` from the rank's own checkpoint."""

    path = _checkpoint_path(directory, rank)
    if not path.is_file():
        raise RuntimeError(f"TN training resume found no checkpoint at {path}")
    checksum_path = _checksum_path(path)
    if not checksum_path.is_file():
        raise RuntimeError(
            f"TN training checkpoint integrity metadata is missing: {path}"
        )
    metadata = json.loads(checksum_path.read_text(encoding="utf-8"))
    if metadata.get("file_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
        raise RuntimeError(f"TN training checkpoint failed its integrity check: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != TN_TRAINING_CHECKPOINT_SCHEMA:
        raise RuntimeError(f"TN training checkpoint schema is not supported: {path}")
    for key, expected in (
        ("rank", rank),
        ("world_size", world_size),
        ("local_world_size", int(_placement.resolve_local_world_size(world_size))),
        ("task_plan_identity", task_plan_identity),
    ):
        if payload.get(key) != expected:
            raise RuntimeError(
                f"TN training checkpoint {key} does not match the resuming run"
            )
    if float(payload.get("learning_rate", -1.0)) != learning_rate:
        raise RuntimeError(
            "TN training checkpoint learning rate does not match the resuming run"
        )
    restored = payload.get("parameters")
    if not isinstance(restored, dict) or not restored:
        raise RuntimeError("TN training checkpoint carries no parameters")
    return int(payload["step"]), {
        int(index): value for index, value in restored.items()
    }


def _observable_axes(
    observable: Mapping[int, str],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    x: list[int] = []
    y: list[int] = []
    z: list[int] = []
    for wire, axis in sorted(observable.items()):
        normalized = str(axis).upper()
        if normalized == "X":
            x.append(int(wire))
        elif normalized == "Y":
            y.append(int(wire))
        elif normalized == "Z":
            z.append(int(wire))
        else:
            raise ValueError(f"unsupported observable axis {axis!r} on wire {wire}")
    return tuple(x), tuple(y), tuple(z)


def _default_sliced_labels(
    expectation: TensorNetworkExpectationPlan, *, slice_count: int, world_size: int
) -> tuple[int, ...]:
    """Pick the internal labels that split the contraction into live slices.

    An internal label that appears in only one node cannot be sliced at all. A
    label carried by a state-copy node -- a node whose tensor has fewer than two
    indexed dimensions, such as the `[1, 0]` a fresh qubit contributes -- is a
    single index that is already determined, so every branch of that slice but
    one contracts to an exact zero and the rank owning it would add nothing to
    the reduction. Slicing those would report a partitioned workload while one
    rank did all of the arithmetic, which is why the candidates are the
    remaining contracted labels.
    """

    if slice_count < 1:
        raise ValueError("slice_count must be positive")
    layout = _training_layout(expectation.nodes)
    candidates = [
        label for label in layout.internal if label not in expectation.output_labels
    ]
    if len(candidates) < slice_count:
        raise ValueError(
            "the tensor network has fewer slicable internal labels than slice_count"
        )
    # Keep the existing cut order and stop as soon as every rank has work.
    # The actual extents determine task count, even for nonbinary labels.
    dims = layout.dims
    tasks = 1
    for count, label in enumerate(candidates, start=1):
        tasks *= dims[label]
        if count >= slice_count and tasks >= world_size:
            return tuple(candidates[:count])
    raise RuntimeError(
        f"every rank must own at least one tensor-network slice, but only "
        f"{tasks} slices are available for {world_size} ranks"
    )


def train_distributed_tensor_network(
    circuit_or_ir: Any,
    parameters: Sequence[torch.Tensor],
    *,
    steps: int,
    observable: Mapping[int, str],
    learning_rate: float = 0.05,
    sliced_labels: Sequence[int] | None = None,
    slice_count: int = 2,
    slice_batch_size: int | None = None,
    gradient_reduction: str = "owner_reduce",
    checkpoint_directory: str | Path | None = None,
    checkpoint_interval: int = 1,
    resume: bool = False,
    process_group: Any | None = None,
    checkpoint_budget_bytes: int | None = None,
) -> ShardedTensorNetworkTrainingResult:
    """Train one rank-sliced tensor network with owner-sharded SGD.

    ``parameters`` are the tensors the caller bound into the circuit; each rank
    contracts only the slices it owns, and one owner rank consumes each reduced
    gradient. The caller owns process-group initialization and cleanup.

    When ``sliced_labels`` is omitted, ``slice_count`` sets the minimum number
    of internal labels. Training adds labels to assign at least one
    slice per rank. A large sweep may add one more binary cut to fit the
    replay tape budget. Explicit labels are always used as supplied.

    ``checkpoint_budget_bytes`` bounds how much of the reverse tape a step keeps.
    Above the budget the step rematerializes forward values instead of retaining
    them, so a workload whose lossless tape does not fit one device can still be
    trained on it. It changes the step's memory profile, not its arithmetic: the
    objective and every gradient are identical to the unbounded path. ``None``
    retains the whole tape, which is cheaper whenever it fits.

    Automatic slicing can move the requested number of cuts to cheaper
    internal bonds. Supply ``sliced_labels`` to pin the exact assignments.

    Small projected CPU contractions can share a batch when
    ``slice_batch_size`` is omitted. Pass 1 to process one slice at a time.

    Returns the run's losses together with the placement, ownership, memory,
    communication and checkpoint evidence the run actually produced.
    """

    if not dist.is_initialized():
        raise RuntimeError(
            "distributed tensor-network training requires a process group; the "
            "caller owns initialization so a failure reaches the launcher"
        )
    process_group = _resolve_process_group(process_group)
    step_count = int(steps)
    if step_count < 1:
        raise ValueError("steps must be positive")
    learning_rate = float(learning_rate)
    if not torch.isfinite(torch.tensor(learning_rate)) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive")
    parameters = tuple(parameters)
    if not parameters:
        raise ValueError("distributed tensor-network training requires parameters")
    if any(not parameter.requires_grad for parameter in parameters):
        raise ValueError(
            "every tensor-network training parameter must require gradients"
        )
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be positive")
    if checkpoint_directory is None and resume:
        raise ValueError("resume requires a checkpoint_directory")
    if checkpoint_budget_bytes is not None and checkpoint_budget_bytes < 0:
        raise ValueError("checkpoint_budget_bytes must be non-negative")

    world_size = int(dist.get_world_size(group=process_group))
    rank = int(dist.get_rank(group=process_group))
    local_world_size = _placement.resolve_local_world_size(world_size)
    node_count = _placement.resolve_node_count(world_size, local_world_size)

    x, y, z = _observable_axes(observable)
    # Persisted checkpoints identify their original task plan. Preserve
    # that identity and all explicit slicing and memory controls.
    auto_batch = slice_batch_size is None
    automatic = (
        sliced_labels is None
        and checkpoint_directory is None
        and checkpoint_budget_bytes is None
        and slice_batch_size in (None, 1)
    )
    factor = (
        automatic
        and slice_count == 2
        and not isinstance(circuit_or_ir, TensorNetworkContractionPlan)
    )
    cone = training_cone(circuit_or_ir, (x, y, z), world_size) if factor else None

    def bind_training() -> tuple[TensorNetworkExpectationPlan, int]:
        if cone is not None:
            return cone.bind_expectation()
        full = ensure_local_tensor_network_plan(circuit_or_ir, training=True)
        ket = factor_cx_layers(full) if factor else full
        return _bind_expectation(ket, x=x, y=y, z=z, share_constants=True), len(
            ket.nodes
        )

    can_transfer = (
        factor
        and cone is not None
        and cone.chain
        and not x
        and not y
        and z == tuple(range(cone.program.n_wires))
        and (node_count == 1 or (node_count == 2 and world_size == 2))
        and world_size in (2, 4, 8)
        and 64 <= cone.program.n_wires <= 256
        and cone.program.n_wires % (2 * world_size) == 0
        and step_count >= 4
        and slice_batch_size in (None, 1)
        and _collective_backend(process_group) == "nccl"
    )

    # A known grid already fixes the rotation order. Defer gate binding
    # until ordinary slicing or a fresh capture actually needs the nodes.
    bound = None
    if cone is None or cone._grid() is None:
        bound = bind_training()
    batch = (
        cone.angle_batch(parameters)
        if cone is not None and step_count > 1 and cone.device.type == "cuda"
        else None
    )
    # Only an automatic grid without checkpoints can keep its parameters
    # packed across steps. Distinct scalar leaves can still alias storage.
    # Hooks and aliased parameters must observe each individual write.
    updates = None
    if (
        batch is not None
        and step_count >= 4
        and not any(
            getattr(p, "_backward_hooks", None) or p.is_neg() or p.is_conj()
            for p in parameters
        )
        and len({p.data_ptr() for p in parameters}) == len(parameters)
    ):
        updates = _ScalarUpdates()
    chain = None
    if can_transfer and cone is not None:
        chain = prepare_chain(
            cone,
            batch if updates is not None else None,
            rank,
            world_size,
            process_group,
            local_world_size=local_world_size,
        )
    cached_slicing = (
        cached_stage_slicing(batch.grid, rank, world_size, batch.indices.device)
        if batch is not None
        and updates is not None
        and cone is not None
        and not cone.chain
        else None
    )
    # Reuse independent inputs only for the same automatic grid and stream.
    # A rejected partition still takes part in stage agreement below using
    # the empty template. Other ranks may have cold caches.
    cached_grid = None
    if (
        cached_slicing is None
        and batch is not None
        and updates is not None
        and cone is not None
        and not cone.chain
        and torch.is_grad_enabled()
    ):
        cached_grid = _GridReplay.cached(
            batch.grid, rank, world_size, batch.indices.device
        )
        if cached_grid is not None:
            if _stage_candidate(
                node_count, cached_grid.slicing.per_slice_cost
            ) and not lacks_stage_partition(
                batch.grid, cached_grid.slicing, world_size
            ):
                cached_grid = None
            else:
                cached_slicing = cached_grid.slicing
    initial = None
    if chain is not None:
        # The interval plan owns placement. Avoid searching for cuts
        # and constructing a slice DAG that will never be executed.
        tasks_by_rank = dict.fromkeys(range(world_size), 1)
        slice_batch_size = 1
        automatic_cpu = False
        ket_count = 0
    else:
        if cached_slicing is not None and batch is not None and cone is not None:
            if (
                cached_grid is not None
                and updates is not None
                and batch.omitted_in_optimizer
            ):
                # The grid validated distinct scalar leaves without hooks.
                # Pack once in optimizer order for both replay and owner SGD.
                with torch.no_grad():
                    initial = torch.stack(parameters)
                if not bool(torch.isfinite(initial).all()):
                    cone._check_omitted()
                    initial = None
            else:
                cone._check_omitted()
            expectation = batch.grid.template
            ket_count = len(batch.grid.permutation)
            slicing = cached_slicing
            slice_batch_size = 1
        else:
            if bound is None:
                bound = bind_training()
            expectation, ket_count = bound
            labels = (
                tuple(int(label) for label in sliced_labels)
                if sliced_labels is not None
                else _default_sliced_labels(
                    expectation, slice_count=slice_count, world_size=world_size
                )
            )
            if automatic:
                # A deep open chain exposes at least four CX gates per site
                # on average after folding. Keep shallow plans on the usual path.
                deep_chain = (
                    cone is not None
                    and cone.chain
                    and sum(op.name == "cx" for op in cone.program.instructions)
                    >= 4 * expectation.n_qubits
                )
                slicing = automatic_training_cuts(
                    expectation, labels, materialize=cone is not None, chain=deep_chain
                )
            else:
                slicing = expectation.slicing_plan(sliced_labels=labels)
        # The planner validates the frozen tasks and their identity once. Keep
        # them local to this call so each step can reuse that validation.
        tasks = plan_distributed_tn_slice_tasks(
            slicing,
            world_size=world_size,
            local_world_size=local_world_size,
        )
        tasks_by_rank = {
            owner: sum(task.owner_rank == owner for task in tasks.tasks)
            for owner in range(world_size)
        }
        if any(count == 0 for count in tasks_by_rank.values()):
            raise RuntimeError(
                "every rank must own at least one tensor-network slice, got "
                f"{tasks_by_rank}; increase slice_count or reduce world_size"
            )
        automatic_cpu = (
            slice_batch_size is None
            and expectation.nodes[0].tensor.device.type == "cpu"
            and not torch.is_autocast_enabled("cpu")
            and not torch.are_deterministic_algorithms_enabled()
        )
        if slice_batch_size is None:
            slice_batch_size = training_batch_width(expectation, slicing, tasks_by_rank)
    del bound
    owners = plan_tn_parameter_owners(len(parameters), world_size)
    ownership = plan_tn_parameter_ownership(len(parameters), world_size)

    directory = None if checkpoint_directory is None else Path(checkpoint_directory)
    start_step = 0
    losses: list[float] = []
    if directory is not None and resume:
        start_step, restored = _read_checkpoint(
            directory,
            rank=rank,
            world_size=world_size,
            learning_rate=learning_rate,
            task_plan_identity=tasks.identity,
        )
        for index, parameter in enumerate(parameters):
            if index not in restored:
                raise RuntimeError(
                    f"TN training checkpoint is missing parameter {index}"
                )
            parameter.detach().copy_(restored[index].to(parameter.device))

    step_records: list[Mapping[str, Any]] = []
    checkpoint_files: list[str] = []
    communication_bytes = 0
    nonfinite_gradients = 0
    peak_local_tape_bytes = 0
    replay = None
    if (
        chain is None
        and factor
        and (
            world_size in (4, 8)
            or (
                world_size == 2
                and node_count == 1
                and (
                    slicing.n_slices == 4
                    or (auto_batch and slicing.n_slices == 1 << _WIDE_GRID_BITS)
                )
            )
        )
        and step_count >= 4
        and slice_batch_size == 1
        and parameters[0].is_cuda
        and _collective_backend(process_group) == "nccl"
        and _stage_candidate(node_count, slicing.per_slice_cost)
    ):
        replay = prepare_staged_grid(
            expectation,
            slicing,
            cone,
            batch if updates is not None else None,
            rank,
            world_size,
            process_group,
            node_count=node_count,
        )
    if replay is None and cached_grid is not None and cone is not None:
        if cached_grid.assignments == tuple(
            t.assignments for t in tasks.tasks if t.owner_rank == rank
        ):
            replay = cached_grid.bind(cone)
    if cached_slicing is not None and replay is None:
        # Collective rejection must restore real gate values on every rank.
        expectation, ket_count = bind_training()
    # Repeated calls can already have a validated slice schedule. Rebuild
    # packing for this rank and these angles, never reuse prior gate values.
    if (
        chain is None
        and replay is None
        and updates is not None
        and batch is not None
        and cone is not None
        and slice_batch_size == 1
        and tasks_by_rank[rank] <= 4
        and torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
    ):
        replay = _GridReplay.prepare(
            cone,
            batch.grid,
            expectation,
            slicing,
            tuple(t.assignments for t in tasks.tasks if t.owner_rank == rank),
            placement=(rank, world_size),
        )
    # The initial sliced pullback and later packed grid steps share one graph.
    # Choose the same arithmetic before either path can record it.
    use_three_m = (
        batch is not None
        and chain is None
        and parameters[0].is_cuda
        and step_count >= 4
        and parameters[0].dtype == torch.float64
        and not torch.are_deterministic_algorithms_enabled()
        and cuda_device_properties(parameters[0].device).name == "NVIDIA H800"
        and cuda_free_bytes(parameters[0].device) >= 16 * 1024**3
    )
    stages = replay.stages if replay is not None else None
    if (
        stages is None
        and chain is None
        and factor
        and (
            (node_count == 1 and world_size in (4, 8))
            or (node_count == 2 and world_size in (8, 16))
        )
        and step_count >= 4
        and slice_batch_size == 1
        and parameters[0].is_cuda
        and _collective_backend(process_group) == "nccl"
        and slicing.n_slices == world_size
        and 1024 <= len(slicing.contraction_path) <= 4096
        and slicing.contraction_path_source == "native_training"
    ):
        replay = prepare_branches(
            replay,
            expectation,
            slicing,
            cone,
            batch if updates is not None else None,
            tuple(t.assignments for t in tasks.tasks if t.owner_rank == rank),
            rank,
            world_size,
            process_group,
            parameters[0].device,
            node_count=node_count,
            initial=initial,
            three_m=use_three_m,
        )
    branches = replay.branches if replay is not None else None
    if stages is not None:
        tasks_by_rank = dict.fromkeys(range(world_size), stages.cuts.local_rows)
    if updates is not None and (chain is not None or replay is not None):
        updates.replay_parameters = parameters
        updates.initial = initial
    token = _grid_three_m.set(use_three_m)
    try:
        for step in range(start_step, step_count):
            # Planning already materialized the initial parameter values. Only
            # restoring a checkpoint or applying SGD invalidates those tensors.
            angle_batch = None
            if step > 0 or resume or replay is not None or chain is not None:
                if batch is not None and cone is not None:
                    angles: torch.Tensor | None
                    values = None if updates is None else updates.values
                    if step == 0 and replay is not None:
                        values = initial
                    if step == 0 and branches is not None:
                        angles = branches.initial_angles
                    elif values is not None and (
                        chain is not None or replay is not None
                    ):
                        # The replay only sees packed inputs. The
                        # first step checked the leaves and no caller hooks
                        # run between owner gathers.
                        angles = batch.gathered_angles(cone, values)
                    else:
                        angles = batch.angles(cone, values)
                    if angles is not None:
                        angle_batch = (angles, batch.indices)
                        if replay is None and chain is None:
                            expectation, ket_count = batch.grid.bind(
                                cone.program, cone.device, angles
                            )
                if angle_batch is None:
                    if updates is not None:
                        updates.publish(parameters)
                        updates = None
                    expectation, ket_count = bind_training()
            reverse = _execute_validated_sliced_reverse(
                None if chain else expectation,
                None if chain else slicing,
                None if chain else tasks,
                parameters,
                _ket_count=ket_count,
                _packed_gradients_only=True,
                _angle_batch=angle_batch,
                _grid_replay=replay,
                _chain_replay=chain,
                process_group=process_group,
                gradient_reduction=gradient_reduction,
                slice_batch_size=slice_batch_size,
                compiled_reverse=chain is None
                and (automatic_cpu or slice_batch_size > 1)
                and slicing.contraction_path_source == "native_training",
                checkpoint_budget_bytes=checkpoint_budget_bytes,
            )
            if (
                step == 0
                and chain is None
                and replay is None
                and batch is not None
                and cone is not None
                and step_count >= 4
                and reverse.local_cuda_graph_replays > 0
                and reverse.local_packed_gate_pullbacks == 1
            ):
                assignments = tuple(
                    t.assignments for t in tasks.tasks if t.owner_rank == rank
                )
                replay = _GridReplay.prepare(
                    cone,
                    batch.grid,
                    expectation,
                    slicing,
                    assignments,
                    placement=(rank, world_size),
                )
                if replay is not None and updates is not None:
                    updates.replay_parameters = parameters
            # The objective is the expectation value the reverse already produced;
            # no separate forward pass is taken, so the value and the gradients it
            # seeded describe the same contraction.
            loss = float(reverse.value.reshape(-1)[0].real.detach())
            if not math.isfinite(loss):
                raise RuntimeError(
                    f"tensor-network loss became nonfinite at step {step}"
                )
            optimizer = execute_rank_owned_tn_sgd_step(
                parameters,
                (
                    reverse._scalar_gradients
                    if reverse._scalar_gradients is not None
                    else reverse.parameter_gradients
                ),
                learning_rate=learning_rate,
                gradient_reduction=gradient_reduction,
                process_group=process_group,
                _updates=updates,
            )
            losses.append(loss)
            nonfinite_gradients += reverse.nonfinite_parameter_gradient_count
            communication_bytes += reverse.collective_payload_bytes_per_rank
            peak_local_tape_bytes = max(
                peak_local_tape_bytes,
                reverse.local_saved_tape_bytes,
                reverse.local_peak_slice_tensor_bytes,
            )
            step_records.append(
                {
                    "step": step,
                    "loss": losses[-1],
                    "reverse": reverse.summary(),
                    "optimizer": optimizer.summary(),
                    "local_task_count": reverse.local_task_count,
                    "local_forward_operation_count": reverse.local_forward_operation_count,
                    "local_reverse_operation_count": reverse.local_reverse_operation_count,
                    "collective_count": reverse.collective_count,
                    "collective_seconds": reverse.collective_seconds,
                }
            )
            if chain is not None:
                span = chain.interval.transfer.width
                step_records[-1]["reverse"].update(
                    partition="open_chain_transfer",
                    site_interval=(rank * span, (rank + 1) * span),
                    boundary_payload_bytes=chain.payload_bytes,
                    boundary_collective_seconds=chain.seconds(),
                )
            if branches is not None:
                step_records[-1]["reverse"].update(
                    partition="shared_subtrees",
                    boundary_payload_bytes=sum(
                        t.nbytes for t in branches.graphs.boundaries
                    ),
                    boundary_collective_seconds=branches.seconds(),
                    branch_count=len(branches.plan.roots),
                    owned_branch_count=branches.plan.owners.count(rank),
                )
            if stages is not None:
                step_records[-1]["reverse"][
                    "stage_collective_seconds"
                ] = stages.seconds()
                step_records[-1]["reverse"]["stage_payload_bytes"] = sum(
                    t.nbytes for t in stages.graphs.boundaries
                )
                step_records[-1]["reverse"]["stage_reductions"] = stages.cuts.reductions
                step_records[-1]["reverse"]["stage_groups"] = stages.cuts.groups
                step_records[-1]["reverse"]["stage_assignment"] = (
                    stages.cuts.assignments(rank)[0]
                )
                if stages.cuts.local_rows > 1:
                    step_records[-1]["reverse"]["stage_assignments"] = (
                        stages.cuts.assignments(rank)
                    )
            if directory is not None and (step + 1) % checkpoint_interval == 0:
                checkpoint_files.append(
                    _write_checkpoint(
                        directory,
                        rank=rank,
                        step=step + 1,
                        parameters=parameters,
                        learning_rate=learning_rate,
                        task_plan_identity=tasks.identity,
                        world_size=world_size,
                        local_world_size=local_world_size,
                        node_count=node_count,
                    )
                )
    finally:
        _grid_three_m.reset(token)
        # If a later step fails, expose the last successful all-gather.
        if updates is not None:
            updates.publish(parameters)

    # Per-rank memory is gathered as a plain tensor collective: this is an
    # audit field, and the launched lanes run without NumPy, so an object
    # collective is not available to carry it. `local_memory_bytes_by_rank` is
    # the measured peak of the slice tensors this rank contracted, and the
    # owned-parameter bytes are the part of the optimizer state it owns.
    owned_parameter_bytes = sum(
        int(parameters[index].numel()) * int(parameters[index].element_size())
        for index, owner in enumerate(owners)
        if owner == rank
    )
    device = parameters[0].device
    local_memory = torch.tensor(
        [peak_local_tape_bytes, owned_parameter_bytes],
        dtype=torch.int64,
        device=device,
    )
    # All ranks contribute exactly two int64 values. Gather straight into
    # rank order without a list of views or per-rank copies on the device.
    gathered_memory = local_memory.new_empty(world_size * 2)
    gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    gather(gathered_memory, local_memory, group=process_group)
    gathered_rows = gathered_memory.view(world_size, 2).tolist()
    local_memory_bytes_by_rank = tuple(int(row[0]) for row in gathered_rows)
    owned_parameter_bytes_by_rank = tuple(int(row[1]) for row in gathered_rows)

    # What the run may say about gradient ownership is read back from the step
    # evidence rather than decided here: the reduction that ran is the only
    # thing that knows whether the reduced gradient stayed on its owner. A run
    # that resumed at its target step executed no reduction, so it reports that
    # it measured none instead of inheriting the argument it was called with.
    if step_records:
        gradient_distribution_semantics = str(
            step_records[-1]["optimizer"]["gradient_distribution_semantics"]
        )
    else:
        gradient_distribution_semantics = "not_measured"
    gradient_ownership = (
        ownership if gradient_distribution_semantics == "sharded_across_ranks" else ()
    )

    return ShardedTensorNetworkTrainingResult(
        losses=tuple(losses),
        # `steps` is the total target step count, so a resumed run reports the
        # total it reached while `losses` holds only the steps it ran itself.
        completed_steps=step_count,
        start_step=start_step,
        world_size=world_size,
        local_world_size=local_world_size,
        node_count=node_count,
        rank=rank,
        gradient_reduction=gradient_reduction,
        gradient_distribution_semantics=gradient_distribution_semantics,
        parameter_ownership_semantics="sharded_across_ranks",
        gradient_ownership=gradient_ownership,
        optimizer_update_ownership=ownership,
        task_plan_identity=(
            chain.interval.identity
            if chain
            else stages.identity if stages else tasks.identity
        ),
        slice_tasks=sum(tasks_by_rank.values()),
        slice_labels=(
            ()
            if chain
            else stages.cuts.groups[-1] if stages else tuple(slicing.sliced_labels)
        ),
        tasks_by_rank=tasks_by_rank,
        local_memory_bytes_by_rank=local_memory_bytes_by_rank,
        owned_parameter_bytes_by_rank=owned_parameter_bytes_by_rank,
        parameter_owner_ranks=owners,
        parameter_ownership=ownership,
        step_records=tuple(step_records),
        optimizer_name="rank_owned_sgd",
        learning_rate=learning_rate,
        objective=_TN_OBJECTIVE,
        checkpoint_files=tuple(checkpoint_files),
        checkpoint_storage_semantics=(
            "rank_local_shared_filesystem" if directory is not None else "not_requested"
        ),
        nonfinite_parameter_gradient_count=nonfinite_gradients,
        communication_bytes=communication_bytes,
        scalability_blockers=(
            "accelerator_capacity_evidence_pending",
            "production_benchmark_audit_pending",
        ),
    )


__all__ = ["ShardedTensorNetworkTrainingResult", "train_distributed_tensor_network"]
