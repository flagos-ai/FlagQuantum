"""Share cut-independent matrix products across distributed grid slices."""

from array import array
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from hashlib import sha256
from math import isfinite
from typing import Any

import torch

from flagquantum.compute.local.graph_segments import _capture_segments, _GraphSegments
from flagquantum.compute.local.pytorch import CUDAEvent, cuda_graph_device
from flagquantum.simulation.tensor_network.contraction import _slice_nodes
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkExpectationPlan,
    TensorNetworkSlicingPlan,
)

from .branch_plan import BranchPlan, plan_branches
from .cpu_pair import _grid_three_m
from .grid_replay import _GridPacking, _GridReplay
from .slice_replay import _PACKED_TAPE_LIMIT, _capture_width, _replay_enabled, _Snapshot
from .sliced_reverse import _last_schedule, _slice_schedule, _SliceSchedule
from .staged_replay import _agree, _fast_stage_link, _RankSums
from .training_cone import TrainingCone, _GridAngles
from .training_cuts import _training_layout


@dataclass
class _BranchReplay(_RankSums):
    graphs: _GraphSegments
    snapshot: _Snapshot
    group: Any
    plan: BranchPlan
    operations: int
    initial_angles: torch.Tensor
    events: list[tuple[CUDAEvent, CUDAEvent]] = field(default_factory=list)


@dataclass(frozen=True)
class _Capture:
    packing: _GridPacking
    schedule: _SliceSchedule
    rank: int
    world: int
    plan: BranchPlan
    token: str
    graphs: _GraphSegments
    three_m: bool = False


_last: ContextVar[_Capture | None] = ContextVar("tn_branches", default=None)


def _angle_signature(token: str, indices: torch.Tensor, angles: torch.Tensor) -> str:
    """Compare the exact optimizer slots and float64 rotation values across ranks."""
    values = angles.detach().tolist()
    if not all(map(isfinite, values)):
        return ""
    # Every live angle maps to one optimizer slot. Using two fixed-width
    # arrays avoids formatting thousands of doubles on each invocation.
    digest = sha256(token.encode())
    digest.update(array("q", indices.tolist()))
    digest.update(array("d", values))
    return digest.hexdigest()


def prepare_branches(
    replay: _GridReplay | None,
    expectation: TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    cone: TrainingCone | None,
    batch: _GridAngles | None,
    assignments: tuple[tuple[tuple[int, int], ...], ...],
    rank: int,
    world: int,
    group: Any,
    device: torch.device,
    *,
    node_count: int,
    initial: torch.Tensor | None = None,
    three_m: bool = False,
) -> _GridReplay | None:
    """Agree on the grid, initial parameters and ownership before any rank sums."""
    fallback = replay
    if (
        batch is None
        or cone is None
        or batch.grid.real_rotations
        or len(assignments) != 1
        or not torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or slicing.canonicalize_unit_extent_labels
    ):
        _agree("", device, world, group)
        return fallback
    if replay is None and expectation.nodes:
        local = replace(
            expectation,
            nodes=_slice_nodes(expectation.nodes, dict(assignments[0])),
            path=(),
        )
        schedule = _slice_schedule(
            local, slicing.contraction_path, 1, "quality_multistart", single_grid=True
        )
        _last_schedule.set(
            replace(
                schedule,
                source=_training_layout(expectation.nodes),
                cuts=tuple(slicing.sliced_labels),
            )
        )
        replay = _GridReplay.prepare(
            cone, batch.grid, expectation, slicing, assignments, placement=(rank, world)
        )
    angles = (
        batch.angles(cone) if initial is None else batch.gathered_angles(cone, initial)
    )
    if replay is None or replay.schedule.source is None or angles is None:
        _agree("", device, world, group)
        return fallback
    sch = replay.schedule.compact or replay.schedule
    dag, layout = sch.dag, sch.layout
    constants = replay.packing.constants
    if (
        constants.dtype != torch.complex128
        or constants.requires_grad
        or layout.tape_bytes > _PACKED_TAPE_LIMIT
        or not _replay_enabled(dag, constants, (constants,), layout.tape_bytes)
    ):
        _agree("", device, world, group)
        return fallback
    cached = _last.get()
    graphs = None
    if (
        cached is not None
        and cached.packing is replay.packing
        and cached.schedule is replay.schedule
        and cached.rank == rank
        and cached.world == world
        and cached.three_m == three_m
    ):
        plan, token, graphs = cached.plan, cached.token, cached.graphs
    else:
        cuts = set(replay.schedule.cuts)
        fixed = frozenset(
            k
            for k, (labels, _) in zip(
                layout.keys, replay.schedule.source.inputs, strict=True
            )
            if cuts.isdisjoint(labels)
        )
        candidate = plan_branches(dag, sch.reverse, fixed, world)
        if candidate is None:
            _agree("", device, world, group)
            return fallback
        plan = candidate
        identity = (
            batch.grid.key,
            batch.grid.z,
            dag.identity,
            replay.schedule.cuts,
            plan.roots,
            plan.owners,
            three_m,
        )
        token = sha256(repr(identity).encode()).hexdigest()
    snapshot = _Snapshot(layout.keys, layout.shapes, torch.Size(dag.values[-1].shape))

    def execute(
        buffer: torch.Tensor, split: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        return plan.execute(snapshot, rank, buffer[0], dag.output_value_id, split)

    with cuda_graph_device(device, "cannot nest TN branch replay"), torch.no_grad():
        # A cached capture fixes all constant gate values, indices and shapes.
        # The initial angles are the only variable inputs until the first SGD gather.
        signature = _angle_signature(token, batch.indices, angles)
        if graphs is None:
            packed = replay.packing.pack(batch.grid, cone, angles)
            if not (
                packed.shape == (1, layout.elements)
                and packed.dtype == torch.complex128
                and bool(torch.isfinite(packed).all())
                and _capture_width(packed, layout.tape_bytes) == 1
            ):
                signature = ""
        if not _agree(signature, device, world, group):
            return fallback
        if node_count > 1:
            # Two complex128 boundary sums are needed per step. Probe the
            # actual payload after all ranks agree on its shape, even when
            # cached graphs are rebound to a different process group.
            elements = 2 * sum(shape.numel() for shape in plan.shapes)
            # Large H800 grids can amortize two socket reductions even
            # when the link misses the budget for smaller contractions.
            large_grid = three_m and world == 16 and slicing.per_slice_cost >= 1 << 28
            budget_ms = 2.5 if large_grid else 0.5
            if not _fast_stage_link(device, group, budget_ms, elements=elements):
                return fallback
        if graphs is None:
            # Segment capture precedes the training loop and fixes all GEMMs.
            mode = _grid_three_m.set(three_m)
            try:
                graphs = _capture_segments(packed, execute)
            finally:
                _grid_three_m.reset(mode)
            _last.set(
                _Capture(
                    replay.packing,
                    replay.schedule,
                    rank,
                    world,
                    plan,
                    token,
                    graphs,
                    three_m,
                )
            )
    return replace(
        replay,
        branches=_BranchReplay(
            graphs, snapshot, group, plan, plan.operations(rank), angles
        ),
    )
