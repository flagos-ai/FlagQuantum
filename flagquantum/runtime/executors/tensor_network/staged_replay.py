"""Reusable local CUDA graphs with call-scoped rank sums for grid training."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any

import torch
import torch.distributed as dist

from flagquantum.compute.local.graph_segments import _capture_segments, _GraphSegments
from flagquantum.compute.local.pytorch import (
    CUDAEvent,
    cuda_can_isolate_warmup,
    cuda_current_stream,
    cuda_free_bytes,
    cuda_graph_device,
    cuda_timing_event,
    record_cuda_event,
)
from flagquantum.simulation.tensor_network.contraction import _slice_nodes
from flagquantum.simulation.tensor_network.models import (
    TensorNetworkExpectationPlan,
    TensorNetworkNode,
    TensorNetworkSlicingPlan,
)

from .compiled_execution import _compile_validated_reverse, _StageSums
from .grid_replay import _GridPacking, _GridReplay
from .slice_replay import (
    _PREPARED_GRID_LIMIT,
    _capture_width,
    _checkpoint_depth,
    _replay_enabled,
    _replay_payload,
    _Snapshot,
)
from .sliced_reverse import _slice_schedule, _SliceSchedule
from .staged_cuts import _StagedCuts, staged_training_cuts
from .training_cone import TrainingCone, _GridAngles, _GridLayout


@dataclass(frozen=True)
class _CapturedGrid:
    """One local capture. Never retain the process group or live parameters."""

    grid: _GridLayout
    slicing: TensorNetworkSlicingPlan
    rank: int
    world: int
    cuts: _StagedCuts
    schedule: _SliceSchedule
    packing: _GridPacking
    token: str
    graphs: _GraphSegments


_last_segments: ContextVar[_CapturedGrid | None] = ContextVar(
    "tn_grid_segments", default=None
)


class _RankSums:
    graphs: _GraphSegments
    group: Any
    events: list[tuple[CUDAEvent, CUDAEvent]]

    def _exchange(self, tensor: torch.Tensor) -> None:
        start, end = cuda_timing_event(), cuda_timing_event()
        record_cuda_event(start, self.graphs.stream)
        dist.all_reduce(tensor, group=self.group)
        record_cuda_event(end, self.graphs.stream)
        self.events.append((start, end))

    def run(self, payload: torch.Tensor) -> list[torch.Tensor]:
        self.events.clear()
        return list(self.graphs.replay(payload, self._exchange).unbind())

    def seconds(self) -> float:
        # The distributed reverse already synchronized the local pullback.
        milliseconds = 0.0
        for start, end in self.events:
            # Older PyTorch versions leave the bound event method untyped.
            elapsed: Callable[[CUDAEvent], float] = start.elapsed_time
            milliseconds += elapsed(end)
        return milliseconds / 1000.0


@dataclass
class _StageReplay(_RankSums):
    """Only local graphs survive the call. Rebind the group and timing events."""

    graphs: _GraphSegments
    snapshot: _Snapshot
    cuts: _StagedCuts
    identity: str
    group: Any
    events: list[tuple[CUDAEvent, CUDAEvent]] = field(default_factory=list)


_last_unpartitionable: ContextVar[
    tuple[_GridLayout, TensorNetworkSlicingPlan, int] | None
] = ContextVar("tn_unpartitionable_grid", default=None)


def lacks_stage_partition(
    grid: _GridLayout, slicing: TensorNetworkSlicingPlan, world: int
) -> bool:
    """Only structural rejection survives a call. Retry resource failures."""
    previous = _last_unpartitionable.get()
    return (
        previous is not None
        and previous[0] is grid
        and previous[1] is slicing
        and previous[2] == world
    )


def cached_stage_slicing(
    grid: _GridLayout, rank: int, world: int, device: torch.device
) -> TensorNetworkSlicingPlan | None:
    """Reuse the automatic slice plan only for the exact captured grid."""
    cached = _last_segments.get()
    if (
        cached is not None
        and cached.grid is grid
        and cached.world == world
        and cached.rank == rank
        and cached.graphs.buffer.device == device
    ):
        return cached.slicing
    return None


def _agree(token: str, device: torch.device, world: int, group: Any) -> bool:
    """Reject rank-local ineligibility or inconsistent boundaries before capture."""
    data = torch.tensor(
        list(sha256(token.encode()).digest()), dtype=torch.uint8, device=device
    )
    result = data.new_empty(world * data.numel())
    gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
    gather(result, data, group=group)
    return bool(token) and bool((result.view(world, -1) == data).all())


def _sum_stage_rows(
    value: torch.Tensor, exchange: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Reduce both local rows before the rank sum in either direction."""
    return exchange(value.sum(0)).expand_as(value)


def _stage_candidate(nodes: int, per_slice_cost: int) -> bool:
    # On two hosts the small repeated peaks do not consistently repay
    # eight additional cross-host sums. Keep those slices independent.
    return (nodes == 1 and per_slice_cost >= 1 << 30) or (
        nodes == 2 and per_slice_cost >= 1 << 34
    )


def _bounded_wide_grid(cuts: _StagedCuts) -> bool:
    """Bound complex128 intermediates to 512 MiB and both exchanges to 1.5 GiB."""
    return (
        len(cuts.reductions) <= 3
        and all(cuts.path[i].intermediate_size <= 1 << 24 for i in cuts.reductions)
        and all(step.intermediate_size <= 1 << 25 for step in cuts.path)
    )


def _stage_link_budget_ms(
    slicing: TensorNetworkSlicingPlan,
    cuts: _StagedCuts,
    world: int,
    *,
    element_bytes: int = 8,
) -> float:
    """Price the 8 MiB probe against the independent work it can avoid."""
    rows = slicing.n_slices // world
    if rows <= 1:
        return 1.0
    # Wide grids can otherwise replay hundreds of slices per rank. Count
    # only forward savings at 2 billion products/ms, but charge both the
    # forward and reverse sums, each rounded up to a full FP64 probe.
    saved = rows * slicing.per_slice_cost - sum(s.estimated_cost for s in cuts.path)
    probe = 8 * 1024**2
    chunks = 2 * sum(
        (cuts.path[i].intermediate_size * element_bytes + probe - 1) // probe
        for i in cuts.reductions
    )
    return max(1.0, min(128.0, saved / (2_000_000_000 * chunks)))


def _fast_stage_link(
    device: torch.device, group: Any, budget_ms: float = 1.0, *, elements: int = 1 << 20
) -> bool:
    """Require a representative FP64 sum within the work budget on every rank."""
    # Placement alone cannot tell whether NCCL selected a fast link.
    # Warm the actual message size before timing to exclude lazy setup.
    stream = cuda_current_stream(device)
    data = torch.zeros(elements, dtype=torch.float64, device=device)
    start, end = cuda_timing_event(), cuda_timing_event()
    dist.all_reduce(data, group=group)
    record_cuda_event(start, stream)
    dist.all_reduce(data, group=group)
    record_cuda_event(end, stream)
    end.synchronize()
    elapsed: Callable[[CUDAEvent], float] = start.elapsed_time
    # Use a collective decision even on a cached graph. A local fallback
    # would strand peers at the first boundary.
    accept = data[:1].fill_(float(elapsed(end) <= budget_ms))
    dist.all_reduce(accept, op=dist.ReduceOp.MIN, group=group)
    return bool(accept)


def prepare_staged_grid(
    plan: TensorNetworkExpectationPlan,
    slicing: TensorNetworkSlicingPlan,
    cone: TrainingCone | None,
    batch: _GridAngles | None,
    rank: int,
    world: int,
    group: Any,
    *,
    node_count: int,
) -> _GridReplay | None:
    if not plan.nodes:
        if batch is None or plan is not batch.grid.template:
            raise ValueError("empty stage plan requires a captured grid")
        device = batch.indices.device
    else:
        device = plan.nodes[0].tensor.device
    if (
        cone is None
        or batch is None
        or not torch.is_grad_enabled()
        or not batch.grid.order
        or (
            len(batch.grid.rotations) == 1
            and cone.program.instructions[batch.grid.order[0]].name == "rz"
        )
    ):
        _agree("", device, world, group)
        return None
    real = batch.grid.real_rotations
    # The grid fixes the initial zero states, observables and gather offsets.
    # Only the packed rotations depend on this call's parameters.
    cached = _last_segments.get()
    cuts: _StagedCuts | None
    if (
        cached is not None
        and cached_stage_slicing(batch.grid, rank, world, device) is slicing
    ):
        cuts, schedule, token = cached.cuts, cached.schedule, cached.token
        graphs = cached.graphs
        packing = cached.packing
    else:
        if not plan.nodes:
            _agree("", device, world, group)
            return None
        cuts = staged_training_cuts(plan, slicing, world)
        if cuts is None:
            _last_unpartitionable.set((batch.grid, slicing, world))
            _agree("", device, world, group)
            return None
        assignments = cuts.assignments(rank)
        extra: tuple[TensorNetworkNode, ...] = ()
        selectors = None
        if cuts.projection is not None:
            nodes, extra, selectors = cuts.projection.bind(plan.nodes, rank)
            plan = replace(plan, nodes=nodes)
        local = replace(
            plan, nodes=_slice_nodes(plan.nodes, dict(assignments[0])) + extra, path=()
        )
        schedule = _slice_schedule(local, cuts.path, 1, "quality_multistart")
        packing = _GridPacking.build(batch.grid, plan, assignments)
        packing = replace(packing, selectors=selectors)
        dag = (schedule.compact or schedule).dag
        identity: tuple[object, ...] = (dag.identity, cuts.groups, cuts.reductions)
        if cuts.local_rows > 1:
            identity = (*identity, cuts.local_rows)
        token = sha256(
            repr(identity if real else (*identity, "complex128")).encode()
        ).hexdigest()
        graphs = None
    sch = schedule.compact or schedule
    extended = len(cuts.path) >= _PREPARED_GRID_LIMIT
    layout = sch.layout
    if extended and (world != 8 or node_count != 1):
        _agree("", device, world, group)
        return None
    ids = frozenset(sch.dag.operations[i].output_value_id for i in cuts.reductions)
    angles = batch.angles(cone)
    if angles is None or not _replay_enabled(
        sch.dag,
        packing.constants,
        (packing.constants,),
        layout.tape_bytes,
        staged=True,
        extended=extended,
    ):
        _agree("", device, world, group)
        return None

    snapshot = _Snapshot(
        layout.keys,
        layout.shapes,
        torch.Size(sch.dag.values[-1].shape),
        _compile_validated_reverse(sch.dag, sch.reverse, 1),
    )

    def execute(
        buffer: torch.Tensor, split: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        def reduce_rows(value: torch.Tensor) -> torch.Tensor:
            return _sum_stage_rows(value, split)

        stage = replace(
            snapshot,
            sums=_StageSums(
                ids, reduce_rows if len(buffer) == 2 else split, checkpoint
            ),
        )
        return stage.execute_rows(sch.dag, sch.reverse, buffer)

    with cuda_graph_device(device, "cannot nest TN stage replay"), torch.no_grad():
        packed = packing.pack(batch.grid, cone, angles)
        # Even at zero angles a mixed or RX capture must retain imaginary lanes
        # for subsequent uploads. Only the RY family is structurally real.
        if real:
            packed = _replay_payload(
                packed, sch.dag if graphs is None else None, extended=extended
            )
        wide = graphs is None and slicing.n_slices > world and _bounded_wide_grid(cuts)
        if extended and graphs is None:
            wide = (
                cuts.local_rows == 1
                and len(cuts.reductions) == 4
                and all(step.intermediate_size <= 1 << 26 for step in cuts.path)
            )
        isolate = wide and cuda_can_isolate_warmup()
        # Recompute local products only. Ranks with different headroom
        # still execute identical sums in identical order.
        checkpoint = (
            _checkpoint_depth(cuda_free_bytes(device), real)
            if extended and graphs is None
            else 0
        )
        ready = (
            packed.dtype == (torch.float64 if real else torch.complex128)
            and (real or bool(torch.isfinite(packed).all()))
            and packed.shape == (cuts.local_rows, layout.elements)
            and (
                graphs is not None
                or _capture_width(
                    packed,
                    layout.tape_bytes,
                    staged=True,
                    wide=wide,
                    isolate_warmup=isolate,
                    checkpoint_depth=checkpoint,
                    extended=extended,
                )
                == cuts.local_rows
            )
        )
        if not _agree(token if ready else "", device, world, group):
            return None
        if node_count == 2 and not _fast_stage_link(
            device,
            group,
            _stage_link_budget_ms(
                slicing, cuts, world, element_bytes=packed.element_size()
            ),
        ):
            return None
        if graphs is None:
            _last_segments.set(None)
            graphs = _capture_segments(packed, execute, isolate_warmup=isolate)
            if len(graphs.boundaries) != 2 * len(ids):
                raise RuntimeError("incomplete staged contraction capture")
            _last_segments.set(
                _CapturedGrid(
                    batch.grid,
                    slicing,
                    rank,
                    world,
                    cuts,
                    schedule,
                    packing,
                    token,
                    graphs,
                )
            )

    stages = _StageReplay(graphs, snapshot, cuts, token, group)
    return _GridReplay(cone, batch.grid, schedule, packing, frozenset(), stages)
