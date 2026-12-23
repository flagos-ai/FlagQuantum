"""Replay consecutive bound launches, keeping NCCL outside CUDA capture."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from flagquantum.compute.local.pytorch import capture_cuda_graph, cuda_current_stream

from ...environment import get_bool
from ...forward import _ket_checkpoint_mode
from ..planning.cost import ShardCost

if TYPE_CHECKING:
    from flagquantum.compute.local.pytorch import CUDAGraphReplay

    from ...forward_sweep import _ShardedForwardSweep
    from .replay import Replay, Step


@dataclass
class Region:
    steps: tuple[Step, ...]
    runner: CUDAGraphReplay | None = None
    source: torch.Tensor | None = None
    destination: torch.Tensor | None = None


@dataclass
class Regions:
    buffers: tuple[torch.Tensor, ...]
    slots: torch.Tensor | None
    spans: dict[int, Region] = field(default_factory=dict)


def _spans(
    plan: Replay,
    shard_bytes: int,
    *,
    state_dtype: torch.dtype = torch.complex64,
) -> dict[int, Region]:
    # Estimate exposed host dispatch after a streaming pass. Longer bridge
    # kernels are assumed to hide their dispatch completely.
    local_bits = (shard_bytes // state_dtype.itemsize).bit_length() - 1
    cost = ShardCost(local_bits, state_dtype=state_dtype)
    copy_us = 2 * shard_bytes / cost.memory
    exposed = cost.launch - copy_us
    if exposed <= 0:
        return {}
    spans = {}
    benefit = 0.0
    previous = -1
    for start, step in plan.steps.items():
        if start < previous:
            continue
        steps = [step]
        while step.stop in plan.steps:
            step = plan.steps[step.stop]
            steps.append(step)
        previous = step.stop
        launches = sum(
            len(x.batch.commands)
            for x in steps
            if not any(d.feature == "local_factor_bridge" for d, _ in x.evidence)
        )
        # Reserve two dispatches per span for graph launch and bookkeeping.
        if launches >= 3:
            spans[start] = Region(tuple(steps))
            benefit += (launches - 2) * exposed
    return spans if benefit > copy_us else {}


def try_regions(sweep: _ShardedForwardSweep, plan: Replay | None) -> bool:
    from ..communication.hierarchical import HierarchicalExchange

    if (
        plan is None
        or plan.skip_regions
        or not plan.graph_eligible
        or not plan.complete
        or not plan.steps
        or any(
            isinstance(exchange, HierarchicalExchange)
            for exchange in plan.exchanges.values()
        )
        or not get_bool("FQ_STATEVECTOR_SHARD_GRAPH", True)
        or _ket_checkpoint_mode() == "all"
        or (sweep.swaps_before and sweep.layout_slots is None)
    ):
        return False

    state = sweep.shard_state.amplitudes
    regions = plan.regions
    if regions is None:
        spans = _spans(
            plan,
            state.numel() * state.element_size(),
            state_dtype=state.dtype,
        )
        if not spans:
            plan.skip_regions = True
            return False
        buffers: tuple[torch.Tensor, ...] = (state,)
        if any(
            step.batch.out_of_place
            for step in (*plan.steps.values(), *plan.tails.values())
        ):
            try:
                buffers += (torch.empty_like(state),)
            except torch.OutOfMemoryError:
                return False
        regions = Regions(buffers, sweep.layout_slots, spans)
        plan.regions = regions
    else:
        state.zero_()
        if sweep.rank == 0:
            state[:, 0].fill_(1)
    if len(regions.buffers) == 2:
        sweep.cx_segment_scratch = regions.buffers[1]

    from flagquantum.simulation.statevector.triton import artifacts as aot

    from .replay import _execute

    with aot.active_context(state.device, initialize=False):
        _execute(sweep, plan, cuda_current_stream(state.device).cuda_stream, regions)
    sweep.shard_state = replace(
        sweep.shard_state, amplitudes=sweep.shard_state.amplitudes.clone()
    )
    plan.graph_replays += 1
    return True


def launch(sweep: _ShardedForwardSweep, region: Region) -> bool:
    state = sweep.shard_state.amplitudes
    scratch = sweep.cx_segment_scratch
    if region.runner is None:

        def submit() -> torch.Tensor:
            src, dst = state, scratch
            stream = cuda_current_stream(state.device).cuda_stream
            for step in region.steps:
                step.batch.submit(src, dst, stream)
                if step.batch.out_of_place:
                    assert dst is not None
                    src, dst = dst, src
            return src

        inputs = [state] if scratch is None else [state, scratch]
        inputs.extend(t for step in region.steps for t in step.batch.constants)
        region.runner = capture_cuda_graph(state.device, inputs, submit, warmed=True)
        if region.runner is None:
            return False
        region.source = state
        region.destination = scratch
        cuda_current_stream(state.device).wait_stream(region.runner.stream)
    runner = region.runner
    if region.source is not state or region.destination is not scratch:
        return False
    # Preparation and replay are thread- and stream-local. No graph allocates
    # tensors or owns a communicator. Only the final shard needs a clone.
    runner.graph.replay()
    if runner.output is not state:
        sweep.shard_state = replace(sweep.shard_state, amplitudes=runner.output)
        sweep.cx_segment_scratch = state
    for step in region.steps:
        for decision, count in step.evidence:
            sweep.kernel_dispatch_evidence.record(decision, count=count)
    sweep.peak_scratch = max(sweep.peak_scratch, state.numel() * state.element_size())
    stop = region.steps[-1].stop
    sweep.local_count += stop - sweep.index
    sweep.index = stop
    return True
