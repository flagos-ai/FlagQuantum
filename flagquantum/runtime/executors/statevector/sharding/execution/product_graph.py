"""Capture and replay product-cut kernels on private execution streams."""

from __future__ import annotations

from typing import Any

import torch

from flagquantum.compute.local.pytorch import (
    CUDAGraphReplay,
    CUDAPlatformRuntime,
    cuda_current_device,
    cuda_current_stream,
    cuda_stream_context,
    cuda_stream_is_capturing,
)


def _replay_to(
    runner: CUDAGraphReplay | None,
    slot: torch.Tensor | None,
    state: torch.Tensor | None,
) -> None:
    assert runner is not None and slot is not None and state is not None
    # A thread-local, stream-keyed plan owns one slot and one private stream.
    # Bind the fresh shard there before launching the graph. Keep its allocation
    # live on that stream even when the caller immediately drops the result.
    caller = cuda_current_stream(state.device)
    runner.stream.wait_stream(caller)
    state.record_stream(runner.stream)
    with cuda_stream_context(runner.stream):
        slot.fill_(state.data_ptr())
        runner.graph.replay()
    caller.wait_stream(runner.stream)


def _replay_full(
    layers: Any,
    runner: CUDAGraphReplay,
    slot: torch.Tensor,
    state: torch.Tensor,
) -> None:
    """Replay on the allocation stream after a synchronized private launch."""
    if (
        getattr(layers, "product_policy", None) is None
        or not state.is_cuda
        or state.device != slot.device
        or cuda_current_device() != state.device.index
        or cuda_stream_is_capturing(state.device)
    ):
        layers.cut_origin = None
        _replay_to(runner, slot, state)
        return

    caller = cuda_current_stream(state.device)
    saved = layers.cut_origin
    if (
        saved is None
        or saved[0] is not runner
        or saved[1] is not slot
        or saved[2] != caller
    ):
        layers.cut_origin = None
        _replay_to(runner, slot, state)
        # The caller now waits for all preceding use of the graph workspace.
        event = CUDAPlatformRuntime().event(state.device)
        layers.cut_origin = (runner, slot, caller, event)
        return

    # Only the private capture pool needs a fence. Both the pointer update and
    # the fresh output allocation are ordered on the caller's stream.
    completion = saved[3]
    slot.fill_(state.data_ptr())
    try:
        runner.graph.replay()
    finally:
        completion.record(caller)
        runner.stream.wait_event(completion)


def _rank_local_end(sweep: Any, paired: bool) -> bool:
    """Only paired full graphs can produce the final rank-local columns."""
    if not (
        paired and sweep.world_size in (8, 16) and getattr(sweep, "full_cut", False)
    ):
        return False
    # Ordinary execution opts into pairing when preparing the graph. Resident
    # execution supplies its own explicit column and final-stage settings.
    return bool(
        getattr(sweep, "local_end", False) and getattr(sweep, "compact_columns", False)
        if hasattr(sweep, "local_end") or hasattr(sweep, "compact_columns")
        else getattr(sweep, "pair_layers", False)
    )


def execute_product(sweep: Any) -> tuple[int, int]:
    from flagquantum.simulation.statevector.triton.sharding_execution import (
        chain_factors,
        local_product,
        write_product,
    )

    plan = sweep.product_plan
    state = sweep.shard_state.amplitudes
    m = 1 << plan.split
    n = 1 << (sweep.ir.n_wires - plan.split)
    world = sweep.world_size
    assert state.shape == (1, m * n // world) and state.is_contiguous()
    matrices = sweep.layers.chain_coefficients
    if matrices is None and plan.complex_path:
        matrices = torch.view_as_real(
            torch.stack(
                [
                    mat.reshape(4)
                    for mat, g in zip(
                        sweep.matrices, sweep.ir.instructions, strict=True
                    )
                    if g.name != "cx"
                ]
            )
        )
        sweep.layers.chain_coefficients = matrices
    if matrices is None:
        matrices = torch.stack(
            [
                mat.real.reshape(4)
                for mat, g in zip(sweep.matrices, sweep.ir.instructions, strict=True)
                if g.name == "ry"
            ]
        )
        sweep.layers.chain_coefficients = matrices
    runs = getattr(sweep, "cut_runs", None)
    if runs is None:
        runs = tuple((step, 1) for step in plan.steps)

    layers = sweep.layers
    full = getattr(sweep, "full_cut", False)
    vector = getattr(sweep, "cut_vector_write", True)
    compact = getattr(sweep, "compact_columns", False)
    packed = getattr(sweep, "packed_complex", False)
    slot = None
    if full:
        if layers.cut_destination is None:
            layers.cut_destination = torch.empty(
                (), device=state.device, dtype=torch.int64
            )
        slot = layers.cut_destination

    stages = None
    if getattr(layers, "factor_graph", None) is not None:
        # Replay uses the exact schedule that was captured on this layer cache.
        # None also records a rejected schedule, so skip re-planning that case.
        stages = layers.paired_stages
    elif (
        getattr(sweep, "pair_layers", False) and not plan.tail and not plan.complex_path
    ):
        from flagquantum.simulation.statevector.triton.sharding_execution import (
            schedule_layer_pairs,
        )

        stages = schedule_layer_pairs(
            runs, m, n, plan.paths, getattr(sweep, "bidirectional", False)
        )
    sectors = getattr(layers, "window_sectors", None)
    layers.paired_stages = stages
    local_end = _rank_local_end(sweep, stages is not None)
    compact = compact or local_end
    layers.local_end = local_end
    scratch = None

    def compute() -> torch.Tensor:
        if local_end:
            return local_product(
                runs,
                stages,
                matrices,
                plan.paths,
                m,
                n,
                sweep.rank,
                world,
                vector,
                slot,
                scratch=scratch,
                streaming=getattr(sweep, "streaming_store", True),
                wide=getattr(sweep, "wide_rotations", True),
            )
        factors = chain_factors(runs, matrices, plan.paths, m, n, stages)
        if full:
            write_product(
                factors,
                state,
                sweep.rank,
                m,
                n,
                world,
                plan.paths,
                vector,
                slot,
                plan.tail,
                packed,
                compact,
                sectors,
            )
        return factors

    runner = None
    if getattr(sweep, "cut_graph", False):
        from flagquantum.compute.local.pytorch import capture_cuda_graph

        if not layers.factor_capture_attempted and getattr(
            layers, "factor_warmed", False
        ):
            layers.factor_capture_attempted = True
            if full:
                assert slot is not None
                inputs: tuple[torch.Tensor, ...] = (matrices, slot)
            else:
                inputs = (matrices,)
            if (
                local_end
                and vector
                and plan.paths == 4
                and getattr(sweep, "origin_workspace", False)
            ):
                # This path only forms views and launches Triton kernels. Both
                # factor arrays now share the allocation stream of the slot.
                size = plan.paths * (m + n)
                scratch = (matrices.new_empty(size), matrices.new_empty(size))
                inputs = (*inputs, *scratch)
            layers.factor_graph = capture_cuda_graph(
                state.device, inputs, compute, warmed=True
            )
            if layers.factor_graph is not None and scratch is not None:
                layers.origin_scratch = scratch
        runner = layers.factor_graph
        layers.factor_warmed = True
    if full:
        assert slot is not None
        if runner is None:
            slot.fill_(state.data_ptr())
            compute()
        else:
            _replay_full(layers, runner, slot, state)
            layers.cut_replays += 1
        scratch = (
            (m + n) * plan.paths * (2 if plan.complex_path else 1)
            + matrices.numel()
            + 2
        )
    else:
        storage = runner.replay() if runner is not None else compute()
        write_product(
            storage,
            state,
            sweep.rank,
            m,
            n,
            world,
            plan.paths,
            vector,
            tail=plan.tail,
            packed=packed,
            compact=compact,
        )
        scratch = storage.numel() + matrices.numel()
    gather = int(compact and not plan.tail and world > 1 and not local_end)
    if plan.tail or gather:
        scratch += plan.paths * (n // world) * (2 if plan.complex_path else 1)
    if stages is not None:
        scratch += (m + n) * plan.paths
        if local_end and plan.paths == 4 and getattr(sweep, "wide_rotations", True):
            from flagquantum.simulation.statevector.triton.sharding_execution import (
                chain_boundary_eligible,
            )

            if chain_boundary_eligible(stages, plan.paths, m, n, world):
                # Two factor launches followed by the rank-local outer product.
                return 3, scratch * 4
        initial = 1 if local_end else 2
        return (
            initial + 2 * (len(stages) - 1) + 1 + 1 + gather,
            scratch * matrices.element_size(),
        )
    if any(width > 1 and step[3] == "cx" for step, width in runs):
        scratch += max(m, n) * plan.paths
    if runner is not None and not full:
        scratch += storage.numel()
    return len(runs) + 1 + gather, scratch * matrices.element_size()
