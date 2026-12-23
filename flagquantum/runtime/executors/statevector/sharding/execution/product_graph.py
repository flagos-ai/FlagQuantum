"""Capture and replay product-cut kernels on private execution streams."""

from __future__ import annotations

from typing import Any

import torch

from flagquantum.compute.local.pytorch import (
    CUDAGraphReplay,
    CUDAPlatformRuntime,
    cuda_current_device,
    cuda_current_stream,
    cuda_current_stream_handle,
    cuda_stream_context,
    cuda_stream_handle,
    cuda_stream_is_capturing,
    cuda_write_pointer_async,
)

from ...environment import get_bool


def _cache_factors(sweep: Any) -> bool:
    """Reuse circuit factors only for immutable, fully captured programs."""
    prepared = getattr(sweep, "factor_cache_enabled", None)
    if prepared is not None:
        return bool(prepared)
    return bool(
        getattr(sweep, "cut_graph", False)
        and getattr(sweep, "full_cut", False)
        and not getattr(sweep, "require_product_graph", False)
        and get_bool("FQ_STATEVECTOR_CUT_CACHE_FACTORS", False)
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

    saved = layers.cut_origin
    if (
        saved is not None
        and saved[0] is runner
        and saved[1] is slot
        and saved[2] == cuda_current_stream_handle(state.device)
    ):
        completion = saved[4]
        caller = saved[3]
        pointer = state.data_ptr()
        if not cuda_write_pointer_async(slot, pointer, saved[2]):
            slot.fill_(pointer)
        try:
            runner.graph.replay()
        finally:
            completion.record(caller)
            runner.stream.wait_event(completion)
        return

    layers.cut_origin = None
    _replay_to(runner, slot, state)
    # The caller now waits for all preceding use of the graph workspace.
    caller = cuda_current_stream(state.device)
    event = CUDAPlatformRuntime().event(state.device)
    layers.cut_origin = (runner, slot, cuda_stream_handle(caller), caller, event)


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


def _write_cached_product(sweep: Any, storage: torch.Tensor) -> torch.Tensor:
    """Write a reusable factor tensor into the current sweep's output shard."""
    from flagquantum.simulation.statevector.triton.sharding_execution import (
        write_product,
    )

    plan = sweep.product_plan
    m = 1 << plan.split
    n = 1 << (sweep.ir.n_wires - plan.split)
    world = sweep.world_size
    layers = sweep.layers
    slot = layers.cut_destination
    vector = getattr(sweep, "cut_vector_write", True)
    if getattr(layers, "local_end", False):
        write_product(
            storage,
            None,
            0,
            m,
            n // world,
            1,
            plan.paths,
            vector,
            slot,
            compact=True,
            streaming=getattr(sweep, "streaming_store", True),
        )
        return storage

    write_product(
        storage,
        None,
        sweep.rank,
        m,
        n,
        world,
        plan.paths,
        vector,
        slot,
        plan.tail,
        getattr(sweep, "packed_complex", False),
        getattr(sweep, "compact_columns", False),
        getattr(layers, "window_sectors", None),
    )
    return storage


def _cached_writer_launches(sweep: Any) -> int:
    """Count launches in a cached writer replay, excluding factor construction."""
    layers = sweep.layers
    local_end = getattr(layers, "local_end", False)
    compact = getattr(sweep, "compact_columns", False) or local_end
    plan = sweep.product_plan
    gather = int(compact and not plan.tail and sweep.world_size > 1 and not local_end)
    return 1 + gather


def _replay_cached_product(
    sweep: Any,
    storage: torch.Tensor,
    state: torch.Tensor,
) -> int:
    """Replay only the rank-local writer while retaining immutable factors."""
    layers = sweep.layers
    slot = layers.cut_destination
    assert slot is not None
    runner = getattr(layers, "cut_writer_graph", None)
    if runner is None and not getattr(layers, "cut_writer_capture_attempted", False):
        if cuda_stream_is_capturing(state.device):
            _write_cached_product(sweep, storage)
            return _cached_writer_launches(sweep)
        from flagquantum.compute.local.pytorch import capture_cuda_graph

        layers.cut_writer_capture_attempted = True

        def write_only() -> torch.Tensor:
            return _write_cached_product(sweep, storage)

        runner = capture_cuda_graph(
            state.device,
            (storage, slot),
            write_only,
            warmed=True,
        )
        layers.cut_writer_graph = runner
    if runner is not None:
        _replay_full(layers, runner, slot, state)
    else:
        _write_cached_product(sweep, storage)
    return _cached_writer_launches(sweep)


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

    cache_factors = _cache_factors(sweep)
    reused_storage = getattr(layers, "factor_output", None) if cache_factors else None
    stages = None
    if getattr(layers, "factor_graph", None) is not None or reused_storage is not None:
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
    cached_launches = None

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
    if reused_storage is None and getattr(sweep, "cut_graph", False):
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
        if reused_storage is not None:
            cached_launches = _replay_cached_product(sweep, reused_storage, state)
        elif runner is None:
            slot.fill_(state.data_ptr())
            storage = compute()
            if cache_factors:
                layers.factor_output = storage
        else:
            _replay_full(layers, runner, slot, state)
            if cache_factors:
                layers.factor_output = runner.output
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
                return (
                    cached_launches if cached_launches is not None else 3,
                    scratch * 4,
                )
        initial = 1 if local_end else 2
        return (
            (
                cached_launches
                if cached_launches is not None
                else initial + 2 * (len(stages) - 1) + 1 + 1 + gather
            ),
            scratch * matrices.element_size(),
        )
    if any(width > 1 and step[3] == "cx" for step, width in runs):
        scratch += max(m, n) * plan.paths
    if runner is not None and not full:
        scratch += storage.numel()
    return (
        cached_launches if cached_launches is not None else len(runs) + 1 + gather,
        scratch * matrices.element_size(),
    )
