"""Rank ownership and local dependencies under half-shard axis selection."""

from __future__ import annotations

from dataclasses import replace

import pytest

from flagquantum.core.ir.circuit import CircuitIR, Instruction
from flagquantum.runtime.executors.statevector.layout import (
    PersistentStatevectorLayoutPlan,
    StatevectorLayoutSegment,
    StatevectorLayoutSwap,
)
from flagquantum.runtime.executors.statevector.sharding.planning.pipeline_axis import (
    place_pipeline_axis,
)

pytestmark = pytest.mark.unit


def _route(
    n: int = 30, rounds: int = 3
) -> tuple[CircuitIR, tuple[int, ...], PersistentStatevectorLayoutPlan]:
    identity = tuple(range(n))
    mapping = list(identity)
    swaps = []
    segments = [StatevectorLayoutSegment(0, 1, identity)]
    gates = [Instruction("x", (1,))]
    for i in range(1, rounds + 1):
        for j, axis in enumerate((0, 4, 5)):
            rank = n - 3 + j
            x, y = mapping.index(axis), mapping.index(rank)
            swaps.append(StatevectorLayoutSwap(i, x, y, axis, rank))
            mapping[x], mapping[y] = mapping[y], mapping[x]
        segments.append(StatevectorLayoutSegment(i, i + 1, tuple(mapping)))
        gates.append(Instruction("cry", (mapping.index(0), 2), {"theta": i / 10}))
    plan = PersistentStatevectorLayoutPlan(
        n, 3, identity, tuple(mapping), tuple(swaps), tuple(segments), len(gates)
    )
    return CircuitIR(n, tuple(gates)), identity, plan


@pytest.mark.parametrize("n", [30, 32])
def test_pipeline_axis_preserves_logical_program_and_rank_addresses(n: int) -> None:
    source, order, plan = _route(n)
    ir, placed, mapped = place_pipeline_axis(source, order, plan)
    assert placed[:3] == (1, 0, 2)
    assert ir.metadata["statevector_logical_to_physical_wires"] == placed
    for a, b in zip(source.instructions, ir.instructions, strict=True):
        assert a.name == b.name and a.params == b.params
        assert tuple(placed[q] for q in a.wires) == b.wires
    state = list(order)
    for left, right in zip(plan.swaps, mapped.swaps, strict=True):
        assert left.before_instruction == right.before_instruction
        assert left.sharded_physical_qubit == right.sharded_physical_qubit
        x, y = right.local_logical_qubit, right.sharded_logical_qubit
        assert (state[x], state[y]) == (
            right.local_physical_qubit,
            right.sharded_physical_qubit,
        )
        state[x], state[y] = state[y], state[x]
    assert tuple(state) == mapped.final_logical_to_physical
    for before, after in zip(plan.segments, mapped.segments, strict=True):
        assert tuple(after.logical_to_physical[placed[q]] for q in order) == tuple(
            placed[p] for p in before.logical_to_physical
        )


@pytest.mark.parametrize("n,rounds", [(30, 2), (29, 4), (31, 4), (32, 2), (33, 4)])
def test_unmeasured_or_single_remote_opportunity_keeps_original(
    n: int, rounds: int
) -> None:
    source, order, plan = _route(n, rounds)
    assert place_pipeline_axis(source, order, plan)[2] is plan


@pytest.mark.parametrize(
    "flag",
    [
        "FQ_STATEVECTOR_SHARD_COST",
        "FQ_STATEVECTOR_JOINT_PIPELINE",
        "FQ_STATEVECTOR_SECTOR_COPY",
    ],
)
def test_explicit_opt_out(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    source, order, plan = _route()
    monkeypatch.setenv(flag, "0")
    assert place_pipeline_axis(source, order, plan)[2] is plan


def test_precision_and_direct_pair_keep_original_slots() -> None:
    source, order, plan = _route()
    assert (
        place_pipeline_axis(replace(source, dtype="complex128"), order, plan)[2] is plan
    )
    direct = replace(
        plan,
        swaps=(
            plan.swaps[0],
            replace(plan.swaps[1], local_physical_qubit=1, local_logical_qubit=1),
            *plan.swaps[3:],
        ),
    )
    assert place_pipeline_axis(source, order, direct)[2] is direct


@pytest.mark.parametrize("outcome", ["enough", "low", "unknown", "allocation", "peer"])
def test_joint_reservation_requires_unanimous_capacity(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    import torch
    import torch.distributed as dist

    from flagquantum.runtime.executors.statevector.sharding.execution import graph

    state = torch.empty(1, 64, dtype=torch.complex64)
    votes: list[int] = []

    def free(device: torch.device) -> int:
        assert device == state.device
        if outcome == "unknown":
            raise RuntimeError("memory query unavailable")
        return 2 * state.nbytes - int(outcome == "low")

    def agree(vote: torch.Tensor, *, op: object, group: object) -> None:
        assert group is None and op == dist.ReduceOp.MIN
        votes.append(int(vote.item()))
        if outcome == "peer":
            vote.zero_()

    monkeypatch.setattr(graph, "cuda_free_bytes", free)
    monkeypatch.setattr(dist, "all_reduce", agree)
    if outcome == "allocation":
        original = state.new_empty
        requests: list[tuple[int, ...]] = []

        def allocate(shape: tuple[int, ...]) -> torch.Tensor:
            requests.append(shape)
            if len(requests) == 2:
                raise torch.OutOfMemoryError("second half unavailable")
            return original(shape)

        monkeypatch.setattr(state, "new_empty", allocate)
    result = graph._reserve_joint_halves(state, None)
    assert votes == [int(outcome in ("enough", "peer"))]
    if outcome == "enough":
        assert result is not None
        assert all(t.shape == (1, 28) and t.dtype == state.dtype for t in result)
        assert result[0].data_ptr() != result[1].data_ptr()
    else:
        assert result is None


@pytest.mark.parametrize(
    "eligible, fresh", [(False, False), (True, False), (True, True)]
)
def test_only_eligible_split_plans_vote_once(
    monkeypatch: pytest.MonkeyPatch, eligible: bool, fresh: bool
) -> None:
    from unittest.mock import Mock

    import torch

    from flagquantum.runtime.executors.statevector import local_execution
    from flagquantum.runtime.executors.statevector.sharding.communication import joint
    from flagquantum.runtime.executors.statevector.sharding.execution import (
        graph,
    )

    ir, order, plan = _route(32)
    sweep = Mock(
        ir=ir,
        logical_to_physical=order,
        persistent_plan=plan,
        auto_layout=True,
        product_plan=None,
        forward_only=True,
        world_size=8,
        local_world_size=4,
        rank=0,
        process_group=None,
    )
    sweep.layers.replay = None
    state = Mock(is_cuda=True, shape=(1, 1 << 29), dtype=torch.complex64)
    reserve = Mock(return_value=None)
    monkeypatch.setattr(
        local_execution, "use_compact_global_indices", Mock(return_value=True)
    )
    monkeypatch.setattr(
        local_execution,
        "initialize_statevector_shard",
        Mock(return_value=Mock(amplitudes=state)),
    )
    monkeypatch.setattr(graph, "cuda_stream_is_capturing", Mock(return_value=False))
    monkeypatch.setattr(graph, "_reserve_joint_halves", reserve)
    monkeypatch.setattr(graph, "_projection_only", Mock(return_value=True))
    monkeypatch.setattr(joint, "compact_joint_buffers", Mock(return_value=eligible))
    monkeypatch.delenv("FQ_STATEVECTOR_SECTOR_COPY", raising=False)
    graph.prepare_storage(sweep, fresh=fresh)
    if eligible and not fresh:
        reserve.assert_called_once_with(state, None)
    else:
        reserve.assert_not_called()


@pytest.mark.parametrize(
    "option", ["FQ_STATEVECTOR_JOINT_PIPELINE", "FQ_STATEVECTOR_SECTOR_COPY"]
)
def test_prepared_layout_distinguishes_pipeline_settings(
    monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    import torch

    from flagquantum.runtime.executors.statevector.sharding.execution import cache

    ir, order, plan = _route(32)
    monkeypatch.setattr(cache, "cuda_stream_is_capturing", lambda _: False)
    monkeypatch.setattr(cache, "cuda_current_stream", lambda _: 1)
    monkeypatch.delenv("FQ_STATEVECTOR_PLAN_CACHE", raising=False)

    def key() -> tuple[object, ...] | None:
        with torch.no_grad():
            return cache.preparation_key(
                ir, torch.device("cuda:0"), torch.complex64, 8, 4, False, "canonical"
            )

    monkeypatch.setenv(option, "1")
    original = key()
    assert original is not None
    monkeypatch.setenv(option, "0")
    assert key() != original
    assert place_pipeline_axis(ir, order, plan)[2] is plan


def test_disabled_joint_exchange_keeps_default_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FQ_STATEVECTOR_JOINT_EXCHANGE", "0")
    ir, order, plan = _route(32)
    assert place_pipeline_axis(ir, order, plan)[2] is plan


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"forward_only": False},
        {"merge_layout": False},
        {"product_prefix": True},
        {"world_size": 4},
        {"local_world_size": 8},
        {"persistent_plan": None},
        {"device": "cpu"},
    ],
)
def test_split_axis_respects_sweep_eligibility(override: dict[str, object]) -> None:
    from unittest.mock import Mock

    import torch

    from flagquantum.runtime.executors.statevector.sharding.planning.pipeline_axis import (
        configure_pipeline_axis,
    )

    ir, order, plan = _route(32)
    sweep = Mock(
        ir=ir,
        logical_to_physical=order,
        persistent_plan=plan,
        forward_only=True,
        merge_layout=True,
        product_prefix=False,
        world_size=8,
        local_world_size=4,
        resolved_device=torch.device(str(override.get("device", "cuda"))),
    )
    for key, value in override.items():
        if key != "device":
            setattr(sweep, key, value)
    configure_pipeline_axis(sweep)
    if override:
        assert sweep.ir is ir and sweep.logical_to_physical is order
        assert sweep.persistent_plan is override.get("persistent_plan", plan)
    else:
        assert sweep.logical_to_physical[:3] == (1, 0, 2)
        assert sweep.persistent_plan is not plan
