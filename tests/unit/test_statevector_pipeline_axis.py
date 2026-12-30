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
        assert all(t.shape == (1, 32) and t.dtype == state.dtype for t in result)
        assert result[0].data_ptr() != result[1].data_ptr()
    else:
        assert result is None
