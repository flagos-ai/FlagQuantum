"""Check rank-aware routes on the original and supplemental fixed inputs."""

from __future__ import annotations

import pytest
import torch

from benchmarks.mps_forward_parity import ROUTING_CASES, SUITE, dense
from benchmarks.mps_frozen_inputs import trial_gates
from benchmarks.mps_sharded_forward import layout_gates, routed
from flagquantum.core.ir.circuit import Instruction
from flagquantum.simulation.mps.exact_routing import ExactRoute
from flagquantum.runtime.executors.mps.exact_layout import plan_exact_layout
from flagquantum.runtime.executors.mps.state import initial_mps_ownership

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("ranks,local", [(2, 1), (4, 2), (8, 8)])
def test_shard_layout_restores_order(ranks: int, local: int) -> None:
    for case in (SUITE[3], *ROUTING_CASES):
        gates = trial_gates(case)
        ownership = initial_mps_ownership(case.wires, ranks)
        flat = routed(gates, centered=False)
        optimized = layout_gates(case, gates, ownership, local)
        torch.testing.assert_close(
            dense(case.wires, optimized),
            dense(case.wires, gates),
            atol=1e-12,
            rtol=1e-12,
        )
        assert len(optimized) < len(flat)
        assert all(len(w) == 1 or abs(w[0] - w[1]) == 1 for w, _ in optimized)
        for width in (1, local):
            cuts = {ownership[i][-1] for i in range(width - 1, ranks - 1, width)}
            old, new = [
                sum(len(w) == 2 and min(w) in cuts for w, _ in stream)
                for stream in (flat, optimized)
            ]
            assert new <= old


def test_exact_layout_guards() -> None:
    pair = Instruction("cx", (0, 7))
    gates = (pair,) * 6

    def plan(cap: int, cutoff: float = 0.0, local: int = 1) -> ExactRoute | None:
        return plan_exact_layout(
            gates,
            wires=8,
            max_bond=cap,
            cutoff=cutoff,
            ownership=initial_mps_ownership(8, 2),
            local_world_size=local,
        )

    assert plan(16) is not None
    assert plan(15) is None
    assert plan(16, 1e-7) is None
    with pytest.raises(ValueError, match="equal-sized"):
        plan(16, local=3)
    gates = (pair,)
    assert plan(16) is None
    gates = (Instruction("cx", (2, 8)),)
    with pytest.raises(ValueError, match="unitary"):
        plan(16)


def test_layout_timing_checks_slowest_rank_per_iteration() -> None:
    from benchmarks.mps_layout_audit import timing

    row = dict(
        rank_ownership=[
            dict(samples_ms=[1, 4, 1, 4, 1]),
            dict(samples_ms=[3, 1, 3, 1, 3]),
        ],
        samples_ms=[3, 4, 3, 4, 3],
        median_ms=3,
    )
    assert timing(row, 5) == 3
    row["median_ms"] = 1
    with pytest.raises(ValueError, match="rank timing"):
        timing(row, 5)
    with pytest.raises(ValueError, match="samples"):
        timing(row, 6)


@pytest.mark.parametrize("ranks,local", [(2, 1), (4, 2), (8, 8)])
def test_zero_input_reverse_layout_never_adds_crossings(ranks, local):
    improved = 0
    for case in (SUITE[3], *ROUTING_CASES):
        ownership = initial_mps_ownership(case.wires, ranks)
        gates = trial_gates(case)
        old = layout_gates(case, gates, ownership, local)
        new = layout_gates(case, gates, ownership, local, reverse=True)
        torch.testing.assert_close(
            dense(case.wires, new), dense(case.wires, gates), atol=1e-12, rtol=1e-12
        )
        for stride in {1, local}:
            cuts = {ownership[i][-1] for i in range(stride - 1, ranks - 1, stride)}
            a, b = [
                sum(len(w) == 2 and min(w) in cuts for w, _ in stream)
                for stream in (old, new)
            ]
            assert b <= a
            improved += b < a
    assert improved
