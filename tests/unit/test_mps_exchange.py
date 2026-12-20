"""Static shape replay and transport invariants for rank-owned forward."""

from types import SimpleNamespace

import pytest
import torch

import flagquantum as fq
from flagquantum.runtime.executors.mps import transport
from flagquantum.runtime.executors.mps.exchange import plan_exchange

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("structural,kept", [(False, 3), (True, 2)])
def test_exchange_tracks_reversed_boundary_and_remote_updates(structural, kept):
    gates = fq.Circuit(4).h(2).cx(0, 1).cx(2, 3).cx(2, 1).to_ir().instructions
    for rank in range(3):
        plan = plan_exchange(
            gates,
            {0: 0, 1: 0, 2: 1, 3: 2},
            rank,
            batch=3,
            cap=3,
            structural=structural,
            expand=False,
            center=2,
            inward=True,
        )
        if rank in (0, 1):
            assert plan.gates[3] == ((3, 1, 2, 2), (3, kept, 2, 2))
            assert plan.left_sweep == {1: (3, kept, kept, 1)}
        else:
            assert plan.left_sweep == {} and 3 not in plan.gates
        if rank in (1, 2):
            assert plan.gates[2] == ((3, 1, 2, 1), (3, 2, 2, 1))
            assert plan.right_sweep == {3: (3, 2, 2, 1)}


@pytest.mark.parametrize("inward", [True, False])
def test_expansion_rectangular_qr(inward):
    gates = fq.Circuit(2).cx(0, 1).cx(1, 0).cx(0, 1).to_ir().instructions
    plan = plan_exchange(
        gates,
        {0: 0, 1: 1},
        1,
        batch=2,
        cap=8,
        structural=False,
        expand=True,
        center=0,
        inward=inward,
    )
    assert plan.gates == {}
    assert plan.left_sweep == ({} if inward else {0: (2, 2, 8, 1)})
    assert plan.right_sweep == {1: (2, 8 if inward else 2, 2, 1)}


def test_wrong_send_shape_fails_before_launch():
    with pytest.raises(RuntimeError, match="planned send"):
        transport._send_tensor_p2p(torch.empty(2, 3), dst=1, planned=(3, 2))


def test_cpu_overlap_drains_receive_on_error(monkeypatch):
    events = []

    def post(ops):
        events.append("post")
        return [SimpleNamespace(wait=lambda **kw: events.append("wait"))]

    def fail():
        events.append("work")
        raise ValueError("local failure")

    monkeypatch.setattr(transport.dist, "batch_isend_irecv", post)
    monkeypatch.setattr(transport, "_MPS_P2P_STATS", transport.mps_p2p_stats())
    with pytest.raises(ValueError, match="local failure"):
        transport._wait_batched_p2p([], diagnostic="test", overlap_work=fail)
    assert events == ["post", "work", "wait"]


def test_right_owner_receives_left_site_with_middle_width_last():
    ir = fq.Circuit(5).cx(1, 2).cx(3, 2).cx(3, 4).cx(2, 3).to_ir()
    for rank in (0, 1):
        args = dict(
            batch=2, cap=3, structural=True, expand=False, center=2, inward=True
        )
        owners = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1}
        plan = plan_exchange(ir.instructions, owners, rank, right_solve_cut=3, **args)
        baseline = plan_exchange(ir.instructions, owners, rank, **args)
        assert plan.gates == {
            1: ((2, 2, 2, 1), (2, 2, 2, 2)),
            3: ((2, 2, 2, 2), (2, 2, 2, 3)),
        }
        assert plan.right_sweep == baseline.right_sweep
        assert plan.left_sweep == baseline.left_sweep
        assert plan.gates != baseline.gates


def test_refinement_switch_preserves_traffic():
    gates = [
        SimpleNamespace(wires=(q, q + 1))
        for layer in range(16)
        for q in range(layer % 2, 63, 2)
    ]
    for rank in range(2):
        options = dict(
            batch=1, cap=64, structural=True, expand=False, center=32, inward=True
        )
        args = (gates, {q: q // 32 for q in range(64)}, rank)
        base = plan_exchange(*args, **options)
        candidate = plan_exchange(*args, refine=True, **options)
        assert base.refine_start is None
        assert 13 * 31 <= candidate.refine_start < 14 * 32
        candidate.refine_start = None
        assert candidate == base
