"""Safety checks for eager rank-local lookahead and transport failure paths."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import flagquantum as fq
from flagquantum.core.ir import Instruction
from flagquantum.runtime.executors.mps import forward, transport
from flagquantum.runtime.executors.mps.forward_pairs import (
    independent_pair_work,
)
from flagquantum.runtime.executors.mps.state import RankOwnedMPSState
from flagquantum.simulation.mps.models import MPSConfig

pytestmark = pytest.mark.unit


def _rank(device: str = "cpu") -> RankOwnedMPSState:
    zero = torch.tensor([1, 0], device=device, dtype=torch.complex64).reshape(
        1, 1, 2, 1
    )
    return RankOwnedMPSState(
        n_qubits=6,
        bsz=1,
        rank=1,
        world_size=2,
        config=MPSConfig(max_bond=4),
        local_tensors={i: zero.clone() for i in range(2, 6)},
        ownership=((0, 1), (2, 3, 4, 5)),
    )


@torch.no_grad()
def test_lookahead_respects_dependencies_and_ownership() -> None:
    rank = _rank()
    gates = (Instruction("cx", (1, 2)), Instruction("cx", (4, 3)))
    cache: dict[int, Any] = {}
    work = independent_pair_work(gates, 0, rank, cache, True)
    assert work is not None and not cache
    work()
    assert set(cache) == {1}
    assert independent_pair_work(gates, 0, rank, cache, True) is None
    for blocked in ((2, 3), (0, 1)):
        seq = (gates[0], Instruction("cx", blocked), gates[1])
        assert independent_pair_work(seq, 0, rank, {}, True) is None
    assert (
        independent_pair_work((Instruction("cx", (0, 1)), gates[1]), 0, rank, {}, True)
        is None
    )


def test_failed_lookahead_drains_remote_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    monkeypatch.setattr(transport.dist, "P2POp", lambda _, tensor, *args: tensor)

    def transfer(ops, device, *, diagnostic):
        events.append("payload")
        ops[0].fill_(1)

    def overlap(ops, device, *, diagnostic, overlap_work):
        events.append("descriptor")
        ops[0].copy_(torch.tensor([-1, 2, 3]))
        overlap_work()

    def fail():
        events.append("work")
        raise ValueError("local failure")

    monkeypatch.setattr(transport, "_run_batched_p2p", transfer)
    monkeypatch.setattr(transport, "_run_batched_p2p_with_overlap", overlap)
    with pytest.raises(ValueError, match="local failure"):
        transport._recv_tensor_p2p(
            src=0, reference=torch.zeros(2, 3), overlap_work=fail
        )
    assert events == ["descriptor", "work", "payload"]


@pytest.mark.parametrize(
    "options",
    [
        dict(rebalance_threshold=1.5),
        dict(compile_site_kernels=True),
        dict(truncation_gradient_policy="exact"),
    ],
)
@torch.no_grad()
def test_pair_overlap_rejects_nonfixed_or_training_modes(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    monkeypatch.setattr(forward.dist, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="Pair overlap"):
        forward.execute_torch_distributed_mps_forward(
            fq.Circuit(4),
            overlap_boundary_work=True,
            **{"rebalance_threshold": float("inf"), **options},
        )
