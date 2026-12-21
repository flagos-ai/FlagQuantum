"""Fixed forward shape reuse must never retain numerical inputs."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

import flagquantum as fq
from benchmarks.mps_strong_scaling import _check_schedule
from flagquantum.core.ir.circuit import Instruction
from flagquantum.runtime.executors.mps.forward import (
    execute_torch_distributed_mps_forward,
)
from flagquantum.runtime.executors.mps.schedule import (
    _SCHEDULE,
    _reuse_forward_schedule,
    _schedule_key,
)

pytestmark = pytest.mark.unit


def test_schedule_guards(monkeypatch):
    gate = Instruction("cx", (0, 1))

    def key(g=gate, **kwargs):
        options = dict(
            ownership=((0, 1), (2,)),
            rank=0,
            batch=1,
            cap=4,
            expand=True,
            center=None,
            inward=True,
            solve_right=False,
        )
        return _schedule_key((g,), **(options | kwargs))

    original = key()
    assert original is not None and key(Instruction("cz", (0, 1))) == original
    assert key(replace(gate, wires=(1, 0))) != original
    for change in (
        dict(ownership=((0,), (1, 2))),
        dict(batch=3),
        dict(rank=1),
        dict(cap=8),
        dict(expand=False),
        dict(center=2),
        dict(inward=False),
        dict(solve_right=True),
    ):
        assert key(**change) != original
    assert key(Instruction("swap", (0, 1))) is None
    assert key(Instruction("prebuilt", (0, 1), matrix=torch.eye(4))) is None
    for switch in (
        "FQ_MPS_BALANCED_SVD",
        "FQ_MPS_STRUCTURAL_RANK",
        "FQ_MPS_REFINE_PROJECTION",
        "FQ_MPS_FIXED_RANK_QR",
    ):
        with monkeypatch.context() as mp:
            mp.setenv(switch, "test")
            assert key() != original
    gate.metadata["is_channel"] = True
    assert key() is None


@torch.no_grad()
def test_fresh_state_and_changed_parameters(monkeypatch):
    if dist.is_initialized():
        pytest.skip("needs an isolated singleton process group")
    monkeypatch.setenv("FQ_MPS_PLANNED_EXCHANGE", "1")
    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:

        def run(ir, cap=2):
            return execute_torch_distributed_mps_forward(
                ir,
                max_bond=cap,
                rebalance_threshold=float("inf"),
                controlled_expansion=True,
            )

        x = torch.eye(2, dtype=torch.complex64)
        ir = fq.Circuit(2).any(0, matrix=x, name="prebuilt").cx(0, 1).to_ir()

        def dense(result):
            t = result.shard_state.local_tensors
            return torch.tensordot(t[0][0], t[1][0], dims=([-1], [0])).flatten()

        first = run(ir)
        with _reuse_forward_schedule() as scope:
            before = run(ir)
            torch.testing.assert_close(dense(before), dense(first))
            x.copy_(x.flip(0))
            after = run(ir)
            assert (scope.builds, scope.hits) == (1, 1)
            assert not torch.allclose(dense(after), dense(before))
            torch.testing.assert_close(
                dense(after), torch.tensor([0, 0, 0, 1], dtype=x.dtype)
            )
            with _reuse_forward_schedule() as nested:
                run(ir)
                assert nested.builds == 1 and nested.hits == 0
            assert _SCHEDULE.get() is scope
            run(ir, 4)
            assert scope.builds == 2
            ir.instructions[0].metadata["is_channel"] = True
            with pytest.raises(ValueError, match="route it"):
                run(ir, 4)
        assert scope.key is scope.plan is None
        assert _SCHEDULE.get() is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("counts", [(0, 1), (1, 2), (2, 3), (True, 3), (1, 3.0)])
def test_audit_schedule_counts(counts):
    r = dict(schedule_builds=1, schedule_hits=3)
    row = dict(samples_ms=[1] * 3, rank_ownership=[r, r.copy()])
    _check_schedule(row, True)
    with pytest.raises(ValueError, match="schedule"):
        _check_schedule(row, False)
    r["schedule_builds"], r["schedule_hits"] = counts
    with pytest.raises(ValueError, match="schedule"):
        _check_schedule(row, True)
