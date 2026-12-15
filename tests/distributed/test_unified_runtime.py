"""Run the complete offline workflow with two CPU ranks."""

import json
import os
from pathlib import Path

import pytest

from flagquantum.runtime._sparse_memory import run_sparse
from flagquantum.runtime.distributed import init_torch_distributed
from flagquantum.runtime.unified import CircuitPauli, SparsePlan, UnifiedRuntime
from tests.distributed.test_sharded_twin_workflow import _launch

pytestmark = [pytest.mark.distributed, pytest.mark.distributed_cpu]


def _plan(batch_size: int | None, *, tune: bool = False) -> SparsePlan:
    return SparsePlan(
        distance=5,
        rounds=3,
        shots=129,
        batch_size=batch_size,
        autotune=tune,
        adaptive=tune and os.getenv("FQ_TEST_ADAPTIVE") == "1",
        tuning_cache=os.getenv("FQ_TEST_CACHE") if tune else None,
        noise=CircuitPauli(0.01, 0.03, 0.01, 0.05),
    )


@pytest.mark.parametrize("mode", ["explicit", "automatic", "tuned"])
def test_rank_zero_report(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FQ_TEST_BATCH_MODE", mode)
    pytest.importorskip("stim")
    output = _launch("tests.distributed.test_unified_runtime")
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert len(rows) == 1
    row = rows[0]
    assert row["training"]["sharded"]
    assert row["placement"]["world_size"] == 2
    assert row["placement"]["collective"] == "gloo"
    assert row["verification"]["fidelity"] == pytest.approx(1, abs=1e-6)
    assert row["logical_vqe"]["seed"] == 13004
    assert row["logical_vqe"]["shots"] == 67
    assert row["circuit_pauli"]["bases"]["x"]["seed"] == 13006
    sparse = row["sparse_memory"]
    assert sparse["distribution_semantics"] == "sharded_across_ranks"
    assert (sparse["world_size"], sparse["local_world_size"], sparse["node_count"]) == (
        2,
        2,
        1,
    )
    assert sparse["communication_per_basis"] == {
        "broadcast": 1,
        "all_reduce": 3,
        "all_gather": 1,
    }
    assert not sparse["scalability_claim_allowed"] and sparse["blockers"]
    single = run_sparse(_plan(7), init_torch_distributed(device="cpu"))
    for basis, expected in (("z", [65, 64]), ("x", [64, 65])):
        data = sparse["bases"][basis]
        assert [p["shots"] for p in data["placements"]] == expected
        if mode == "tuned":
            for worker in data["placements"]:
                if worker["shots"] == 65:
                    assert worker["batch_mode"] == "tuned"
                    assert len(worker["tuning_trials"]) == 2
                    assert worker["batch_size"] in (64, 65)
                else:
                    assert worker["batch_mode"] == "automatic"
                    assert not worker["tuning_trials"]
        elif mode == "automatic":
            assert [p["batch_size"] for p in data["placements"]] == expected
            assert [p["largest_input_batch"] for p in data["placements"]] == expected
            assert all(p["decoder_calls"] == 1 for p in data["placements"])
        else:
            assert all(p["batch_size"] == 11 for p in data["placements"])
        for key in (
            "sha256",
            "input_sha256",
            "prediction_sha256",
            "errors",
            "raw_flips",
            "shots",
        ):
            assert data[key] == single["bases"][basis][key]
    memory = row["surface_memory"]
    assert memory["shots"] == 67 and memory["disagreements"] == 0
    assert memory["pilot_seeds"] == [13000, 13001]
    assert memory["test_seeds"] == [13002, 13003]


def test_fresh_process_reuses_only_tunable_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("stim")
    monkeypatch.setenv("FQ_TEST_BATCH_MODE", "tuned")
    monkeypatch.setenv("FQ_TEST_CACHE", str(tmp_path))
    for expected in ("probe", "disk"):
        monkeypatch.setenv("FQ_TEST_ADAPTIVE", "1" if expected == "disk" else "0")
        output = _launch("tests.distributed.test_unified_runtime")
        report = json.loads(
            next(line for line in output.splitlines() if line.startswith("{"))
        )
        for basis in report["sparse_memory"]["bases"].values():
            for worker in basis["placements"]:
                assert worker["tuning_source"] == (
                    expected if worker["shots"] == 65 else "none"
                )
                if expected == "disk":
                    assert worker["tuning_seconds"] == 0
                    assert worker["initial_batch_size"] == worker["batch_size"]
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_balance_and_pre_exchange_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("stim")
    monkeypatch.setenv("FQ_TEST_BATCH_MODE", "balance")
    output = _launch("tests.distributed.test_unified_runtime")
    assert "balanced and recovered" in output


def _exercise_balance() -> None:
    from dataclasses import replace
    from unittest.mock import patch

    from examples.qec.sparse_scaling import fingerprint
    from flagquantum.runtime import _sparse_memory as sparse
    from flagquantum.runtime._sparse_balance import Balance
    from flagquantum.runtime.distributed import destroy_torch_distributed

    ctx = init_torch_distributed(device="cpu", timeout_seconds=30)
    try:
        plan = SparsePlan(
            distance=3, rounds=2, shots=3073, batch_size=192, balance=True
        )
        from examples.training.unified_runtime import calibration_views
        from flagquantum.errors import ValidationError
        from flagquantum.runtime import _memory_policy as policy

        if ctx.rank:
            with (
                patch.object(
                    sparse,
                    "_compile_basis",
                    side_effect=RuntimeError("compile failure"),
                ),
                pytest.raises(RuntimeError, match="compile failure"),
            ):
                run_sparse(plan, ctx)
        else:
            with pytest.raises(ValidationError, match="sparse z preparation"):
                run_sparse(plan, ctx)
        twin = calibration_views(17)[1]
        sampler = policy.compile_stim_sampler
        for fail_at, stage in ((1, "pilot"), (2, "audit")):
            attempts = 0

            def fail_sampler(*args, fail_at=fail_at, **kwargs):
                nonlocal attempts
                attempts += 1
                if ctx.rank and attempts == fail_at:
                    raise RuntimeError("sampler failure")
                return sampler(*args, **kwargs)

            with (
                patch.object(policy, "compile_stim_sampler", fail_sampler),
                pytest.raises(
                    RuntimeError if ctx.rank else ValidationError,
                    match="sampler failure" if ctx.rank else stage,
                ),
            ):
                policy.run_memory(
                    policy.MemoryPlan(distance=3, rounds=2, shots=65, pilot_shots=16),
                    twin,
                    ctx,
                )
        short = run_sparse(replace(plan, shots=129), ctx)
        assert short["communication_per_basis"]["all_gather"] == 1
        assert short["bases"]["z"]["balance"] is None
        with (
            patch.object(
                sparse,
                "_free_bytes",
                side_effect=RuntimeError("injected") if ctx.rank else None,
                return_value=None,
            ),
            pytest.raises(RuntimeError, match="injected" if ctx.rank else "pilot"),
        ):
            run_sparse(plan, ctx)
        # Reuse the same group to prove all ranks exited the failed exchange.
        reference = run_sparse(replace(plan, balance=False), ctx)
        exchange = Balance.exchange

        def known_cost(self: Balance, cost: int) -> None:
            assert cost > 0
            exchange(self, 1 + ctx.rank)

        with patch.object(Balance, "exchange", known_cost):
            result = run_sparse(plan, ctx)
        assert fingerprint(reference) == fingerprint(result)
        assert result["communication_per_basis"]["all_gather"] == 2
        for basis in result["bases"].values():
            sched = basis["balance"]
            assert sched["ns_per_block"] == [1, 2]
            assert sched["moved_blocks"] > 0
            assert len(sched["tail_owners"]) == 25
            for rank, placement in enumerate(basis["placements"]):
                expected = 12 * 64 + sum(
                    min(64, plan.shots - i * 64)
                    for i, r in enumerate(sched["tail_owners"], 24)
                    if rank == r
                )
                assert placement["shots"] == expected
        periodic = replace(plan, shots=6145, balance_interval=8)
        decode = sparse.CorrelatedDecoder.decode
        calls = 0

        def fail_after_prefix(self, detectors):
            nonlocal calls
            calls += 1
            if ctx.rank == 1 and calls == 5:
                raise RuntimeError("late failure")
            return decode(self, detectors)

        with (
            patch.object(sparse.CorrelatedDecoder, "decode", fail_after_prefix),
            pytest.raises(RuntimeError, match="late failure" if ctx.rank else "pilot"),
        ):
            run_sparse(periodic, ctx)
        # Force opposite slow ranks, then equal costs. The process group
        # must still work after a failure between collectives.
        costs = [[1, 3], [3, 1], [1, 1], [1, 1]]

        def changing_cost(self: Balance, cost: int) -> None:
            assert cost > 0
            exchange(self, costs[len(self.windows)][ctx.rank])

        with patch.object(Balance, "exchange", changing_cost):
            result = run_sparse(periodic, ctx)
        baseline = run_sparse(
            replace(periodic, balance=False, balance_interval=None), ctx
        )
        assert fingerprint(result) == fingerprint(baseline)
        assert result["communication_per_basis"]["all_gather"] == 5
        for offset, basis in enumerate(("z", "x")):
            data = result["bases"][basis]
            sched = data["balance"]
            assert [w["ns_per_block"] for w in sched["windows"]] == costs
            assert [w["stop"] for w in sched["windows"]] == [40, 56, 72, 97]
            tail = sched["tail_owners"]
            assert tail[:16].count(0) == 12 and tail[16:32].count(1) == 12
            assert tail[32:] == [(i + offset) % 2 for i in range(56, 97)]
            for rank, p in enumerate(data["placements"]):
                assert p["shots"] == 64 * (12 + tail.count(rank)) - 63 * (
                    tail[-1] == rank
                )

        # Z stays even. X alternates its slower rank at every exchange.
        def variable_cost(self: Balance, cost: int) -> None:
            assert cost > 0
            slow = self.offset == 1 and ctx.rank == len(self.windows) % 2
            exchange(self, 3 if slow else 1)

        auto = replace(periodic, shots=12289, balance_interval="auto")
        with patch.object(Balance, "exchange", variable_cost):
            live = run_sparse(auto, ctx)
        reference = run_sparse(replace(auto, balance=False, balance_interval=None), ctx)
        assert fingerprint(live) == fingerprint(reference)
        assert live["communication_per_basis"]["all_gather"] == {"z": 6, "x": 11}
        for basis, target in (("z", [12, 12, 24, 24, 32]), ("x", [8] * 10)):
            schedule = live["bases"][basis]["balance"]
            windows = schedule["windows"]
            assert [w["interval"] for w in windows] == target
            assert windows[-1]["stop"] == auto.blocks
            assert len(schedule["tail_owners"]) == auto.blocks - 24
        if ctx.rank == 0:
            print("balanced and recovered")
    finally:
        destroy_torch_distributed()


def test_resident_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("stim")
    monkeypatch.setenv("FQ_TEST_BATCH_MODE", "resident")
    assert "resident-ok" in _launch("tests.distributed.test_unified_runtime")


if __name__ == "__main__":
    import torch.distributed as dist

    from tests.integration.test_unified_runtime import request

    mode = os.getenv("FQ_TEST_BATCH_MODE", "explicit")
    if mode == "resident":
        from unittest.mock import patch

        from flagquantum.errors import ValidationError
        from flagquantum.runtime.workflow import Workflow

        with UnifiedRuntime("cpu").session() as runtime:
            group = dist.group.WORLD
            rank = dist.get_rank()
            with (
                patch.object(Workflow, "run", side_effect=RuntimeError("injected")),
                pytest.raises(RuntimeError if rank == 0 else ValidationError),
            ):
                runtime.run(**request())
            for shots in (129, 257):
                from dataclasses import replace

                result = runtime.run(
                    **request(),
                    sparse=replace(_plan(11), shots=shots),
                    logical=True,
                    circuit_pauli=CircuitPauli(),
                )
                assert dist.group.WORLD is group
                if rank == 0:
                    assert (
                        result.report["sparse_memory"]["bases"]["x"]["shots"] == shots
                    )
                    assert result.report["verification"]["fidelity"] > 0.999999
                else:
                    assert result is None
        assert not dist.is_initialized()
        print("resident-ok")
        raise SystemExit(0)
    if mode == "balance":
        _exercise_balance()
        raise SystemExit(0)
    output = UnifiedRuntime("cpu").run(
        **request(),
        logical=True,
        circuit_pauli=CircuitPauli(),
        sparse=_plan(11 if mode == "explicit" else None, tune=mode == "tuned"),
    )
    assert not dist.is_initialized()
    if output is not None:
        print(json.dumps(output.report, allow_nan=False))
