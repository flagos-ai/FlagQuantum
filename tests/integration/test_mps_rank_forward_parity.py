"""Exercise real boundary transfers with both truncated and exact circuits."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from benchmarks.mps_forward_parity import Case
from benchmarks.mps_sharded_forward import measure
from flagquantum.runtime.executors.mps import canonicalization, forward

pytestmark = pytest.mark.integration


def _worker(rank: int, rendezvous: str, world: int) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world,
        init_method=rendezvous,
        timeout=timedelta(seconds=45),
    )
    try:
        for case in (
            Case("ghz", world, 1, 2),
            Case("ghz", 8, 1, 2),
            Case("brickwork", 10, 8, 4),
            Case("random", 8, 6, 4, 777),
        ):
            for inward in (False, True):
                with (
                    patch.object(
                        forward,
                        "instruction_matrix_for_mps",
                        wraps=forward.instruction_matrix_for_mps,
                    ) as matrix,
                    patch.object(
                        canonicalization,
                        "_left_step",
                        wraps=canonicalization._left_step,
                    ) as left,
                    patch.object(
                        canonicalization,
                        "_right_step",
                        wraps=canonicalization._right_step,
                    ) as right,
                ):
                    result = measure(
                        case,
                        torch.device("cpu"),
                        1,
                        weighted=True,
                        waves=True,
                        overlap=True,
                        inward=inward,
                        cost_floor=0.25 if inward else 0.0,
                    )
                for step, direction in ((left, 1), (right, -1)):
                    for call in step.call_args_list:
                        state, wire = call.args
                        assert (
                            wire in state.local_tensors
                            or wire + direction in state.local_tensors
                        )
                if case.family == "ghz":
                    # Each cut occurs once per run. Only its two owners prepare
                    # the matrix. Include one warmup and one measured iteration.
                    assert matrix.call_count == 2 * (
                        int(rank > 0) + int(rank + 1 < world)
                    )
                if rank:
                    assert result is None
                    continue
                assert result is not None and result["passed"]
                ranks = result["rank_ownership"]
                if result["planned_exchange"]:
                    assert all(r["p2p"]["descriptor_message_count"] == 0 for r in ranks)
                assert len({r["host_token"] for r in ranks}) == 1
                assert all(r["device_token"] is None for r in ranks)
                assert result["samples_ms"] == [max(r["samples_ms"][0] for r in ranks)]
                assert result["reference_norm2"] == pytest.approx(1.0, abs=1e-5)
                assert result["canonical_ok"]
                assert result["canonical_center"] == (
                    case.wires // 2 if inward else case.wires - 1
                )
                assert result["canonical_residual"] <= 1e-5
                assert result["center_norm2"] == pytest.approx(
                    result["norm2"], abs=1e-4
                )
                assert result["distribution_semantics"] == "sharded_across_ranks"
                assert result["communication"]["boundary_payload_bytes"] > 0
                assert (
                    result["memory"]["torch_peak_allocated_bytes_by_rank"]
                    == [None] * world
                )
                comm = result["communication"]
                assert comm["p2p_by_scope"]["inter_node"] == dict(
                    sends=0, payload_bytes=0
                )
                assert (
                    comm["p2p_by_scope"]["intra_node"]["payload_bytes"]
                    == comm["p2p_payload_bytes_including_canonicalization"]
                )
                assert not result["scalability_claim_allowed"]
                if case.family == "brickwork":
                    assert result["fidelity_vs_untruncated"] < 0.999
                    if world == 2:
                        assert (
                            bool(result["boundary_bucket_sizes"])
                            == result["boundary_buckets"]
                        )
                        assert (
                            result["rank_ownership"][1]["p2p"]["overlap_work_seconds"]
                            > 0
                        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required"
)
@pytest.mark.parametrize(
    "world,buckets,defaults",
    [
        (2, False, False),
        (3, False, False),
        (2, True, False),
        (3, True, False),
        (2, True, True),
    ],
)
def test_sharded_forward_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    buckets: bool,
    defaults: bool,
) -> None:
    monkeypatch.setenv("FQ_MPS_PLANNED_EXCHANGE", str(int(world == 3)))
    if defaults:
        monkeypatch.delenv("FQ_MPS_BALANCED_SVD", raising=False)
    else:
        monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    monkeypatch.delenv("FQ_MPS_FIXED_RANK_QR", raising=False)
    monkeypatch.setenv("FQ_TRITON_MPS_SHARDED", str(int(buckets)))
    monkeypatch.setenv("FQ_MPS_SHARD_BUCKETS", str(int(buckets)))
    monkeypatch.setenv("FQ_MPS_BOUNDARY_BUCKETS", str(int(buckets)))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(world))
    mp.spawn(
        _worker,
        args=((tmp_path / "rendezvous").as_uri(), world),
        nprocs=world,
        join=True,
    )


def _validation_worker(rank: int, rendezvous: str) -> None:
    from benchmarks.mps_sharded_forward import _validation_phase

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=30),
    )
    try:
        with (
            pytest.raises(
                RuntimeError if rank else ValueError, match="test validation failure"
            ),
            _validation_phase(),
        ):
            if rank == 0:
                raise ValueError("test validation failure")
        row = measure(
            Case("brickwork", 32, 5, 32),
            torch.device("cpu"),
            1,
            weighted=True,
            waves=True,
            overlap=True,
            inward=True,
            cost_floor=0.25,
        )
        if rank == 0:
            assert row is not None and row["passed"]
            assert row["fidelity_vs_untruncated"] == pytest.approx(1.0, abs=1e-5)
        else:
            assert row is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required"
)
def test_validation_failure_then_exact_inward_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    mp.spawn(
        _validation_worker,
        args=((tmp_path / "validation").as_uri(),),
        nprocs=2,
        join=True,
    )


def _controlled_worker(rank: int, rendezvous: str) -> None:
    import os

    import flagquantum as fq
    from flagquantum.runtime.executors.mps.transport import (
        forward_sends_by_peer,
        mps_p2p_stats,
        reset_mps_p2p_stats,
    )

    os.environ["FQ_MPS_PLANNED_EXCHANGE"] = "1"
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=3,
        init_method=rendezvous,
        timeout=timedelta(seconds=45),
    )
    try:
        c = fq.Circuit(6, dtype=torch.complex128)
        for q in range(6):
            c.ry(q, 0.3 + q * 0.2).rz(q, 0.21 * q)
        c.cx(0, 1).cx(2, 1).cz(3, 4).h(2).cx(1, 2).cx(5, 4).rzz(4, 3, 0.37)
        for cap, active in [(4, True), (2, False)]:
            reset_mps_p2p_stats()
            with torch.no_grad():
                output = forward.execute_torch_distributed_mps_forward(
                    c,
                    device="cpu",
                    dtype=torch.complex128,
                    max_bond=cap,
                    rebalance_threshold=float("inf"),
                    inward_canonicalization=True,
                    controlled_expansion=True,
                )
            assert output.canonicalization.messages_by_rank == (2, 3, 2)
            assert mps_p2p_stats()["descriptor_message_count"] == 0
            records = output.truncation_records
            assert len(records) == 6
            assert all(
                (r["method"] == "controlled_expansion") == active for r in records
            )
            assert output.boundary_gate_count == 4
            if active:
                assert output.boundary_messages == output.boundary_bytes == 0
                assert sum(v[0] for v in forward_sends_by_peer().values()) == int(
                    rank != 1
                )
                assert max(output.bond_dimensions) <= cap
                assert output.canonicalization.residual < 1e-12
                assert all(r["discarded_weight"] == 0 for r in records)
            else:
                assert output.boundary_messages > 0
            state = forward.gather_mps_for_validation(output)
            if active and rank == 0:
                torch.testing.assert_close(
                    state.to_statevector(), c.state(), atol=1e-11, rtol=1e-11
                )
            dist.barrier()

        os.environ["FQ_MPS_BALANCED_SVD"] = "1"
        native = fq.Circuit(6, dtype=torch.complex128)
        for q in range(6):
            native.ry(q, 0.1 + q * 0.3)
        native.cx(0, 1).cx(2, 3).cx(4, 5).cx(2, 1).rzz(3, 4, 0.13)
        with torch.no_grad():
            for enabled in (False, True):
                reset_mps_p2p_stats()
                os.environ["FQ_MPS_STRUCTURAL_RANK"] = str(int(enabled))
                output = forward.execute_torch_distributed_mps_forward(
                    native,
                    device="cpu",
                    dtype=torch.complex128,
                    max_bond=3,
                    rebalance_threshold=float("inf"),
                    inward_canonicalization=True,
                    overlap_boundary_work=True,
                )
                stats = mps_p2p_stats()
                assert (
                    stats["static_payload_message_count"]
                    == stats["logical_tensor_count"]
                    > 0
                )
                assert stats["descriptor_message_count"] == 0
                boundary = [
                    r
                    for r in output.truncation_records
                    if r["source"] == "rank_boundary_gate"
                ]
                assert len(boundary) == 2
                assert all(r["rank"] == (2 if enabled else 3) for r in boundary)
                state = forward.gather_mps_for_validation(output)
                if rank == 0:
                    torch.testing.assert_close(
                        state.to_statevector(), native.state(), atol=1e-11, rtol=1e-11
                    )
                dist.barrier()
            # Alternate the orientation of the last cut and interleave
            # local splits so rank-major error records must be restored.
            mixed = fq.Circuit(6, dtype=torch.complex128)
            for layer in range(5):
                for q in range(6):
                    mixed.ry(q, 0.23 * (q + 1) + layer * 0.17)
                mixed.cx(0, 1).cx(2, 3).cx(4, 5).cx(1, 2)
                if layer % 2:
                    mixed.cx(4, 3)
                else:
                    mixed.cx(3, 4)
            for cap in (2, 8):
                serial, shifted = [
                    forward.execute_torch_distributed_mps_forward(
                        mixed,
                        device="cpu",
                        dtype=torch.complex128,
                        max_bond=cap,
                        rebalance_threshold=float("inf"),
                        overlap_boundary_work=True,
                        inward_canonicalization=True,
                        solve_last_on_right=side,
                    )
                    for side in (False, True)
                ]
                with (
                    patch.dict("os.environ", {"FQ_MPS_FUSED_REPORT": "1"}),
                    patch.object(
                        forward,
                        "all_gather_json",
                        side_effect=AssertionError("separate gather"),
                    ),
                ):
                    fused = forward.execute_torch_distributed_mps_forward(
                        mixed,
                        device="cpu",
                        dtype=torch.complex128,
                        max_bond=cap,
                        rebalance_threshold=float("inf"),
                        overlap_boundary_work=True,
                        inward_canonicalization=True,
                        solve_last_on_right=True,
                    )
                    if cap == 2:
                        with pytest.raises(
                            RuntimeError, match="exceeded global_error_budget"
                        ):
                            forward.execute_torch_distributed_mps_forward(
                                mixed,
                                device="cpu",
                                dtype=torch.complex128,
                                max_bond=cap,
                                rebalance_threshold=float("inf"),
                                overlap_boundary_work=True,
                                inward_canonicalization=True,
                                solve_last_on_right=True,
                                global_error_budget=0.0,
                            )
                assert fused.truncation_records == shifted.truncation_records
                assert fused.canonicalization == shifted.canonicalization
                assert fused.bond_dimensions == shifted.bond_dimensions
                assert fused.rank_tensor_bytes == shifted.rank_tensor_bytes
                assert shifted.truncation_records == serial.truncation_records
                assert shifted.bond_dimensions == serial.bond_dimensions
                assert shifted.boundary_messages == serial.boundary_messages
                for wire, tensor in serial.shard_state.local_tensors.items():
                    torch.testing.assert_close(
                        shifted.shard_state.local_tensors[wire], tensor, rtol=0, atol=0
                    )
                if cap == 2:
                    assert any(
                        r["discarded_weight"] > 0 for r in serial.truncation_records
                    )
            with pytest.raises(ValueError, match="requires fixed planned"):
                forward.execute_torch_distributed_mps_forward(
                    native,
                    device="cpu",
                    cutoff=1e-7,
                    rebalance_threshold=float("inf"),
                    solve_last_on_right=True,
                )
            reset_mps_p2p_stats()
            forward.execute_torch_distributed_mps_forward(
                native,
                device="cpu",
                dtype=torch.complex128,
                max_bond=3,
                cutoff=1e-7,
                rebalance_threshold=float("inf"),
            )
            assert mps_p2p_stats()["descriptor_message_count"] > 0
            assert mps_p2p_stats()["static_payload_message_count"] == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required"
)
def test_controlled_cross_cuts_and_whole_program_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "3")
    mp.spawn(
        _controlled_worker,
        args=((tmp_path / "controlled").as_uri(),),
        nprocs=3,
        join=True,
    )
