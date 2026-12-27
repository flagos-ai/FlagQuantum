"""Exercise default training diagnostics on two CPU ranks."""

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn

from benchmarks.runners.tn.default_distributed_training import measure_default_training
from benchmarks.runners.tn.distributed_autograd import measure_distributed_autograd
from benchmarks.runners.tn.slice_placement import measure_slice_placement

pytestmark = pytest.mark.integration


def _worker(rank: int, url: str) -> None:
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        row = measure_default_training(torch.device("cpu"))
        assert row["rank"] == rank
        assert row["cut_selection"] == "automatic"
        assert row["local_slice_batch_sizes"] == [2] * 7
        assert row["local_real_batches"] == [1] * 7
        assert row["reverse_collective_counts"] == [1] * 7
        assert row["local_cuda_peak_bytes"] == []
        assert row["local_cuda_allocated_before_bytes"] == []
        one = measure_default_training(torch.device("cpu"), slice_count=1)
        assert one["tasks_by_rank"] == {0: 1, 1: 1}
        assert len(one["slice_labels"]) == 1
        if rank == 0:
            assert one["rank_efficiency"] == one["two_rank_efficiency"]
            assert one["single_rank"]["tasks_by_rank"] == {0: 2}
        mixed = measure_default_training(torch.device("cpu"), rx_readout=True)
        assert mixed["rx_readout"] and not row["rx_readout"]
        assert mixed["local_real_batches"] == [0] * 7
        assert mixed["reverse_collective_counts"] == [1] * 7
        assert max(mixed["max_abs_error"].values()) < 1e-9
        for key in ("rank_reverse_ms", "rank_reduction_ms", "rank_optimizer_ms"):
            assert len(mixed[key]) == 7
            assert all(
                0 <= t <= whole
                for t, whole in zip(mixed[key], mixed["slowest_rank_ms"], strict=True)
            )
        for baseline in (row, mixed):
            placement = measure_slice_placement(torch.device("cpu"), baseline)
            assert placement["plan_identities"][0] == baseline["task_plan_identity"]
            assert len(set(placement["plan_identities"])) == 2
            assert placement["slice_indices"] == [
                [rank, rank + 2],
                [1 - rank, 3 - rank],
            ]
            assert placement["max_abs_error"] < 1e-9
            assert placement["reverse"]["scalability_claim_allowed"] is False
            assert placement["placement"] == (0, 1, 1, 0) * 3
            assert len(placement["local_ms"]) == len(placement["collective_ms"]) == 12
            controls = measure_distributed_autograd(torch.device("cpu"), baseline)
            assert "torch_einsum" in controls
            assert ("cotengra_torch" in controls) == (
                controls["cotengra_version"] == "0.8.3"
                and controls["autoray_version"] == "0.11.0"
            )
            for name in ("torch_einsum", "cotengra_torch"):
                if name not in controls:
                    continue
                control = controls[name]
                assert control["task_plan_identity"] == baseline["task_plan_identity"]
                assert (
                    control["optimizer_payload_bytes_per_rank"]
                    == baseline["optimizer_payload_bytes_per_rank"]
                )
                assert control["slice_indices"] == [rank, rank + 2]
                assert control["slice_labels"] == baseline["slice_labels"]
                assert (
                    control["parameter_owner_ranks"]
                    == baseline["parameter_owner_ranks"]
                )
                assert control["distribution_semantics"] == "sharded_across_ranks"
                assert not control["scalability_claim_allowed"]
                assert control["collectives_per_step"] == 2
                assert control["contraction_dtype"] == (
                    "torch.complex128" if baseline["rx_readout"] else "torch.float64"
                )
                assert max(control["max_abs_error"].values()) < 1e-9
                assert control["cuda_graph_replays"] == 0
                assert len(control["slowest_rank_ms"]) == 7
                if rank == 0:
                    assert control["single_rank"]["slice_indices"] == [0, 1, 2, 3]
                    assert control["two_rank_efficiency"] > 0
                else:
                    assert "single_rank" not in control
        pinned = measure_default_training(
            torch.device("cpu"), qubits=6, layers=3, sliced_labels=(7, 8)
        )
        assert pinned["qubits"] == 6 and pinned["layers"] == 3
        assert pinned["parameters"] == 18
        assert tuple(pinned["slice_labels"]) == (7, 8)
        assert pinned["cut_selection"] == "explicit"
        assert pinned["local_slice_batch_sizes"] == [1] * 7
        assert pinned["local_real_batches"] == [0] * 7
        assert max(pinned["max_abs_error"].values()) < 1e-9
        assert row["tasks_by_rank"] == {0: 2, 1: 2}
        assert set(row["parameter_owner_ranks"]) == {0, 1}
        assert row["local_peak_cuda_allocated_bytes"] is None
        assert row["reverse_payload_bytes_per_rank_last_step"] > 0
        assert row["scalability_claim_allowed"] is False
        assert row["scalability_blockers"]
        assert len(row["slowest_rank_ms"]) == 7
        assert row["median_step_ms"] > 0
        assert max(row["max_abs_error"].values()) < 1e-9
        if rank == 0:
            single = row["single_rank"]
            assert single["world_size"] == 1
            assert single["local_slice_batch_sizes"] == [4] * 7
            assert single["distribution_semantics"] == "single_rank"
            assert single["tasks_by_rank"] == {0: 4}
            assert single["slice_labels"] == row["slice_labels"]
            assert max(single["max_abs_error"].values()) < 1e-9
            ratio = single["median_step_ms"] / row["median_step_ms"]
            assert row["two_rank_speedup"] == ratio
            assert row["two_rank_efficiency"] == ratio / 2
        else:
            assert "single_rank" not in row
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required"
)
def test_public_training_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    launch: Callable[[Callable[[int, str], None], tuple[str], int, bool], object] = (
        spawn
    )
    launch(_worker, ((tmp_path / "group").as_uri(),), 2, True)


def _four_workers(rank: int, url: str) -> None:
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=4, timeout=timedelta(seconds=90)
    )
    try:
        row = measure_default_training(torch.device("cpu"), slice_count=1)
        assert row["rank"] == rank
        assert row["tasks_by_rank"] == dict.fromkeys(range(4), 1)
        assert row["requested_slice_count"] == 1
        assert len(row["slice_labels"]) == 2
        assert row["reverse_collective_counts"] == [1] * 7
        controls = measure_distributed_autograd(torch.device("cpu"), row)
        control = controls["torch_einsum"]
        assert control["task_plan_identity"] == row["task_plan_identity"]
        assert control["slice_indices"] == [rank]
        assert max(control["max_abs_error"].values()) < 1e-9
        assert "two_rank_speedup" not in row
        assert max(row["max_abs_error"].values()) < 1e-9
        if rank == 0:
            single = row["single_rank"]
            assert control["single_rank"]["slice_indices"] == list(range(4))
            assert control["rank_efficiency"] == control["rank_speedup"] / 4
            assert single["requested_slice_count"] == 2
            assert single["slice_labels"] == row["slice_labels"]
            assert single["tasks_by_rank"] == {0: 4}
            assert (
                row["rank_speedup"] == single["median_step_ms"] / row["median_step_ms"]
            )
            assert row["rank_efficiency"] == row["rank_speedup"] / 4
        else:
            assert "single_rank" not in row
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required"
)
def test_singleton_matches_expanded_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    launch: Callable[[Callable[[int, str], None], tuple[str], int, bool], object] = (
        spawn
    )
    launch(_four_workers, ((tmp_path / "group").as_uri(),), 4, True)
