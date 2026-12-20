"""Exercise real boundary transfers with both truncated and exact circuits."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from benchmarks.mps_forward_parity import Case
from benchmarks.mps_sharded_forward import measure

pytestmark = pytest.mark.integration


def _worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=45),
    )
    try:
        for case in (
            Case("ghz", 8, 1, 2),
            Case("brickwork", 10, 8, 4),
            Case("random", 8, 6, 4, 777),
        ):
            result = measure(
                case, torch.device("cpu"), 1, weighted=True, waves=True, overlap=True
            )
            if rank:
                assert result is None
                continue
            assert result is not None and result["passed"]
            assert result["distribution_semantics"] == "sharded_across_ranks"
            assert result["communication"]["boundary_payload_bytes"] > 0
            assert not result["scalability_claim_allowed"]
            if case.family == "brickwork":
                assert result["fidelity_vs_untruncated"] < 0.999
                assert result["rank_ownership"][1]["p2p"]["overlap_work_seconds"] > 0
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required"
)
def test_sharded_forward_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FQ_MPS_BALANCED_SVD", "auto")
    monkeypatch.delenv("FQ_MPS_FIXED_RANK_QR", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
