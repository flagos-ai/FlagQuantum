"""Verify that interrupted sharded sweeps resume at a committed window."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from benchmarks.runners.tn.dmrg_u1_checkpoint import Checkpoint
from benchmarks.runners.tn.dmrg_u1_resume import run


def _worker(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        base = root / "full"
        path = root / "resumed"
        reference = run(base, group, "cpu", 8, 2, 2)
        partial = run(path, group, "cpu", 8, 2, 2, until=4)
        assert not partial["sweep_complete"] and "energy" not in partial
        with pytest.raises(RuntimeError, match="Checkpoint I/O"):
            run(path, group, "cpu", 8, 3, 2, True)
        with pytest.raises(RuntimeError, match="Checkpoint I/O"):
            run(path, group, "cpu", 8, 2, 2)
        write = Checkpoint._write

        def fail(self: Checkpoint, file: Path, data: object) -> None:
            if rank == 1 and file.name.endswith("state.pt"):
                raise OSError("Simulated disk failure")
            write(self, file, data)

        with (
            patch.object(Checkpoint, "_write", fail),
            pytest.raises(RuntimeError, match="Checkpoint I/O"),
        ):
            run(path, group, "cpu", 8, 2, 2, True, until=5)
        assert json.loads((path / "latest.json").read_text())["step"] == 4
        mid = run(path, group, "cpu", 8, 2, 2, True, until=10)
        assert mid["start_step"] == 4 and mid["completed_steps"] == 10
        end = run(path, group, "cpu", 8, 2, 2, True)
        assert end["start_step"] == 10 and end["completed_steps"] == 14
        assert end["sweep_complete"] and not end["scalability_claim_allowed"]
        for key in ("energy", "norm_squared", "max_residual", "discarded_weight"):
            assert end[key] == pytest.approx(reference[key], abs=1e-12, rel=1e-12)
        for key in ("iterations", "split_counts", "peak_bond"):
            assert end[key] == reference[key]
        files = sorted(path.glob(f"*-{rank}-*.pt"))
        assert len(files) == 9
        for file in files:
            actual = torch.load(file, weights_only=True)
            expected = torch.load(base / file.name, weights_only=True)
            if file.name.endswith("state.pt"):
                torch.testing.assert_close(actual["rng"], expected["rng"])
            else:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        events = [
            json.loads(line)
            for line in (path / f"rank-{rank}.jsonl").read_text().splitlines()
        ]
        commits = [e for e in events if e["event"] == "committed"]
        assert [e["window"] for e in commits] == list(range(7)) + list(
            reversed(range(7))
        )
        # Extend a legacy single-sweep checkpoint, then restart mid-sweep.
        metadata = path / f"14-{rank}-state.pt"
        legacy = torch.load(metadata, weights_only=True)
        legacy.pop("history")
        torch.save(legacy, metadata)
        dist.barrier()
        second = run(path, group, "cpu", 8, 2, 2, True, until=19, sweeps=2)
        assert second["completed_steps"] == 19 and not second["converged"]
        assert second["sweep_history"] == end["sweep_history"]
        resumed = run(path, group, "cpu", 8, 2, 2, True, sweeps=2)
        full = run(root / "double", group, "cpu", 8, 2, 2, sweeps=2)
        assert resumed["completed_steps"] == 28 and resumed["sweep_complete"]
        assert resumed["iterations"] == full["iterations"]
        assert resumed["sweep_history"] == full["sweep_history"]
        assert resumed["energy"] == full["energy"]
        assert not resumed["converged"]
        dist.barrier()
        if rank == 1:
            (path / "28-1-state.pt").write_bytes(b"incomplete")
        dist.barrier()
        with pytest.raises(RuntimeError, match="Checkpoint I/O"):
            run(path, group, "cpu", 8, 2, 2, True, sweeps=2)
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
def test_restart_both_directions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    mp.spawn(_worker, args=(tmp_path,), nprocs=2)


def _cuda_worker(rank: int, root: Path) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=(root / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
        device_id=torch.device("cuda", rank),
    )
    try:
        group = dist.group.WORLD
        assert group is not None
        reference = run(root / "full", group, "cuda", 8, 2, 2)
        save = Checkpoint.save

        def verify(cp: Checkpoint, step: int, site: int) -> None:
            save(cp, step, site)
            assert all(
                t.device.type == "cpu"
                for block in cp.env.state.blocks
                for t in block.values()
            )

        with patch.object(Checkpoint, "save", verify):
            run(root / "partial", group, "cuda", 8, 2, 2, until=4)
            result = run(root / "partial", group, "cuda", 8, 2, 2, resume=True)
        assert result["iterations"] == reference["iterations"]
        for key in ("energy", "norm_squared", "max_residual", "discarded_weight"):
            assert result[key] == pytest.approx(reference[key], abs=1e-11, rel=1e-11)
    finally:
        dist.destroy_process_group()


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.distributed_accel
@pytest.mark.skipif(
    not dist.is_nccl_available() or torch.cuda.device_count() < 2,
    reason="requires two CUDA devices and NCCL",
)
def test_cuda_host_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    mp.spawn(_cuda_worker, args=(tmp_path,), nprocs=2)
