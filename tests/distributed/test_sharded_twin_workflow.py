"""Two-rank integration coverage for the train-to-Twin handoff."""

import json
import os
import socket
import subprocess
import sys

import pytest
import torch

import flagquantum as fq
from examples.training.sharded_twin_routing import training_workflow
from flagquantum.runtime.distributed import (
    TorchDistributedContext,
    destroy_torch_distributed,
    init_torch_distributed,
    resolve_distributed_backend_policy,
)
from flagquantum.runtime.distributed.backend_policy import _local_replay_after_training

pytestmark = [pytest.mark.distributed, pytest.mark.distributed_cpu]


def _launch(module: str) -> str:
    # A static loopback rendezvous avoids advertising a non-local hostname.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--nproc-per-node=2",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            "-m",
            module,
        ],
        capture_output=True,
        text=True,
        timeout=150,
        env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    return completed.stdout


def test_real_shards_match_local_adam_and_one_package() -> None:
    output = _launch("examples.training.sharded_twin_routing")
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    ranks = sorted((r for r in rows if "rank" in r), key=lambda r: r["rank"])
    assert [r["rank"] for r in ranks] == [0, 1]
    assert ranks[0]["values"] == ranks[1]["values"]
    assert ranks[0]["losses"] == ranks[1]["losses"]
    assert all(
        r["local_state_bytes"] == 32 and r["communication_events"] > 0 for r in ranks
    )
    assert all(r["device"] == "cpu" and r["backend"] == "gloo" for r in ranks)
    [winner] = [r for r in rows if "winner" in r]
    assert winner["parameters"] == ranks[0]["values"]
    assert winner["world_size"] == 2
    assert winner["scores"][winner["winner"]] == min(winner["scores"].values())
    assert winner["fidelity"] == pytest.approx(1.0, abs=1e-6)
    assert set(winner["methods"]) == {
        "statevector",
        "mps",
        "density_matrix",
        "tensor_network",
    }
    local = training_workflow().run(
        initial={"theta": 0.4, "phi": 0.2}, steps=4, lr=0.1, methods=["statevector"]
    )
    assert local.training is not None
    assert ranks[0]["values"] == pytest.approx(
        local.training.parameters.tolist(), abs=1e-6
    )
    assert ranks[0]["losses"] == pytest.approx(local.training.history, abs=1e-6)
    assert winner["verified_energy"] == pytest.approx(local.energy, abs=1e-6)
    assert winner["verified_energy"] != pytest.approx(ranks[0]["losses"][-1])


def test_local_replay_scope_restores_launcher_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    with (
        pytest.raises(RuntimeError, match="synthetic failure"),
        _local_replay_after_training(),
    ):
        assert resolve_distributed_backend_policy().effective_world_size == 1
        assert os.environ["WORLD_SIZE"] == "2"
        raise RuntimeError("synthetic failure")
    assert resolve_distributed_backend_policy().effective_world_size == 2


def test_no_implicit_single_rank_training() -> None:
    context = TorchDistributedContext(0, 1, 0, "gloo", torch.device("cpu"), False)
    with pytest.raises(ValueError, match="multi-rank"):
        training_workflow().train_sharded(context, initial={"theta": 0.3, "phi": 0.1})


def test_rank_disagreement_and_template_checks() -> None:
    assert (
        _launch("tests.distributed.test_sharded_twin_workflow").count("worker verified")
        == 2
    )


def _worker() -> None:
    job = training_workflow()
    context = init_torch_distributed(device="cpu", timeout_seconds=45)
    try:
        with pytest.raises(ValueError, match="differ across ranks"):
            job.train_sharded(
                context, initial={"theta": float(context.rank), "phi": 0.1}
            )
        fit = job.train_sharded(context, initial={"theta": 0.3, "phi": 0.2}, steps=1)
        with pytest.raises(ValueError, match="different observable"):
            fit.bind(job.circuit, fq.Z(1))
        with pytest.raises(ValueError, match="different circuit"):
            fit.bind(fq.Circuit(3), job.observable)
        with pytest.raises(ValueError, match="either fit"):
            job.run(fit=fit, initial={"theta": 0.3, "phi": 0.2})
        if context.rank:
            with pytest.raises(ValueError, match="rank zero"):
                job.run(fit=fit)
        print("worker verified", flush=True)
    finally:
        destroy_torch_distributed()


if __name__ == "__main__":
    _worker()
