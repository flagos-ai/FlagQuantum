"""Exercise real Gloo collectives with eager contractions standing in for CUDA."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from flagquantum.runtime.executors.tensor_network import distributed_graph as dg
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.stages import execute_pair_steps

pytestmark = pytest.mark.integration


def _worker(rank: int, url: str) -> None:
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        x = (
            torch.arange(6, dtype=torch.float32)
            .reshape(2, 3)
            .to(torch.complex64)
            .requires_grad_()
        )
        nodes = (
            TensorNetworkNode(x, (0, 1), "x"),
            TensorNetworkNode(x.mH, (1, 2), "adjoint"),
        )
        with pytest.raises(ValueError, match="one slice"):
            dg.capture_distributed_training(
                nodes, (0, 2), sliced_labels=(), local_world_size=2
            )
        with pytest.raises(ValueError, match="output"):
            dg.capture_distributed_training(
                nodes, (0, 2), sliced_labels=(0,), local_world_size=2
            )
        with pytest.raises(ValueError, match="automatic slicing"):
            dg.capture_distributed_training(
                nodes, (0, 2), local_world_size=2, sliced_labels=(1,), reconfigure=True
            )
        with patch.object(dg, "capture_training_pair_steps") as capture:
            graph = dg.capture_distributed_training(nodes, (0, 2), local_world_size=2)
            _, labels, steps = capture.call_args.args
            capture.return_value.run.side_effect = lambda ns: execute_pair_steps(
                ns, labels, steps
            )
            assert [task.task_index for task in graph.tasks] == list(range(rank, 3, 2))
            for _ in range(2):
                actual = graph.run(nodes)
                expected = x @ x.mH
                torch.testing.assert_close(actual, expected)
                seed = torch.full_like(actual, 1 + 2j)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, x, seed)[0],
                    torch.autograd.grad(expected, x, seed)[0],
                )
                with torch.no_grad():
                    x.add_(0.25j)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo required"
)
def test_uneven_slices_and_shared_parameter(tmp_path) -> None:
    mp.spawn(_worker, args=((tmp_path / "group").as_uri(),), nprocs=2, join=True)
