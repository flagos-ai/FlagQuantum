"""Replay one static DQME integration interval on the chosen CUDA device."""

from __future__ import annotations

from collections.abc import Callable

import torch

from flagquantum.errors import CapabilityError

Step = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def capture_interval(
    step: Step, state: torch.Tensor, duration: torch.Tensor
) -> tuple[Step, torch.Tensor]:
    """Stage device-resident input and variable interval length for graph replay."""
    from flagquantum.compute.local.pytorch import (
        capture_cuda_graph,
        cuda_create_stream,
        cuda_current_stream,
        cuda_graph_device,
        cuda_warmup_stream,
    )

    device = state.device
    with cuda_graph_device(device, "DQME does not support nested CUDA graph capture"):
        buf = state.clone()
        dt = duration.clone()

        def execute() -> torch.Tensor:
            return step(buf, dt)

        stream = cuda_create_stream(device)
        with cuda_warmup_stream(stream):
            warm = execute()
        stream.synchronize()
        if warm.requires_grad:
            raise CapabilityError(
                "cuda_graph requires inference without live gradients"
            )
        graph = capture_cuda_graph(device, (buf, dt), execute, warmed=True)
        if graph is None:
            raise CapabilityError("CUDA graph capture declined the DQME interval")

    def replay(x: torch.Tensor, interval: torch.Tensor) -> torch.Tensor:
        dt.copy_(interval)
        return graph.replay(upload=(buf, x))

    # The synchronized warm-up used exactly the first state and duration.
    # Hand its allocation back to the caller stream and cache only replay.
    warm.record_stream(cuda_current_stream(device))
    return replay, warm
