"""Bounded CUDA replay for ordered runs of identity environment transfers."""

from __future__ import annotations

from functools import lru_cache

import torch

from flagquantum.compute.local.pytorch import CUDAGraphReplay, capture_cuda_graph
from flagquantum.simulation.mps.observables import transfer_identity_environment

BLOCK = 32


def _transfer_block(data: torch.Tensor, from_right: bool) -> torch.Tensor:
    first, *sites = data.unbind()
    environment = first[:, :, 0, :].contiguous()
    for site in sites:
        environment = transfer_identity_environment(
            environment, site, from_right=from_right
        )
    return environment


@lru_cache(maxsize=2)
def _capture(
    device: torch.device, dtype: torch.dtype, shape: torch.Size, from_right: bool
) -> tuple[torch.Tensor, CUDAGraphReplay] | None:
    # Keep the two directions for one uniform region. Never retain caller storage.
    buffer = torch.zeros((BLOCK + 1, *shape), device=device, dtype=dtype)

    def execute() -> torch.Tensor:
        return _transfer_block(buffer, from_right)

    execute()
    graph = capture_cuda_graph(device, (buffer,), execute, warmed=True)
    return None if graph is None else (buffer, graph)


def _replay_identity_block(
    environment: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor | None:
    """Replay a full uniform block, declining unsupported layouts and gradients."""
    if len(sites) != BLOCK or not environment.is_cuda or environment.requires_grad:
        return None
    first = sites[0]
    batch, left, physical, right = first.shape
    if (
        left != right
        or physical != 2
        or environment.shape != (batch, left, right)
        or first.numel() * first.element_size() * BLOCK > 2 << 20
        or first.dtype not in (torch.complex64, torch.complex128)
        or any(
            site.shape != first.shape
            or site.device != environment.device
            or site.dtype != environment.dtype
            or site.requires_grad
            for site in sites
        )
    ):
        return None
    captured = _capture(first.device, first.dtype, first.shape, from_right)
    if captured is None:
        return None
    buffer, graph = captured
    # Pad the incoming matrix to one site so a single upload replaces all inputs.
    packed = torch.stack([environment.unsqueeze(2).expand_as(first), *sites])
    return graph.replay(upload=(buffer, packed))


def transfer_identity_run(
    environment: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor:
    """Consume a run up to the next saved adjoint, operator or block boundary."""
    result = _replay_identity_block(environment, sites, from_right=from_right)
    if result is not None:
        return result
    for site in sites:
        environment = transfer_identity_environment(
            environment, site, from_right=from_right
        )
    return environment
