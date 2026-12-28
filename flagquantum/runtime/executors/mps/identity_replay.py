"""Bounded CUDA replay for ordered runs of identity environment transfers."""

from __future__ import annotations

from functools import lru_cache

import torch

from flagquantum.compute.local.pytorch import CUDAGraphReplay, capture_cuda_graph
from flagquantum.simulation.mps.observables import transfer_identity_environment

BLOCK = 32
_TAIL = 8


def _transfer_block(data: torch.Tensor, from_right: bool) -> torch.Tensor:
    first, *sites = data.unbind()
    environment = first[:, :, 0, :].contiguous()
    for site in sites:
        environment = transfer_identity_environment(
            environment, site, from_right=from_right
        )
    return environment


@lru_cache(maxsize=4)
def _capture(
    device: torch.device,
    dtype: torch.dtype,
    shape: torch.Size,
    from_right: bool,
    count: int,
) -> tuple[torch.Tensor, CUDAGraphReplay] | None:
    # Cache two sizes in both directions. Never retain caller storage.
    buffer = torch.zeros((count + 1, *shape), device=device, dtype=dtype)

    def execute() -> torch.Tensor:
        return _transfer_block(buffer, from_right)

    execute()
    graph = capture_cuda_graph(device, (buffer,), execute, warmed=True)
    return None if graph is None else (buffer, graph)


def _pack_inputs(environment: torch.Tensor, sites: list[torch.Tensor]) -> torch.Tensor:
    first = sites[0]
    seed = environment.unsqueeze(2).expand_as(first).contiguous()
    return torch.cat([seed, *sites], dim=0).view(len(sites) + 1, *first.shape)


def _replay_identity_block(
    environment: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor | None:
    """Replay a full uniform block, declining unsupported layouts and gradients."""
    if (
        len(sites) not in (BLOCK, _TAIL)
        or not environment.is_cuda
        or environment.requires_grad
    ):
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
    captured = _capture(first.device, first.dtype, first.shape, from_right, len(sites))
    if captured is None:
        return None
    buffer, graph = captured
    # Keep concatenation four-dimensional, then expose the site axis by view.
    packed = _pack_inputs(environment, sites)
    return graph.replay(upload=(buffer, packed))


def transfer_identity_run(
    environment: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor:
    """Consume a run up to the next saved adjoint, operator or block boundary."""
    # A requested adjoint or operator can end a run before the full block.
    # Use the same ordered products for the remainder without padding it.
    start = 0
    while len(sites) - start >= _TAIL:
        count = BLOCK if len(sites) - start >= BLOCK else _TAIL
        chunk = sites if count == len(sites) else sites[start : start + count]
        result = _replay_identity_block(environment, chunk, from_right=from_right)
        if result is None:
            break
        environment = result
        start += count
    for site in sites[start:]:
        environment = transfer_identity_environment(
            environment, site, from_right=from_right
        )
    return environment
