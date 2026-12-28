"""Bounded CUDA replay for ordered runs of identity environment transfers."""

from __future__ import annotations

from functools import lru_cache

import torch

from flagquantum.compute.local.pytorch import CUDAGraphReplay, capture_cuda_graph
from flagquantum.simulation.mps.observables import transfer_identity_environment

BLOCK = 32
_STRIDE = 8


def _transfer_prefixes(data: torch.Tensor, from_right: bool) -> torch.Tensor:
    first, *sites = data.unbind()
    environment = first[:, :, 0, :].contiguous()
    outputs = []
    for index, site in enumerate(sites, 1):
        environment = transfer_identity_environment(
            environment, site, from_right=from_right
        )
        if index % _STRIDE == 0:
            outputs.append(environment)
    return torch.stack(outputs)


@lru_cache(maxsize=2)
def _capture(
    device: torch.device,
    dtype: torch.dtype,
    shape: torch.Size,
    from_right: bool,
) -> tuple[torch.Tensor, CUDAGraphReplay] | None:
    # Keep a single graph per direction. Never retain caller storage.
    buffer = torch.zeros((BLOCK + 1, *shape), device=device, dtype=dtype)

    def execute() -> torch.Tensor:
        return _transfer_prefixes(buffer, from_right)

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
        not 0 < len(sites) <= BLOCK
        or len(sites) % _STRIDE != 0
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
    captured = _capture(first.device, first.dtype, first.shape, from_right)
    if captured is None:
        return None
    buffer, graph = captured
    # Keep concatenation four-dimensional, then expose the site axis by view.
    packed = _pack_inputs(environment, sites)
    # Only the selected prefix contributes. Later transfers read the private
    # buffer suffix and cannot modify an earlier environment.
    outputs = graph.replay(upload=(buffer[: len(sites) + 1], packed))
    return outputs[len(sites) // _STRIDE - 1]


def transfer_identity_run(
    environment: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor:
    """Consume a run up to the next saved adjoint, operator or block boundary."""
    # The caller flushes at BLOCK or a saved site. Keep at most seven
    # remaining products eager without capturing another graph.
    count = len(sites) - len(sites) % _STRIDE
    if count:
        chunk = sites if count == len(sites) else sites[:count]
        result = _replay_identity_block(environment, chunk, from_right=from_right)
        if result is not None:
            environment = result
            sites = sites[count:]
    for site in sites:
        environment = transfer_identity_environment(
            environment, site, from_right=from_right
        )
    return environment
