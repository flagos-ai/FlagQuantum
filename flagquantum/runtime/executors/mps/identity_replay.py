"""Bounded CUDA replay for ordered runs of identity environment transfers."""

from __future__ import annotations

import platform
import sys
from functools import lru_cache
from itertools import groupby

import torch

from flagquantum.compute.local.pytorch import CUDAGraphReplay, capture_cuda_graph
from flagquantum.simulation.mps.observables import transfer_identity_environment

BLOCK = 32
_STRIDE = 8
_PACK_RIGHT = sys.platform == "darwin" and platform.machine() == "arm64"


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


def _repeat_environment(
    environment: torch.Tensor, site: torch.Tensor, count: int, from_right: bool
) -> torch.Tensor:
    """Reuse fixed matrix views without reassociating any bond products."""
    batch, left, physical, right = site.shape
    columns = site.reshape(batch, left, physical * right)
    rows = site.reshape(batch, left * physical, right)
    if from_right:
        bra = rows.conj().resolve_conj()
        ket = columns.transpose(1, 2)
        for _ in range(count):
            carried = torch.bmm(bra, environment)
            environment = torch.bmm(carried.reshape_as(columns), ket)
    else:
        adjoint = rows.mH.resolve_conj()
        for _ in range(count):
            carried = torch.bmm(environment, columns)
            environment = torch.bmm(adjoint, carried.reshape_as(rows))
    return environment


def _repeat_cpu(
    environment: torch.Tensor, site: torch.Tensor, count: int, from_right: bool
) -> torch.Tensor:
    """Reuse two private outputs across a run, never overwriting the seed."""
    batch, left, physical, right = site.shape
    # Keep the batched accumulation order at small bonds.
    single = batch == 1 and left >= 8
    product = torch.mm if single else torch.bmm
    leading = () if single else (batch,)
    columns = site.view(*leading, left, physical * right)
    rows = site.view(*leading, left * physical, right)
    current = environment.squeeze(0) if single else environment
    result = site.new_empty(current.shape)
    if from_right:
        # Reuse the preferred operand strides for both matrix products on
        # Apple silicon. Small matrices can select a different reduction.
        if _PACK_RIGHT and 16 <= left <= 128:
            bra = rows.mH.contiguous().mT
            ket = columns.mT.contiguous()
        else:
            bra = rows.conj().resolve_conj()
            ket = columns.mT
        carried = torch.empty_like(rows)
        view = carried.view_as(columns)
        for _ in range(count):
            product(bra, current, out=carried)
            product(view, ket, out=result)
            current = result
    else:
        adjoint = rows.mH.resolve_conj()
        carried = torch.empty_like(columns)
        view = carried.view_as(rows)
        for _ in range(count):
            product(current, columns, out=carried)
            product(adjoint, view, out=result)
            current = result
    return result.unsqueeze(0) if single else result


def _capture(
    device: torch.device,
    dtype: torch.dtype,
    shape: torch.Size,
    from_right: bool,
    repeated: bool,
) -> tuple[torch.Tensor, CUDAGraphReplay] | None:
    buffer = torch.zeros(
        (2 if repeated else BLOCK + 1, *shape), device=device, dtype=dtype
    )

    def execute() -> torch.Tensor:
        if repeated:
            seed = buffer[0, :, :, 0, :].contiguous()
            return _repeat_environment(seed, buffer[1], BLOCK, from_right)
        return _transfer_prefixes(buffer, from_right)

    execute()
    graph = capture_cuda_graph(device, (buffer,), execute, warmed=True)
    return None if graph is None else (buffer, graph)


# Bound the two layouts independently so alternating blocks cannot evict
# each other's graphs. Each repeated block stores just a seed and one site.
_capture_regular = lru_cache(maxsize=2)(_capture)
_capture_repeated = lru_cache(maxsize=2)(_capture)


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
    repeated = len(sites) == BLOCK and all(site is first for site in sites)
    capture = _capture_repeated if repeated else _capture_regular
    captured = capture(first.device, first.dtype, first.shape, from_right, repeated)
    if captured is None:
        return None
    buffer, graph = captured
    # Keep concatenation four-dimensional, then expose the site axis by view.
    if repeated:
        return graph.replay(upload=(buffer, _pack_inputs(environment, [first])))
    packed = _pack_inputs(environment, sites)
    # Only the selected prefix contributes. Later transfers read the private
    # buffer suffix and cannot modify an earlier environment.
    outputs = graph.replay(upload=(buffer[: len(sites) + 1], packed))
    return outputs[len(sites) // _STRIDE - 1]


def _reusable_site(environment: torch.Tensor, site: torch.Tensor) -> bool:
    return (
        site.shape[1] == site.shape[3]
        and site.dtype in (torch.complex64, torch.complex128)
        and site.is_contiguous()
        and not site.requires_grad
        and not environment.requires_grad
        and site.numel() * site.element_size() <= 2 << 20
    )


def _private_outputs_allowed(environment: torch.Tensor, site: torch.Tensor) -> bool:
    return not torch._C._are_functorch_transforms_active() and all(
        type(t) is torch.Tensor
        and torch.autograd.forward_ad.unpack_dual(t).tangent is None  # type: ignore[no-untyped-call]
        for t in (site, environment)
    )


def _batched_cpu_run(
    environment: torch.Tensor, sites: list[torch.Tensor], from_right: bool
) -> torch.Tensor:
    """Prepare the two matrix views once for an ordered block of small sites."""
    batch, left, physical, right = sites[0].shape
    packed = torch.stack(sites)
    columns = packed.view(len(sites), batch, left, physical * right)
    rows = packed.view(len(sites), batch, left * physical, right)
    if from_right:
        for bra, ket in zip(
            rows.conj_physical().unbind(), columns.mT.unbind(), strict=True
        ):
            carried = torch.bmm(bra, environment)
            environment = torch.bmm(carried.view(batch, left, physical * right), ket)
    else:
        for bra, ket in zip(
            rows.conj_physical().mT.unbind(), columns.unbind(), strict=True
        ):
            carried = torch.bmm(environment, ket)
            environment = torch.bmm(bra, carried.view(batch, left * physical, right))
    return environment


def transfer_identity_run(
    environment: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor:
    """Consume a run up to the next saved adjoint, operator or block boundary."""
    if environment.device.type == "cpu" and len(sites) >= _STRIDE:
        first = sites[0]
        if _reusable_site(environment, first) and all(site is first for site in sites):
            if _private_outputs_allowed(environment, first):
                return _repeat_cpu(environment, first, len(sites), from_right)
            return _repeat_environment(environment, first, len(sites), from_right)
        # A batch slice can span several repeated tiles. Skip grouping when
        # neither edge shows reuse, including fully distinct blocks.
        if first.shape[0] > 1 and (first is sites[1] or sites[-1] is sites[-2]):
            for _, group in groupby(sites, id):
                tile = list(group)
                site = tile[0]
                if (
                    len(tile) >= 4
                    and _reusable_site(environment, site)
                    and _private_outputs_allowed(environment, site)
                ):
                    environment = _repeat_cpu(environment, site, len(tile), from_right)
                else:
                    for tensor in tile:
                        environment = transfer_identity_environment(
                            environment, tensor, from_right=from_right
                        )
            return environment
        shape = first.shape
        _, left, physical, right = shape
        # Limit each packed operand to 256 KiB. Keep the original bmm
        # reduction order and strides, including at small bond dimensions.
        if (
            shape[0] > 1
            and left == right <= 16
            and first.dtype in (torch.complex64, torch.complex128)
            and first.numel() * first.element_size() * len(sites) <= 256 * 1024
            and all(
                type(site) is torch.Tensor
                and site.shape == shape
                and site.dtype == first.dtype
                and site.is_contiguous()
                and not site.requires_grad
                for site in sites
            )
        ):
            return _batched_cpu_run(environment, sites, from_right)
        if (
            environment.shape[0] == shape[0] == 1
            and left == right
            and left >= 8
            and all(site.shape == shape for site in sites)
        ):
            # Keep one matrix throughout a uniform run. Small and changing
            # bonds retain the batched kernel and its accumulation order.
            matrix = environment.squeeze(0)
            for site in sites:
                columns = site.reshape(left, physical * right)
                rows = site.reshape(left * physical, right)
                if from_right:
                    carried = rows.conj() @ matrix
                    matrix = carried.reshape_as(columns) @ columns.T
                else:
                    carried = matrix @ columns
                    matrix = rows.mH @ carried.reshape_as(rows)
            return matrix.unsqueeze(0)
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
