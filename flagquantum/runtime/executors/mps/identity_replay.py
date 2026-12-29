"""Bounded CUDA replay for ordered runs of identity environment transfers."""

from __future__ import annotations

import platform
import sys
from functools import lru_cache

import torch

from flagquantum.compute.local.pytorch import CUDAGraphReplay, capture_cuda_graph
from flagquantum.simulation.mps.observables import transfer_identity_environment

BLOCK = 32
_STRIDE = 8
_REPEAT_START = BLOCK - 2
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
    environment: torch.Tensor,
    site: torch.Tensor,
    count: int,
    from_right: bool,
    *,
    save_prefixes: bool = False,
) -> torch.Tensor:
    """Reuse fixed matrix views without reassociating any bond products."""
    batch, left, physical, right = site.shape
    columns = site.reshape(batch, left, physical * right)
    rows = site.reshape(batch, left * physical, right)
    outputs: list[torch.Tensor] = []
    if from_right:
        bra = rows.conj().resolve_conj()
        ket = columns.transpose(1, 2)
        for step in range(1, count + 1):
            carried = torch.bmm(bra, environment)
            environment = torch.bmm(carried.reshape_as(columns), ket)
            if save_prefixes and step >= _REPEAT_START:
                outputs.append(environment)
    else:
        adjoint = rows.mH.resolve_conj()
        for step in range(1, count + 1):
            carried = torch.bmm(environment, columns)
            environment = torch.bmm(adjoint, carried.reshape_as(rows))
            if save_prefixes and step >= _REPEAT_START:
                outputs.append(environment)
    return torch.stack(outputs) if outputs else environment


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
            return _repeat_environment(
                seed, buffer[1], BLOCK, from_right, save_prefixes=True
            )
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
    repeated = len(sites) >= _REPEAT_START and all(site is first for site in sites)
    if not repeated and len(sites) % _STRIDE:
        return None
    capture = _capture_repeated if repeated else _capture_regular
    captured = capture(first.device, first.dtype, first.shape, from_right, repeated)
    if captured is None:
        return None
    buffer, graph = captured
    # Keep concatenation four-dimensional, then expose the site axis by view.
    if repeated:
        outputs = graph.replay(upload=(buffer, _pack_inputs(environment, [first])))
        return outputs[len(sites) - _REPEAT_START]
    packed = _pack_inputs(environment, sites)
    # Only the selected prefix contributes. Later transfers read the private
    # buffer suffix and cannot modify an earlier environment.
    outputs = graph.replay(upload=(buffer[: len(sites) + 1], packed))
    return outputs[len(sites) // _STRIDE - 1]


def transfer_identity_run(
    environment: torch.Tensor, sites: list[torch.Tensor], *, from_right: bool
) -> torch.Tensor:
    """Consume a run up to the next saved adjoint, operator or block boundary."""
    if environment.device.type == "cpu" and len(sites) >= _STRIDE:
        first = sites[0]
        if (
            first.shape[1] == first.shape[3]
            and first.dtype in (torch.complex64, torch.complex128)
            and first.is_contiguous()
            and not first.requires_grad
            and not environment.requires_grad
            and first.numel() * first.element_size() <= 2 << 20
            and all(site is first for site in sites)
        ):
            if not torch._C._are_functorch_transforms_active() and all(
                type(t) is torch.Tensor
                and torch.autograd.forward_ad.unpack_dual(t).tangent is None  # type: ignore[no-untyped-call]
                for t in (first, environment)
            ):
                return _repeat_cpu(environment, first, len(sites), from_right)
            return _repeat_environment(environment, first, len(sites), from_right)
        shape = first.shape
        _, left, physical, right = shape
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
    # One or two saved sites can end a repeated block just short of
    # its full width. Read that prefix from the same captured execution.
    if (
        environment.is_cuda
        and _REPEAT_START <= len(sites) < BLOCK
        and all(site is sites[0] for site in sites)
    ):
        count = len(sites)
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
