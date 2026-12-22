"""Checked Cholesky QR for consecutive equal-width sites of an inward sweep."""

from __future__ import annotations

from threading import local
from typing import NamedTuple

import torch

from ..kernels.dispatch import _opt_in_environment_flag
from .canonical_transfer_dispatch import (
    absorb_left_canonical_transfer,
    absorb_right_canonical_transfer,
)


class _Outputs(NamedTuple):
    valid: torch.Tensor
    sites: torch.Tensor
    transfer: torch.Tensor


def _solve_chain(sites: list[torch.Tensor], *, right: bool) -> _Outputs:
    """Propagate small triangular factors first, then solve all isometries together."""
    n = sites[0].shape[1]
    matrices: list[torch.Tensor] = []
    factors: list[torch.Tensor] = []
    statuses: list[torch.Tensor] = []
    eye = torch.eye(n, dtype=torch.complex128, device=sites[0].device)
    for site in sites:
        if factors:
            transfer = factors[-1].to(site.dtype)
            site = (
                absorb_right_canonical_transfer(site, transfer.mT)
                if right
                else absorb_left_canonical_transfer(transfer, site)
            )
        matrix = site.reshape(1, n, 2 * n).mT if right else site.reshape(1, 2 * n, n)
        a = matrix.to(torch.complex128)
        matrices.append(a)
        # A failed step invalidates the whole speculative chain. Keep bad
        # pivots and non-finite values out of subsequent library solves.
        safe = torch.nan_to_num(a, posinf=0.0, neginf=0.0)
        gram = safe.mH @ safe
        r, info = torch.linalg.cholesky_ex(gram, upper=True)
        factors.append(torch.where((info == 0)[:, None, None], r, eye))
        statuses.append(info)

    inputs = torch.cat(matrices)
    upper = torch.cat(factors)
    q = torch.linalg.solve_triangular(
        upper, torch.nan_to_num(inputs, posinf=0.0, neginf=0.0), upper=True, left=False
    )
    defect = (q.mH @ q - eye).abs().amax()
    out = q.to(sites[0].dtype)
    transfers = upper.to(sites[0].dtype)
    # Recheck reconstruction after rounding both factors to storage precision.
    residual = out.to(inputs.dtype) @ transfers.to(inputs.dtype) - inputs
    error = torch.view_as_real(residual).square().sum((1, 2, 3))
    energy = torch.view_as_real(inputs).square().sum((1, 2, 3))
    valid = (
        (torch.cat(statuses) == 0).all()
        & (defect < 1e-9)
        & torch.isfinite(energy).all()
        & (error <= 1e-12 * energy).all()
    )
    canonical = out.mT if right else out
    last = transfers[-1:].clone()
    return _Outputs(valid, canonical.reshape(-1, n, 2, n), last.mT if right else last)


def _prefix_chain(
    sites: list[torch.Tensor], *, right: bool, polar: bool = False
) -> _Outputs:
    """Propagate prefix metrics and factor all of them in one batch."""
    return _finish_prefix(
        *_prefix_factors(sites, right=right), right=right, polar=polar
    )


def _prefix_factors(
    sites: list[torch.Tensor], *, right: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = sites[0].shape[1]
    batch = torch.cat(sites)
    if right:
        batch = batch.transpose(1, 3).contiguous()
    x = batch.cdouble()
    # If R is the previous triangular transfer, the next Gram matrix is
    # A^H (R^H R tensor I) A. Propagating just R^H R removes Cholesky
    # from the sequential dependency between sites. Swap the virtual axes
    # for the right sweep and undo the same row permutation on output.
    metric: list[torch.Tensor] = []
    for site in x.unbind():
        a = site.reshape(2 * n, n)
        weighted = (
            (metric[-1] @ site.reshape(n, 2 * n)).reshape(2 * n, n) if metric else a
        )
        metric.append(a.mH @ weighted)
    grams = torch.stack(metric)
    eye = torch.eye(n, device=x.device, dtype=x.dtype)
    finite = torch.isfinite(torch.view_as_real(grams)).all()
    factors, info = torch.linalg.cholesky_ex(
        torch.where(finite, grams, eye), upper=True
    )
    ok = finite & (info == 0).all()
    upper = torch.where(ok, factors, eye)
    return x, upper, ok


def _finish_prefix(
    x: torch.Tensor, upper: torch.Tensor, ok: torch.Tensor, *, right: bool, polar: bool
) -> _Outputs:
    n = x.shape[1]
    eye = torch.eye(n, device=x.device, dtype=x.dtype)
    inputs = torch.cat(
        (x[:1], (upper[:-1] @ x[1:].reshape(-1, n, 2 * n)).reshape(-1, n, 2, n))
    ).reshape(-1, 2 * n, n)
    q = torch.linalg.solve_triangular(
        upper, torch.nan_to_num(inputs, posinf=0.0, neginf=0.0), upper=True, left=False
    )
    if polar:
        # Two Newton-Schulz steps correct loss of orthogonality in weak
        # directions. Do not perturb the Gram matrix or change the transfer.
        # Both the isometry and rounded reconstruction still have to pass.
        for _ in range(2):
            q = q @ (1.5 * eye - 0.5 * (q.mH @ q))
    defect = (q.mH @ q - eye).abs().amax()
    out = q.cfloat()
    transfers = upper.cfloat()
    # The internal solves use unrounded transfers. Verify the local
    # identities again with the actual storage precision of both factors.
    rounded = torch.cat(
        (
            x[:1],
            (transfers[:-1].cdouble() @ x[1:].reshape(-1, n, 2 * n)).reshape(
                -1, n, 2, n
            ),
        )
    ).reshape(-1, 2 * n, n)
    residual = out.cdouble() @ transfers.cdouble() - rounded
    error = torch.view_as_real(residual).square().sum((1, 2, 3))
    energy = torch.view_as_real(rounded).square().sum((1, 2, 3))
    valid = (
        ok
        & (defect < 1e-9)
        & torch.isfinite(energy).all()
        & (error <= 1e-12 * energy).all()
    )
    canonical = out.reshape(-1, n, 2, n)
    last = transfers[-1:].clone()
    return _Outputs(
        valid,
        canonical.transpose(1, 3) if right else canonical,
        last.mT if right else last,
    )


def fast_sweep_enabled() -> bool:
    return _opt_in_environment_flag("FQ_MPS_FAST_SWEEP") and _opt_in_environment_flag(
        "FQ_MPS_CHAIN_GRAPHS"
    )


def chain_widths() -> tuple[int, ...]:
    """Restrict narrow groups to the opt-in checked prefix sweep."""
    if fast_sweep_enabled() and _opt_in_environment_flag("FQ_MPS_NARROW_SWEEP"):
        return (16, 32, 64)
    return (64,)


def chain_limit(width: int | None = None, *, polar: bool = False) -> int:
    """Allow longer local runs only on the checked prefix path."""
    if not (fast_sweep_enabled() and _opt_in_environment_flag("FQ_MPS_LONG_SWEEP")):
        return 8
    if (
        polar
        and width == 32
        and _opt_in_environment_flag("FQ_MPS_NARROW_SWEEP")
        and _opt_in_environment_flag("FQ_MPS_LONG_POLAR")
    ):
        return 64
    if (
        width == 16
        and _opt_in_environment_flag("FQ_MPS_NARROW_SWEEP")
        and _opt_in_environment_flag("FQ_MPS_EXTENDED_PREFIX")
    ):
        return 64 if _opt_in_environment_flag("FQ_MPS_WIDE_PREFIX") else 24
    return 12


def square_transfer(
    site: torch.Tensor, *, right: bool
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Keep an identity isometry and pass the square unfolding inward."""
    if (
        site.ndim != 4
        or site.shape[0] != 1
        or site.shape[2] != 2
        or site.requires_grad
        or site.dtype != torch.complex64
    ):
        return None
    size = site.shape[1] if right else site.shape[-1]
    if not 2 <= size <= 64 or site.numel() != size * size:
        return None
    # A = I A on the left and A = A I on the right, including rank
    # deficient A. No inversion or change of bond dimension is needed.
    identity = torch.eye(size, device=site.device, dtype=site.dtype)
    transfer = site.reshape(1, size, size).resolve_conj().resolve_neg().contiguous()
    return identity.reshape_as(site), transfer


def _factor_chain(
    sites: list[torch.Tensor], *, right: bool
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
    valid, canonical, transfer = _solve_chain(sites, right=right)
    if not bool(valid):
        return None
    return canonical.split(1), transfer


class _Entry(NamedTuple):
    inputs: list[torch.Tensor]
    graph: torch.cuda.CUDAGraph
    outputs: _Outputs


class _ChainCache(local):
    """Use private storage per host thread, shared only on the default stream."""

    def __init__(self) -> None:
        self.entries: dict[tuple[torch.device, int, int, bool, bool, bool], _Entry] = {}
        self.streams: dict[torch.device, torch.cuda.Stream] = {}
        self.replays = 0


_cache = _ChainCache()


def chain_replays() -> int:
    """Number of graph submissions on this thread, including rejected solves."""
    return _cache.replays


def _capture(sites: list[torch.Tensor], right: bool, fast: bool, polar: bool) -> _Entry:
    device = sites[0].device
    stream = _cache.streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _cache.streams[device] = stream
    caller = torch.cuda.current_stream(device)
    # Normalize strides and resolve any lazy conjugation before capture.
    frozen = [site.clone(memory_format=torch.contiguous_format) for site in sites]
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        for site in frozen:
            site.record_stream(stream)

        # Warm the libraries on this stream without waiting on NCCL peers.
        def solve() -> _Outputs:
            if fast:
                return _prefix_chain(frozen, right=right, polar=polar)
            return _solve_chain(frozen, right=right)

        solve()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            outputs = solve()
        finally:
            graph.capture_end()
    caller.wait_stream(stream)
    return _Entry(frozen, graph, outputs)


def _replay(
    sites: list[torch.Tensor],
    right: bool,
    checks: list[torch.Tensor] | None = None,
    polar: bool = False,
    *,
    local_prefix: bool = False,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
    fast = local_prefix or fast_sweep_enabled()
    key = (sites[0].device, sites[0].shape[1], len(sites), right, fast, polar)
    entry = _cache.entries.get(key)
    if entry is None:
        if len(_cache.entries) >= 8:
            if local_prefix:
                return None  # Use regular QR without growing the graph cache.
            if polar and sites[0].shape[1] == 32 and len(sites) > chain_limit():
                return None  # Retry smaller groups without growing the cache.
            return _factor_chain(sites, right=right)
        entry = _capture(sites, right, fast, polar)
        _cache.entries[key] = entry
    else:
        for dst, src in zip(entry.inputs, sites, strict=True):
            dst.copy_(src)
    entry.graph.replay()
    _cache.replays += 1
    valid, canonical, transfer = entry.outputs
    if checks is not None:
        # All three graph outputs can be overwritten by the next group.
        # Keep a private decision and never propagate a failed factor.
        checks.append(valid.clone())
        return torch.where(valid, canonical, 0).split(1), torch.where(
            valid, transfer, 0
        )
    if not bool(valid):
        return None
    # The next bucket may overwrite both graph outputs immediately.
    return canonical.clone().split(1), transfer.clone()


def chain_enabled(site: torch.Tensor) -> bool:
    if (
        not site.is_cuda
        or site.dtype != torch.complex64
        or torch.is_grad_enabled()
        or torch.is_inference_mode_enabled()
        or not _opt_in_environment_flag("FQ_MPS_SHARD_STREAMS")
        or not _opt_in_environment_flag("FQ_MPS_CHAIN_QR", "1")
    ):
        return False
    with torch.cuda.device(site.device):
        return not torch.cuda.is_current_stream_capturing()


def try_canonical_chain(
    sites: list[torch.Tensor],
    *,
    right: bool,
    checks: list[torch.Tensor] | None = None,
    polar: bool = False,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
    """Return independent factors. With checks, all outputs remain provisional."""
    if (
        len(sites) < 2
        or sites[0].ndim != 4
        or len(sites) > chain_limit(sites[0].shape[1], polar=polar)
        or not chain_enabled(sites[0])
    ):
        return None
    if (width := sites[0].shape[1]) not in chain_widths():
        return None
    if any(
        x.shape != (1, width, 2, width)
        or x.device != sites[0].device
        or x.dtype != torch.complex64
        or x.requires_grad
        for x in sites
    ):
        return None
    if _opt_in_environment_flag("FQ_MPS_CHAIN_GRAPHS"):
        with torch.cuda.device(sites[0].device):
            if torch.cuda.current_stream() == torch.cuda.default_stream():
                return _replay(sites, right, checks, polar)
    return _factor_chain(sites, right=right)
