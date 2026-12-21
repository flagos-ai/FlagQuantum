"""Split a guarded polar sweep at the outgoing transfer dependency."""

from __future__ import annotations

from threading import local
from typing import NamedTuple

import torch

from .canonical_chain import _finish_prefix, _Outputs, _prefix_factors, chain_enabled


class _Entry(NamedTuple):
    inputs: list[torch.Tensor]
    prefix: torch.cuda.CUDAGraph
    transfer: torch.Tensor
    solve: torch.cuda.CUDAGraph
    outputs: _Outputs
    # The second graph reads the first graph's allocations on every replay.
    factors: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _Cache(local):
    def __init__(self) -> None:
        self.entries: dict[tuple[torch.device, int, bool], _Entry] = {}
        self.replays = 0


_cache = _Cache()


def early_replays() -> int:
    return _cache.replays


def _capture(sites: list[torch.Tensor], right: bool) -> _Entry:
    stream = torch.cuda.Stream(device=sites[0].device)
    caller = torch.cuda.current_stream(sites[0].device)
    inputs = [t.clone(memory_format=torch.contiguous_format) for t in sites]
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        for t in inputs:
            t.record_stream(stream)
        _finish_prefix(*_prefix_factors(inputs, right=right), right=right, polar=True)
        prefix = torch.cuda.CUDAGraph()
        prefix.capture_begin(capture_error_mode="thread_local")
        try:
            factors = _prefix_factors(inputs, right=right)
            _, upper, ok = factors
            last = upper[-1:].cfloat()
            # Never forward a failed decomposition or a conversion overflow.
            safe = ok & torch.isfinite(torch.view_as_real(last)).all()
            transfer = torch.where(safe, last.mT if right else last, 0)
        finally:
            prefix.capture_end()
        solve = torch.cuda.CUDAGraph()
        solve.capture_begin(capture_error_mode="thread_local")
        try:
            outputs = _finish_prefix(*factors, right=right, polar=True)
        finally:
            solve.capture_end()
    caller.wait_stream(stream)
    return _Entry(inputs, prefix, transfer, solve, outputs, factors)


class _Pending(NamedTuple):
    transfer: torch.Tensor
    entry: _Entry

    def finish(self) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Complete before another prefix can reuse the graph storage."""
        self.entry.solve.replay()
        valid, canonical, _ = self.entry.outputs
        return torch.where(valid, canonical, 0).split(1), valid.clone()


def try_early_transfer(sites: list[torch.Tensor], *, right: bool) -> _Pending | None:
    """Submit the prefix on the default stream for a deferred boundary group."""
    if not 2 <= len(sites) <= 64 or not chain_enabled(sites[0]):
        return None
    device = sites[0].device
    if any(
        t.shape != (1, 32, 2, 32)
        or t.device != device
        or t.dtype != torch.complex64
        or t.requires_grad
        for t in sites
    ):
        return None
    with torch.cuda.device(device):
        if torch.cuda.current_stream() != torch.cuda.default_stream():
            return None
        key = (device, len(sites), right)
        entry = _cache.entries.get(key)
        if entry is None:
            if len(_cache.entries) >= 4:
                return None
            entry = _capture(sites, right)
            _cache.entries[key] = entry
        else:
            for dst, src in zip(entry.inputs, sites, strict=True):
                dst.copy_(src)
        entry.prefix.replay()
        _cache.replays += 1
        return _Pending(entry.transfer.clone(), entry)
