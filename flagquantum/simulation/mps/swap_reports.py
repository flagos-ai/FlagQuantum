"""Validate a short-bond pair sequence with one device-to-host transfer."""

from __future__ import annotations

import math
import os
from threading import local
from typing import TYPE_CHECKING, NamedTuple

import torch

from .controlled import product_swap_rank
from .models import MPSTruncationRecord
from .svd_dispatch import _Jacobi, _double_jacobi_launcher, _jacobi_launcher

if TYPE_CHECKING:
    from .state import MPSState


def try_swap_run(state: MPSState, route: tuple[int, ...]) -> bool:
    """Treat a SWAP as a physical axis exchange without a dense operator."""
    return _try_pair_run(state, route, None)


def try_adjacent_run(
    state: MPSState, route: tuple[int, ...], matrices: list[torch.Tensor]
) -> bool:
    """Apply overlapping adjacent gates in order, preserving each truncation."""
    if len(route) != len(matrices) or state._cycle_rank or state._structural_rank:
        return False
    return _try_pair_run(state, route, matrices)


def _try_pair_run(
    state: MPSState, route: tuple[int, ...], matrices: list[torch.Tensor] | None
) -> bool:
    """Stage the ordered splits privately so rejection can replay the whole run."""
    cap = state.config.max_bond
    if cap is None or not route:
        return False
    roundoff = (
        state.dtype == torch.complex128
        and os.getenv("FQ_TRITON_MPS_JACOBI_DOUBLE") == "roundoff"
    )
    solve = (
        _double_jacobi_launcher()
        if state.dtype == torch.complex128
        else _jacobi_launcher()
    )
    staged = None
    if (
        3 <= len(route) <= 16
        and cap == 8
        and state.bsz == 1
        and state.dtype == torch.complex64
        and state.device.type == "cuda"
        and os.getenv("FQ_MPS_PAIR_GRAPH") == "1"
        and not torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
    ):
        staged = _replay(state, route, matrices, cap, solve)
    if staged is None:
        staged = _stage(state, state.tensors, route, matrices, cap, solve)
    if staged is None:
        return False
    sites, report, splits, untouched, reductions, cycles = staged
    records = []
    for (bond, rank, full, cycle, reduced), (valid, gap, tail) in zip(
        splits, report.tolist(), strict=True
    ):
        if valid != 1 or not math.isfinite(gap) or not math.isfinite(tail) or tail < 0:
            return False
        if rank < full or (roundoff and tail > 0):
            records.append(
                MPSTruncationRecord(
                    bond=bond,
                    kept_rank=rank,
                    original_rank=full,
                    discarded_weight=tail,
                    max_bond=cap,
                    cutoff=state.config.cutoff,
                    source=(
                        "product_rank"
                        if reduced
                        else "cycle_rank" if cycle else "two_site"
                    ),
                )
            )

    for index, tensor in sites.items():
        state.tensors[index] = tensor
    state.orthogonality_center = route[-1] + 1
    state._canonical_center_valid = False
    if matrices is None:
        state.local_swap_count += len(route)
        state.grouped_swap_count += len(route)
    else:
        state.grouped_adjacent_count += len(route)
    state.eager_two_site_regions += len(route)
    state.cycle_rank_count += cycles
    state._untouched = untouched
    state.product_rank_count += reductions
    if records:
        state.svd_gradient_method = "none"
        state.truncation_records.extend(records)
        state.truncation_errors.extend(
            r.discarded_weight for r in records if r.discarded_weight > 0
        )
    return True


class _Stage(NamedTuple):
    sites: dict[int, torch.Tensor]
    report: torch.Tensor
    splits: list[tuple[int, int, int, bool, bool]]
    untouched: set[int] | None
    reductions: int
    cycles: int


def _stage(
    state: MPSState,
    initial: list[torch.Tensor] | dict[int, torch.Tensor],
    route: tuple[int, ...],
    matrices: list[torch.Tensor] | None,
    cap: int,
    solve: _Jacobi,
) -> _Stage | None:
    sites: dict[int, torch.Tensor] = {}
    reports = []
    splits = []
    untouched = state._untouched.copy() if state._untouched else None
    reductions = 0
    cycles = 0
    for index, bond in enumerate(route):
        left = sites.get(bond, initial[bond])
        right = sites.get(bond + 1, initial[bond + 1])
        rows, cols = 2 * left.shape[1], 2 * right.shape[3]
        if max(rows, cols) > 16 or left.requires_grad or right.requires_grad:
            return None
        full = min(rows, cols)
        cycle = state._cycle_rank and full > 4
        cycles += int(cycle)
        rank = min(4 if cycle else cap, full)
        original = rank
        if untouched:
            if matrices is None:
                rank = product_swap_rank(
                    untouched, bond, rows // 2, left.shape[3], cols // 2, rank
                )
                reductions += int(rank < original)
            else:
                untouched.difference_update((bond, bond + 1))
        pair = torch.bmm(left.flatten(1, 2), right.flatten(2))
        if matrices is None:
            theta = pair.reshape(1, rows // 2, 2, 2, cols // 2).transpose(2, 3)
        else:
            theta = torch.einsum(
                "ij,bljr->blir",
                matrices[index],
                pair.reshape(1, rows // 2, 4, cols // 2),
            )
        result = solve(theta.reshape(1, rows, cols), rank, device_report="routing")
        if result is None:
            return None
        a, b, report = result
        sites[bond] = a.reshape(1, rows // 2, 2, rank)
        sites[bond + 1] = b.reshape(1, rank, 2, cols // 2)
        reports.append(report)
        splits.append((bond, rank, full, cycle, rank < original))

    return _Stage(sites, torch.cat(reports), splits, untouched, reductions, cycles)


class _Entry(NamedTuple):
    inputs: tuple[torch.Tensor, ...]
    graph: torch.cuda.CUDAGraph
    staged: _Stage


class _PairCache(local):
    def __init__(self) -> None:
        self.entries: dict[tuple[object, ...], _Entry] = {}


_cache = _PairCache()


def _replay(
    state: MPSState,
    route: tuple[int, ...],
    matrices: list[torch.Tensor] | None,
    cap: int,
    solve: _Jacobi,
) -> _Stage | None:
    """Replay only the device work. Validate every fresh report before commit."""
    from .wide_projection import _capture_graph

    ids = sorted({i for bond in route for i in (bond, bond + 1)})
    sources = tuple(state.tensors[i] for i in ids) + tuple(matrices or ())
    if any(
        x.requires_grad
        or x.device != state.device
        or x.dtype != torch.complex64
        or x.layout != torch.strided
        or max(x.shape) > 8
        for x in sources
    ):
        return None
    with torch.cuda.device(state.device):
        if (
            torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream() != torch.cuda.default_stream()
        ):
            return None
        key = (
            state.device,
            route,
            cap,
            state._cycle_rank,
            frozenset(state._untouched or ()),
            tuple(x.shape for x in sources),
        )
        entry = _cache.entries.get(key)
        if entry is None:
            if len(_cache.entries) >= 64:
                return None
            frozen = tuple(x.contiguous().clone() for x in sources)
            initial = dict(zip(ids, frozen[: len(ids)], strict=True))
            gates = list(frozen[len(ids) :]) if matrices is not None else None

            def compute() -> _Stage | None:
                return _stage(state, initial, route, gates, cap, solve)

            graph, staged = _capture_graph(frozen, compute)
            if staged is None:
                return None
            entry = _Entry(frozen, graph, staged)
            _cache.entries[key] = entry
        else:
            for dest, src in zip(entry.inputs, sources, strict=True):
                dest.copy_(src)
        entry.graph.replay()
        # Both the output buffers and the untouched set can be mutated later.
        result = entry.staged
        return result._replace(
            sites={i: x.clone() for i, x in result.sites.items()},
            untouched=result.untouched.copy() if result.untouched else None,
        )
