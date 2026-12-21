"""Validate a short-bond pair sequence with one device-to-host transfer."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

from .controlled import product_swap_rank
from .models import MPSTruncationRecord
from .svd_dispatch import _double_jacobi_launcher, _jacobi_launcher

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
    sites: dict[int, torch.Tensor] = {}
    reports = []
    splits = []
    untouched = state._untouched.copy() if state._untouched else None
    reductions = 0
    cycles = 0
    for index, bond in enumerate(route):
        left = sites.get(bond, state.tensors[bond])
        right = sites.get(bond + 1, state.tensors[bond + 1])
        rows, cols = 2 * left.shape[1], 2 * right.shape[3]
        if max(rows, cols) > 16 or left.requires_grad or right.requires_grad:
            return False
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
            return False
        a, b, report = result
        sites[bond] = a.reshape(1, rows // 2, 2, rank)
        sites[bond + 1] = b.reshape(1, rank, 2, cols // 2)
        reports.append(report)
        splits.append((bond, rank, full, cycle, rank < original))

    records = []
    for (bond, rank, full, cycle, reduced), (valid, gap, tail) in zip(
        splits, torch.cat(reports).tolist(), strict=True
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
