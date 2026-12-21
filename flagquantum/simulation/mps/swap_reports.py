"""Validate a short-bond SWAP sequence with one device-to-host transfer."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .models import MPSTruncationRecord
from .svd_dispatch import _jacobi_launcher

if TYPE_CHECKING:
    from .state import MPSState


def try_swap_run(state: MPSState, route: tuple[int, ...]) -> bool:
    """Stage the ordered splits privately so rejection can replay the whole run."""
    cap = state.config.max_bond
    if cap is None or not route:
        return False
    solve = _jacobi_launcher()
    sites: dict[int, torch.Tensor] = {}
    reports = []
    splits = []
    cycles = 0
    for bond in route:
        left = sites.get(bond, state.tensors[bond])
        right = sites.get(bond + 1, state.tensors[bond + 1])
        rows, cols = 2 * left.shape[1], 2 * right.shape[3]
        if max(rows, cols) > 16 or left.requires_grad or right.requires_grad:
            return False
        full = min(rows, cols)
        cycle = state._cycle_rank and full > 4
        cycles += int(cycle)
        rank = min(4 if cycle else cap, full)
        pair = torch.bmm(left.flatten(1, 2), right.flatten(2))
        swapped = pair.reshape(1, rows // 2, 2, 2, cols // 2).transpose(2, 3)
        result = solve(swapped.reshape(1, rows, cols), rank, device_report="routing")
        if result is None:
            return False
        a, b, report = result
        sites[bond] = a.reshape(1, rows // 2, 2, rank)
        sites[bond + 1] = b.reshape(1, rank, 2, cols // 2)
        reports.append(report)
        splits.append((bond, rank, full, cycle))

    records = []
    for (bond, rank, full, cycle), (valid, gap, tail) in zip(
        splits, torch.cat(reports).tolist(), strict=True
    ):
        if valid != 1 or not math.isfinite(gap) or not math.isfinite(tail) or tail < 0:
            return False
        if rank < full:
            records.append(
                MPSTruncationRecord(
                    bond=bond,
                    kept_rank=rank,
                    original_rank=full,
                    discarded_weight=tail,
                    max_bond=cap,
                    cutoff=state.config.cutoff,
                    source="cycle_rank" if cycle else "two_site",
                )
            )

    for index, tensor in sites.items():
        state.tensors[index] = tensor
    state.orthogonality_center = route[-1] + 1
    state._canonical_center_valid = False
    state.local_swap_count += len(route)
    state.grouped_swap_count += len(route)
    state.eager_two_site_regions += len(route)
    state.cycle_rank_count += cycles
    if records:
        state.svd_gradient_method = "none"
        state.truncation_records.extend(records)
        state.truncation_errors.extend(
            r.discarded_weight for r in records if r.discarded_weight > 0
        )
    return True
