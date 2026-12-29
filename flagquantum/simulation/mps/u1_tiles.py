"""Plan two-site Krylov ownership independently of charge factorizations."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import torch

from .u1 import Pair, Window
from .u1_routes import route

if TYPE_CHECKING:
    from .u1_sharded import Mesh

# Keep small windows on their factorization ranks to avoid extra exchanges.
_MIN_ELEMENTS = 2**24


def plan(
    full: Window, owner: dict[int, int], loads: list[int]
) -> tuple[dict[Pair, int], list[int]]:
    """Try physical rows and columns when one charge exceeds a fair share."""
    size = len(loads)
    best = {(q, p, r): owner[q + p] for q, p, r in full.parts}
    if full.size < _MIN_ELEMENTS or max(loads) * size * 4 <= full.size * 5:
        return best, loads
    for axis in (1, 2):
        groups: dict[tuple[int, int], list[Pair]] = defaultdict(list)
        for key in full.parts:
            groups[key[0] + key[1], key[axis]].append(key)
        costs = {
            g: sum(full.parts[k].stop - full.parts[k].start for k in keys)
            for g, keys in groups.items()
        }
        trial = [0] * size
        placement = {}
        for g in sorted(groups, key=lambda g: -costs[g]):
            rank = trial.index(min(trial))
            trial[rank] += costs[g]
            for key in groups[g]:
                placement[key] = rank
        if max(trial) < max(loads):
            loads, best = trial, placement
    return best, loads


def regroup(
    mesh: Mesh,
    full: Window,
    vector: Window,
    local: Window,
    placement: dict[Pair, int],
    owner: dict[int, int],
    x: torch.Tensor,
) -> torch.Tensor:
    """Return only the optimized vector to the charge owners for splitting."""
    shapes = {k: (full.left[k[0]], full.right[sum(k)]) for k in full.parts}
    received = route(
        mesh,
        {k: vector.view(x, k) for k in vector.parts},
        shapes,
        placement,
        {k: {owner[k[0] + k[1]]} for k in full.parts},
        "regroup",
    )
    result = x.new_empty(local.size)
    for k in local.parts:
        local.view(result, k).copy_(received[k])
    return result
