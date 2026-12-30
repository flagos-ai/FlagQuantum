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


def improve_halo(
    full: Window,
    placement: dict[Pair, int],
    loads: list[int],
    links: dict[Pair, set[Pair]],
) -> int:
    """Move adjacent tiles together without increasing the peak vector size.

    A remote source is sent once per destination rank. Only the moved tiles
    and their predecessors can change that cost.
    """
    peak = max(loads)
    sizes = {k: s.stop - s.start for k, s in full.parts.items()}
    incoming: dict[Pair, set[Pair]] = defaultdict(set)
    for source, targets in links.items():
        for target in targets:
            incoming[target].add(source)

    def cost(keys: set[Pair]) -> int:
        return sum(
            sizes[k] * len({placement[t] for t in links.get(k, ())} - {placement[k]})
            for k in keys
        )

    saved = 0
    residents: list[set[Pair]] = [set() for _ in loads]
    for k, rank in placement.items():
        residents[rank].add(k)
    # Consolidate small tiles first so swaps cannot preempt cheap moves.
    for swaps in (False, True):
        for key in sorted(full.parts, key=lambda k: -sizes[k]):
            old = placement[key]
            affected = incoming[key] | {key}
            best = 0
            winner = old
            swap = None
            neighbors = incoming[key].union(links.get(key, ()))
            for rank in sorted({placement[t] for t in neighbors} - {old}):
                # A full destination may still admit a load-preserving swap.
                options: list[Pair | None] = [None]
                if swaps:
                    options.extend(sorted(residents[rank]))
                for other in options:
                    delta = sizes[key] - (sizes[other] if other is not None else 0)
                    if loads[rank] + delta > peak or loads[old] - delta > peak:
                        continue
                    changed = (
                        affected
                        if other is None
                        else affected | incoming[other] | {other}
                    )
                    before = cost(changed)
                    placement[key] = rank
                    if other is not None:
                        placement[other] = old
                    gain = before - cost(changed)
                    placement[key] = old
                    if other is not None:
                        placement[other] = rank
                    if gain > best:
                        best, winner, swap = gain, rank, other
            if best:
                for tile, src, dst in ((key, old, winner), (swap, winner, old)):
                    if tile is not None:
                        placement[tile] = dst
                        loads[src] -= sizes[tile]
                        loads[dst] += sizes[tile]
                        residents[src].remove(tile)
                        residents[dst].add(tile)
                saved += best
    return saved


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
