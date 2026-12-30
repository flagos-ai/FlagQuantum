"""Bounded search over dependency-ready local factors within one rank cut."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from .schedule import (
    Groups,
    _connectors,
    _path_group,
    factor_frontier,
    path_schedule,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from flagquantum.simulation.statevector.triton.cut import _Frontier

    from .cost import ShardCost


@dataclass
class _Prefix:
    cost: float
    degree: list[int]
    ready: set[int]
    groups: Groups
    pads: Groups
    done: int

    def extend(
        self, graph: _Frontier, group: tuple[int, ...], pads: Groups, cost: float
    ) -> _Prefix:
        degree = self.degree.copy()
        ready = self.ready.copy()
        done = self.done
        for i in group:
            if i >= len(degree):  # Synthetic identities have no dependency edges.
                continue
            ready.remove(i)
            done |= 1 << i
            for j in graph.successors[i]:
                degree[j] -= 1
                if not degree[j]:
                    ready.add(j)
        return _Prefix(cost, degree, ready, self.groups + (group,), pads, done)


def _choices(
    bits: Groups, graph: _Frontier, prefix: _Prefix, local: int
) -> Iterator[tuple[tuple[int, ...], Groups]]:
    pairs = sorted(
        (i for i in prefix.ready if len(bits[i]) == 2),
        key=lambda i: (-graph.height[i], i),
    )
    single = min((i for i in prefix.ready if len(bits[i]) == 1), default=None)
    if not pairs:
        assert single is not None
        yield (single,), prefix.pads
        return

    # Four pairs fill a tile. The fifth can expose a different connector.
    choices = _connectors(bits, graph, prefix.degree, pairs)
    seen = set()
    first: tuple[int, ...] = ()
    for k, pair in enumerate(pairs[:5]):
        if k in (0, 4):
            group = tuple(pairs[:4]) if not k else (pair, *pairs[:3])
            if len(group) < 4 and single is not None:
                group += (single,)
            yield group, prefix.pads
        if not choices:
            continue
        if first:
            # Promoting the same connector leaves its disjoint partner
            # unchanged. A filler can only change the group if it is new.
            options = choices.get(pair)
            if options:
                child = options[0][0][2]
                if child == first[4] or child == first[5]:
                    continue
            elif first[5] < len(bits) or pair in first:
                continue
        order = [pair, *pairs[:k], *pairs[k + 1 :]] if k else pairs
        pads = list(prefix.pads)
        path = _path_group(bits, choices, order, pads, local)
        if path:
            if k == 0:
                first = path
            real = frozenset(i for i in path if i < len(bits))
            if real not in seen:
                seen.add(real)
                yield path, tuple(pads)


# At the modeled memory and link rates, a second wave carrying
# 3/8 to 7/16 of a shard can cover about three half-shard passes.
_OVERLAP_TILES = 3


@lru_cache(maxsize=64)
def local_schedule(
    bits: Groups,
    prior: Groups,
    model: ShardCost,
    missing: frozenset[int],
    *,
    overlap: bool = False,
) -> tuple[Groups, Groups]:
    """Use four dependency frontiers. Break cost ties in favor of overlap."""
    best, pads = path_schedule(bits, prior, model, missing)
    if len(best) < 3 or 9 in missing or model.local_bits < 11:
        return best, pads
    best, pads, can_overlap = _search(bits, best, pads, model, missing)
    if overlap and can_overlap:
        axes = bits + pads
        high = model.local_bits - 1
        if any(high in axes[i] for group in best[:_OVERLAP_TILES] for i in group[:4]):
            best, pads, _ = _search(bits, best, pads, model, missing, independent=True)
    return best, pads


def _search(
    bits: Groups,
    best: Groups,
    pads: Groups,
    model: ShardCost,
    missing: frozenset[int],
    *,
    independent: bool = False,
) -> tuple[Groups, Groups, bool]:
    # Both searches start with identical choices. A retry needs at least
    # one legal first tile, regardless of the eventual cost bound.
    can_overlap = False
    high = model.local_bits - 1
    graph = factor_frontier(bits)
    target = model.schedule(best, bits + pads, missing)
    allow_tie = independent
    unit = model.tile(tuple(range(5, 13)))
    ready = {i for i, d in enumerate(graph.indegree) if not d}
    frontier = [_Prefix(0.0, graph.indegree, ready, (), (), 0)]

    def priority(prefix: _Prefix) -> float:
        # Credit filled pair slots, breaking close ties by remaining depth.
        depth = max(graph.height[i] for i in prefix.ready)
        return prefix.cost / unit - prefix.done.bit_count() / 4 + 0.08 * depth

    for _ in range(len(best)):
        pool: dict[int, _Prefix] = {}
        for prefix in frontier:
            for group, extra in _choices(bits, graph, prefix, model.local_bits):
                axes = bits + extra
                active = tuple(b for i in group[:4] for b in axes[i])
                if len(prefix.groups) < _OVERLAP_TILES:
                    eligible = len(active) >= 2 and high not in active
                    if not prefix.groups and eligible:
                        can_overlap = True
                    if independent and not eligible:
                        continue
                cost = prefix.cost + model.tile(active, bridge=len(group) == 6)
                if cost > target or (cost == target and not allow_tie):
                    continue
                step = prefix.extend(graph, group, extra, cost)
                if not step.ready:
                    # Missing variants incur one startup charge per distinct kind.
                    total = (
                        model.schedule(step.groups, axes, missing) if missing else cost
                    )
                    if total < target or (allow_tie and total == target):
                        allow_tie = False
                        best, pads, target = step.groups, extra, total
                elif step.done not in pool or cost < pool[step.done].cost:
                    pool[step.done] = step
        if not pool:
            break
        frontier = sorted(pool.values(), key=priority)[:4]
    return best, pads, can_overlap
