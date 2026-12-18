"""Place static protocol plans and route patch transfers on a finite tile grid."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

_Cell = tuple[int, int]
_Links = frozenset[tuple[_Cell, _Cell]] | None


def _connected(links: _Links, a: _Cell, b: _Cell) -> bool:
    return links is None or (a, b) in links or (b, a) in links


@dataclass(frozen=True)
class _Grid:
    width: int
    blocked: frozenset[_Cell] = frozenset()
    links: _Links = None

    @property
    def homes(self) -> tuple[_Cell, ...]:
        return tuple((2 * i + 1, 1) for i in range(self.width))

    @property
    def cells(self) -> set[_Cell]:
        return {
            (x, y) for x in range(2 * self.width + 1) for y in range(3)
        } - self.blocked


def _path(
    start: _Cell, end: _Cell, allowed: set[_Cell], links: _Links = None
) -> list[_Cell]:
    """Shortest four-neighbor path, with deterministic tie breaking."""
    if start not in allowed or end not in allowed:
        return []
    queue = deque([start])
    parents = {start: start}
    while queue:
        x, y = cell = queue.popleft()
        if cell == end:
            route = [cell]
            while route[-1] != start:
                route.append(parents[route[-1]])
            return route[::-1]
        for other in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if (
                other in allowed
                and other not in parents
                and _connected(links, cell, other)
            ):
                parents[other] = cell
                queue.append(other)
    return []


def _options(
    grid: _Grid, op: dict[str, Any], busy: set[_Cell]
) -> Iterator[tuple[_Cell | None, list[_Cell], list[_Cell]]]:
    name = op["opcode"]
    data = [grid.homes[w] for w in op["wires"]]
    if busy.intersection(data):
        return
    free = grid.cells - set(grid.homes) - busy
    x, _ = data[0]
    if name not in ("s", "cx", "t"):
        yield None, [], data
        return
    for direction in (1, -1):
        aux = (x, 1 + direction)
        if aux not in free or not _connected(grid.links, data[0], aux):
            continue
        if name == "s":
            yield aux, [], data + [aux]
            continue
        # The canonical ZZ seam is below the control. The XX seam is
        # left of the auxiliary. A half turn gives the second orientation.
        pad = (x - direction, 1 + direction)
        if not _connected(grid.links, aux, pad):
            continue
        start = data[1] if name == "cx" else (0, 1)
        path = _path(start, pad, (free - {aux}) | set(data[1:]), grid.links)
        if path:
            yield aux, path, sorted(set(data + [aux] + path))
