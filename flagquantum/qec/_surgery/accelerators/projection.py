"""Window-aligned detector views for independent CUDA matching components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from flagquantum.qec.dem.graph import DecodingGraph


def _components(graph: DecodingGraph, pending: list[int]) -> NDArray[np.bool_]:
    """Keep entire physical components touching observable 1 or a required node."""
    n = graph.num_detectors
    neighbors: list[list[int]] = [[] for _ in range(n)]
    for edge in graph.edges:
        a, b = edge.detectors
        # The common boundary can absorb independent defects.
        if b < n:
            neighbors[a].append(b)
            neighbors[b].append(a)
        if 1 in edge.observables:
            pending.append(a)
    keep = np.zeros(n, dtype=bool)
    while pending:
        node = pending.pop()
        if not keep[node]:
            keep[node] = True
            pending.extend(neighbors[node])
    return keep


@dataclass(frozen=True)
class _Projection:
    # Original endpoints and cut positions map to different coordinates
    # when the first detector of a round belongs to the other component.
    targets: dict[int, int]
    cuts: dict[int, int]
    sources: NDArray[np.int32]

    @classmethod
    def build(
        cls,
        keep: NDArray[np.bool_],
        widths: tuple[int, ...],
        *,
        align_after: range | None = None,
    ) -> _Projection:
        sources: list[int] = []
        targets: dict[int, int] = {}
        cuts = {0: 0}
        left = 0
        for index, width in enumerate(widths, 1):
            right = left + width
            nodes = (np.flatnonzero(keep[left:right]) + left).tolist()
            if not nodes:
                raise ValueError("empty projected detector round")
            for node in nodes:
                targets[node] = len(sources)
                sources.append(node)
            # Triton reads bytes relative to a window start. Its right
            # edge is masked in bits and need not end on a byte boundary.
            if align_after is None or index in align_after or right == len(keep):
                sources.extend([-1] * (-len(sources) % 8))
            cuts[right] = len(sources)
            left = right
        return cls(targets, cuts, np.asarray(sources, dtype=np.int32))

    def window(self, left: int, stop: int, right: int) -> tuple[int, int, int]:
        return self.cuts[left], self.cuts[stop], self.cuts[right]
