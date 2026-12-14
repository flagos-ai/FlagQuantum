"""Causal, overlapping MWPM decisions on successive Stim detector rounds."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

if TYPE_CHECKING:
    import stim

_Bits = NDArray[np.uint8]


class _Stream:
    """Retain uncommitted rounds and parity changes at future endpoints."""

    def __init__(
        self, graph: DecodingGraph, shots: int, window: int, commit: int
    ) -> None:
        if not 1 <= commit < window:
            raise ValueError("require 1 <= commit < window in rounds")
        self.window, self.commit = window, commit
        self.graph = graph
        self.start = 0
        self.queue: deque[_Bits] = deque()
        self.frame = np.zeros((shots, graph.num_observables), dtype=np.uint8)
        self.edges: list[list[DecodingGraphEdge]] = [
            [] for _ in range(graph.num_detectors)
        ]
        for edge in graph.edges:
            self.edges[edge.detectors[0]].append(edge)
        self.decisions = 0
        self.peak_rounds = 0

    def push(self, events: _Bits) -> None:
        if events.ndim != 2 or len(events) != len(self.frame) or np.any(events > 1):
            raise ValueError("expected one binary detector row per shot")
        if (
            self.start + sum(r.shape[1] for r in self.queue) + events.shape[1]
            > self.graph.num_detectors
        ):
            raise ValueError("too many detectors")
        self.queue.append(events.copy())
        self.peak_rounds = max(self.peak_rounds, len(self.queue))
        # A spectator can go many ticks without extraction. Never decide
        # a band using a virtual boundary for one of its own edges.
        right = self.start + sum(r.shape[1] for r in self.queue)
        while len(self.queue) >= self.window:
            stop = self.start + sum(self.queue[i].shape[1] for i in range(self.commit))
            if any(
                right <= edge.detectors[1] < self.graph.num_detectors
                for i in range(self.start, stop)
                for edge in self.edges[i]
            ):
                break
            self._decide(self.commit)

    def finish(self) -> _Bits:
        if self.start + sum(r.shape[1] for r in self.queue) != self.graph.num_detectors:
            raise ValueError("incomplete detector stream")
        if self.queue:
            self._decide(len(self.queue))
        return self.frame.copy()

    def _decide(self, count: int) -> None:
        from pymatching import Matching

        left = self.start
        bits = np.concatenate(self.queue, axis=1)
        right = left + bits.shape[1]
        for _ in range(count):
            self.start += self.queue.popleft().shape[1]
        if self.start == left:
            return
        # Edges leaving the visible interval compete as parallel boundary
        # edges in the uncommitted overlap only.
        candidates: dict[tuple[int, int], DecodingGraphEdge] = {}
        for i in range(left, right):
            for edge in self.edges[i]:
                j = edge.detectors[1]
                key = (i, min(j, right))
                if key not in candidates or edge.weight < candidates[key].weight:
                    candidates[key] = edge
        matcher = Matching()
        labels = self.graph.num_observables
        endpoints: dict[int, int] = {}
        for (i, j), edge in candidates.items():
            ids = []
            if i < self.start:
                ids = list(edge.observables)
                dest = edge.detectors[1]
                if self.start <= dest < self.graph.num_detectors:
                    ids.append(endpoints.setdefault(dest, labels + len(endpoints)))
            if j == right:
                matcher.add_boundary_edge(
                    i - left, fault_ids=set(ids), weight=edge.weight
                )
            else:
                matcher.add_edge(
                    i - left, j - left, fault_ids=set(ids), weight=edge.weight
                )
        # Isolated trailing detectors can occur on unused reference patches.
        n = matcher.num_detectors
        if bits[:, n:].any():
            raise ValueError("active isolated detector")
        if n:
            matcher.ensure_num_fault_ids(labels + len(endpoints))
            result = matcher.decode_batch(np.ascontiguousarray(bits[:, :n]))
            self.frame ^= result[:, :labels]
            for dest, index in endpoints.items():
                if dest >= right:
                    raise RuntimeError("cannot commit an unseen endpoint")
                bits[:, dest - left] ^= result[:, index]
        self.decisions += 1
        offset = self.start - left
        for row in self.queue:
            row[:] = bits[:, offset : offset + row.shape[1]]
            offset += row.shape[1]


def _online(
    c: stim.Circuit,
    shots: int,
    seed: int,
    window: int,
    commit: int,
    stats: dict[str, int] | None = None,
) -> _Bits:
    """Execute one tick at a time. Only the final score reads logical flips."""
    import stim

    text = stim_circuit_to_dem_text(str(c), decompose_errors=True)
    model = DetectorErrorModel.from_stim_text(
        text, use_decomp_suggestions=True
    ).merge_duplicate_mechanisms()
    graph = DecodingGraph.from_detector_error_model(model)
    stream = _Stream(graph, shots, window, commit)
    sim = stim.FlipSimulator(batch_size=shots, seed=seed)
    flat = c.flattened()

    def advance(tick: stim.Circuit) -> None:
        before = sim.num_detectors
        sim.do(tick)
        if sim.num_detectors > before:
            stream.push(
                np.stack(
                    [
                        sim.get_detector_flips(detector_index=i)
                        for i in range(before, sim.num_detectors)
                    ],
                    axis=1,
                ).astype(np.uint8)
            )

    start = 0
    for i, op in enumerate(flat):
        if op.name == "TICK":
            advance(flat[start : i + 1])
            start = i + 1
    advance(flat[start:])
    if stats is not None:
        stats.update(
            peak_rounds=stream.peak_rounds, commits_before_flush=stream.decisions
        )
    prediction = stream.finish()
    return prediction ^ sim.get_observable_flips().T
