"""Causal, overlapping MWPM decisions on successive Stim detector rounds."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

if TYPE_CHECKING:
    import stim

_Bits = NDArray[np.uint8]


class _Stream:
    """Retain uncommitted rounds and parity changes at future endpoints."""

    def __init__(
        self,
        graph: DecodingGraph,
        shots: int,
        window: int,
        commit: int,
        capacity: int | None = None,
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
        self.peak_columns = 0
        self.buffer = (
            np.empty((shots, capacity), dtype=np.uint8)
            if capacity is not None
            else None
        )

    def push(self, events: _Bits) -> None:
        if events.ndim != 2 or len(events) != len(self.frame) or np.any(events > 1):
            raise ValueError("expected one binary detector row per shot")
        if (
            self.start + sum(r.shape[1] for r in self.queue) + events.shape[1]
            > self.graph.num_detectors
        ):
            raise ValueError("too many detectors")
        offset = sum(r.shape[1] for r in self.queue)
        end = offset + events.shape[1]
        if self.buffer is not None:
            if end > self.buffer.shape[1]:
                raise CapabilityError("syndrome buffer capacity exceeded")
            row = self.buffer[:, offset:end]
            row[:] = events
            self.queue.append(row)
        else:
            self.queue.append(events.copy())
        self.peak_columns = max(self.peak_columns, end)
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
        bits = (
            np.concatenate(self.queue, axis=1)
            if self.buffer is None
            else self.buffer[:, : sum(r.shape[1] for r in self.queue)]
        )
        right = left + bits.shape[1]
        for _ in range(count):
            self.start += self.queue.popleft().shape[1]
        if self.start == left or len(self.frame) == 0:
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
        if self.buffer is None:
            for row in self.queue:
                row[:] = bits[:, offset : offset + row.shape[1]]
                offset += row.shape[1]
        else:
            # Slide in non-overlapping copies without a second window.
            for start in range(offset, bits.shape[1], offset):
                stop = min(start + offset, bits.shape[1])
                bits[:, start - offset : stop - offset] = bits[:, start:stop]
            pos = 0
            for i, row in enumerate(self.queue):
                self.queue[i] = self.buffer[:, pos : pos + row.shape[1]]
                pos += row.shape[1]


def _online(
    c: stim.Circuit,
    shots: int,
    seed: int,
    window: int,
    commit: int,
    stats: dict[str, int] | None = None,
    syndrome_bytes: int | None = None,
) -> _Bits:
    """Execute one tick at a time. Only the final score reads logical flips."""
    import stim

    text = stim_circuit_to_dem_text(str(c), decompose_errors=True)
    model = DetectorErrorModel.from_stim_text(
        text, use_decomp_suggestions=True
    ).merge_duplicate_mechanisms()
    graph = DecodingGraph.from_detector_error_model(model)
    flat = c.flattened()
    # Dry-run the same commit rule using shapes only. A long edge may
    # postpone a decision, so window * maximum round size is insufficient.
    planner = _Stream(graph, 0, window, commit)
    stops = []
    count = 0
    for i, op in enumerate(flat):
        count += op.name == "DETECTOR"
        if op.name == "TICK" or i == len(flat) - 1:
            if count:
                planner.push(np.empty((0, count), dtype=np.uint8))
                count = 0
            stops.append(i + 1)
    planner.finish()
    columns = planner.peak_columns
    batch = (
        shots
        if syndrome_bytes is None
        else min(shots, syndrome_bytes // max(1, columns))
    )
    if batch < 1:
        raise CapabilityError(
            f"syndrome_bytes needs at least {columns} bytes for one trajectory"
        )
    if stats is not None:
        stats.update(
            syndrome_buffer_bytes=columns * batch,
            decoder_batch_shots=batch,
            decoder_batches=(shots + batch - 1) // batch,
            peak_rounds=planner.peak_rounds,
        )
    result = np.empty((shots, graph.num_observables), dtype=np.uint8)
    for index, offset in enumerate(range(0, shots, batch)):
        size = min(batch, shots - offset)
        stream = _Stream(graph, size, window, commit, columns)
        sim = stim.FlipSimulator(batch_size=size, seed=seed + index * (1 << 32))
        start = 0
        for stop in stops:
            before = sim.num_detectors
            sim.do(flat[start:stop])
            start = stop
            if sim.num_detectors > before:
                events = np.stack(
                    [
                        sim.get_detector_flips(detector_index=i)
                        for i in range(before, sim.num_detectors)
                    ],
                    axis=1,
                )
                stream.push(events)
        if stats is not None:
            stats["commits_before_flush"] = stream.decisions
        prediction = stream.finish()
        result[offset : offset + size] = prediction ^ sim.get_observable_flips().T
        del stream, sim
    return result
