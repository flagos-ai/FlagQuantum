"""Causal, overlapping MWPM decisions on successive Stim detector rounds."""

from __future__ import annotations

from collections import OrderedDict, deque
from copy import copy
from importlib import import_module
from threading import local
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec._surgery._arrays import _Bits
from flagquantum.qec._surgery.cache.graph_cache import _NativeGraph
from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import ThreadPoolExecutor

    import stim

_Result = TypeVar("_Result", bytes, int)


def _decode_ranges(
    events: _Bits,
    decode: Callable[[_Bits], _Bits],
    pool: ThreadPoolExecutor | None,
    workers: int,
    *,
    minimum: int = 2,
) -> _Bits:
    """Use thread-local native matchers and join predictions in record order."""
    # Single-shot streams take a different component shortcut. Never split
    # a multi-shot batch into singleton ranges, even for an uneven tail.
    parts = min(workers, len(events) // max(2, minimum))
    if pool is None or parts < 2:
        return decode(events)
    return _submit_ranges(events, decode, pool, parts)()


def _submit_ranges(
    events: _Bits,
    decode: Callable[[_Bits], _Bits],
    pool: ThreadPoolExecutor,
    parts: int,
) -> Callable[[], _Bits]:
    """Submit even a single range when the caller has more GPU work."""
    if parts == 1:
        return pool.submit(decode, events).result
    jobs = [
        pool.submit(
            decode, events[i * len(events) // parts : (i + 1) * len(events) // parts]
        )
        for i in range(parts)
    ]
    return lambda: np.concatenate([job.result() for job in jobs])


def _read_individual_rows(end: int, total: int, shots: int) -> bool:
    """Avoid per-detector calls for short tails of modest records."""
    if end - total <= 8 * total:
        return False
    return end > 4096 or end * ((shots + 7) // 8) > 65536


class _Window(NamedTuple):
    detectors: int
    decode: Any
    destinations: NDArray[np.intp]
    edges: int


class _Local(local):
    def __init__(self) -> None:
        self.windows: OrderedDict[tuple[int, int, int], _Window] = OrderedDict()
        self.native: Any = None
        self.edges = 0
        self.hits = 0
        self.builds = 0


class _WindowCache:
    """Share immutable topology. Each worker owns bounded, mutable matchers."""

    def __init__(
        self, graph: DecodingGraph | _NativeGraph, edge_budget: int = 32768
    ) -> None:
        self.graph = graph
        self.local = _Local()
        self.edge_budget = edge_budget
        self.edges: list[list[DecodingGraphEdge]] = []
        if isinstance(graph, _NativeGraph):
            self.reach = np.empty(0, dtype=np.intp)
            return
        self.edges = [[] for _ in range(graph.num_detectors)]
        reach = np.full(graph.num_detectors, -1, dtype=np.intp)
        for edge in graph.edges:
            i, j = edge.detectors
            self.edges[i].append(edge)
            if j < graph.num_detectors:
                reach[i] = max(int(reach[i]), j)
        self.reach = reach

    def fork(self, native: Any) -> _WindowCache:
        """Share topology but give one probe its own native handle and counters."""
        cache = copy(self)
        cache.local = _Local()
        cache.local.native = native
        return cache

    def get(self, left: int, stop: int, right: int) -> _Window:
        key = (left, stop, right)
        state = self.local
        windows = state.windows
        if key in windows:
            state.hits += 1
            windows.move_to_end(key)
            return windows[key]
        entry = self._compile(*key)
        state.builds += 1
        if self.edge_budget and entry.edges <= self.edge_budget:
            while windows and (
                len(windows) >= 64 or state.edges + entry.edges > self.edge_budget
            ):
                state.edges -= windows.popitem(last=False)[1].edges
            windows[key] = entry
            state.edges += entry.edges
        return entry

    def _candidates(
        self, left: int, right: int
    ) -> dict[tuple[int, int], DecodingGraphEdge]:
        # Edges leaving the visible interval compete as parallel boundary
        # edges in the uncommitted overlap only.
        candidates: dict[tuple[int, int], DecodingGraphEdge] = {}
        for i in range(left, right):
            for edge in self.edges[i]:
                j = edge.detectors[1]
                key = (i, min(j, right))
                if key not in candidates or edge.weight < candidates[key].weight:
                    candidates[key] = edge
        return candidates

    def _compile(self, left: int, stop: int, right: int) -> _Window:
        candidates = self._candidates(left, right)
        records = []
        labels = self.graph.num_observables
        endpoints: dict[int, int] = {}
        for (i, j), edge in candidates.items():
            ids = []
            if i < stop:
                ids = list(edge.observables)
                dest = edge.detectors[1]
                if stop <= dest < self.graph.num_detectors:
                    ids.append(endpoints.setdefault(dest, labels + len(endpoints)))
            records.append((i - left, j - left, edge.weight, tuple(ids)))
        output = labels + len(endpoints)
        width = right - left
        from pymatching import Matching

        matcher = Matching()
        for u, v, weight, faults in records:
            if v == width:
                matcher.add_boundary_edge(u, fault_ids=set(faults), weight=weight)
            else:
                matcher.add_edge(u, v, fault_ids=set(faults), weight=weight)
        n = matcher.num_detectors
        if n:
            matcher.ensure_num_fault_ids(output)
        decode = matcher.decode_batch
        destinations = np.fromiter((i - left for i in endpoints), dtype=np.intp)
        if len(destinations) and destinations.max() >= width:
            raise RuntimeError("cannot commit an unseen endpoint")
        return _Window(n, decode, destinations, len(records))


class _Stream:
    """Retain uncommitted rounds and parity changes at future endpoints."""

    def __init__(
        self,
        graph: DecodingGraph | _NativeGraph,
        shots: int,
        window: int,
        commit: int,
        capacity: int | None = None,
        *,
        cache: _WindowCache | None = None,
        backend: str = "pymatching",
    ) -> None:
        if not 1 <= commit < window:
            raise ValueError("require 1 <= commit < window in rounds")
        self.window, self.commit = window, commit
        self.graph = graph
        self.start = 0
        if backend not in ("pymatching", "native"):
            raise ValueError("unknown matching backend")
        if isinstance(graph, _NativeGraph) and backend != "native":
            raise ValueError("binary topology requires native matching")
        self.backend = backend
        self.cache = cache if cache is not None else _WindowCache(graph)
        if self.cache.graph is not graph:
            raise ValueError("window cache belongs to another graph")
        self.decisions = 0
        self.peak_rounds = 0
        self.peak_columns = 0
        self.shots = shots
        if backend == "native":
            try:
                ext = import_module("flagquantum.qec.decoders._sparse_blossom")

                self._advance = ext.advance_stream
                self._packet = ext.push_packet
                self._record = ext.push_record
                self._sparse = ext.push_sparse
                self._stats = ext.stream_stats
                self._prewarm = ext.prewarm_stream
                self._component_stats = ext.component_stats
            except (ImportError, AttributeError) as exc:
                raise CapabilityError(
                    "rebuild the bundled Sparse Blossom extension for native streaming"
                ) from exc
            state = self.cache.local
            if state.native is None:
                state.native = ext.create_graph(
                    graph.num_detectors,
                    graph.num_observables,
                    (
                        graph.topology
                        if isinstance(graph, _NativeGraph)
                        else tuple(
                            (*e.detectors, e.weight, tuple(e.observables))
                            for e in graph.edges
                        )
                    ),
                    self.cache.edge_budget,
                )
            self._stream = ext.create_stream(
                state.native,
                shots,
                window,
                commit,
                -1 if capacity is None else capacity,
            )
            return
        self.queue: deque[_Bits] = deque()
        self.frame = np.zeros((shots, graph.num_observables), dtype=np.uint8)
        self.buffer = (
            np.empty((shots, capacity), dtype=np.uint8)
            if capacity is not None
            else None
        )

    def _update(self, result: tuple[int, int, int, int, int, int, _Result]) -> _Result:
        (
            self.start,
            self.decisions,
            self.peak_rounds,
            self.peak_columns,
            hits,
            builds,
            output,
        ) = result
        state = self.cache.local
        state.hits += hits
        state.builds += builds
        return output

    def push_stim(self, sim: stim.FlipSimulator, widths: tuple[int, ...]) -> int:
        """Consume the newly observed suffix and return its raw event count."""
        if self.backend != "native":
            raise CapabilityError("Stim record input requires native matching")
        if sim.batch_size != self.shots:
            raise ValueError("Stim batch size does not match the decoder")
        end = sim.num_detectors
        total = sum(widths)
        before = end - total
        if before < 0 or total < 0:
            raise ValueError("invalid detector record width")
        # Stim exports a complete prefix or a single row. Limit repeated
        # history reads for long probes. Keep the new arrays private until
        # native decoding returns, including while the GIL is released.
        if _read_individual_rows(end, total, self.shots):
            record = tuple(
                sim.get_detector_flips(detector_index=i, bit_packed=True)
                for i in range(before, end)
            )
        elif self.shots == 1:
            record = sim.get_detector_flips(instance_index=0, bit_packed=True)
        else:
            record = sim.get_detector_flips(bit_packed=True)
        try:
            return cast(
                int,
                self._update(self._record(self._stream, record, widths, end)),
            )
        except BufferError as exc:
            raise CapabilityError(str(exc)) from exc

    def push_sparse(self, events: NDArray[np.int64], width: int) -> None:
        """Push one round of sorted unique (shot, local detector) coordinates."""
        if self.backend != "native":
            raise CapabilityError("sparse events require native matching")
        if events.ndim != 2 or events.shape[1] != 2 or events.dtype != np.int64:
            raise ValueError("expected an int64 array of (shot, detector) pairs")
        try:
            self._update(self._sparse(self._stream, events.tobytes(), width))
        except BufferError as exc:
            raise CapabilityError(str(exc)) from exc

    def prewarm(self, widths: tuple[int, ...]) -> tuple[int, int]:
        """Prepare a native stream from its complete schedule. Return hits and builds."""
        if self.backend != "native":
            raise CapabilityError("window prewarming requires native matching")
        hits, builds = self._prewarm(self._stream, widths)
        self.cache.local.hits += hits
        self.cache.local.builds += builds
        return hits, builds

    def matching_stats(self) -> dict[str, int]:
        """Count shot windows requiring any solve, fully reused windows and empty windows."""
        if self.backend != "native":
            raise CapabilityError("matching counters require native matching")
        solves, reused, empty = self._stats(self._stream)
        return dict(solves=solves, reused=reused, empty=empty)

    def component_stats(self) -> dict[str, int]:
        """Count Blossom calls, cache hits, partially reused windows and direct pairs."""
        if self.backend != "native":
            raise CapabilityError("component counters require native matching")
        solves, hits, partial, pairs = self._component_stats(self._stream)
        return dict(
            component_solves=solves,
            component_hits=hits,
            partial_windows=partial,
            direct_pairs=pairs,
        )

    def push_packed(
        self, data: bytes, widths: tuple[int, ...], *, by_detector: bool = False
    ) -> None:
        """Push consecutive rounds, little-endian within each byte.

        Default rows are shots with detectors concatenated across rounds.
        Stim's detector-major layout instead packs shots within each detector.
        Only the last byte of each row may contain zero padding.
        """
        if self.backend != "native":
            raise CapabilityError("packed rounds require native matching")
        try:
            self._update(self._packet(self._stream, data, widths, by_detector))
        except BufferError as exc:
            raise CapabilityError(str(exc)) from exc

    def _commit_visible(self, stop: int, right: int) -> bool:
        """Never use a virtual boundary for an edge touching the commit."""
        return bool(self.cache.reach[self.start : stop].max(initial=-1) < right)

    def decode_packed_record(self, events: _Bits, widths: tuple[int, ...]) -> _Bits:
        """Decode one complete replay record using the same causal cuts as push."""
        total = self.graph.num_detectors
        if (
            sum(widths) != total
            or events.dtype != np.uint8
            or events.shape != (self.shots, (total + 7) // 8)
        ):
            raise ValueError("incomplete detector stream")
        if self.backend == "native":
            # The native packet reader accepts non-byte-aligned rounds
            # and advances exactly the same causal cuts as separate pushes.
            self.push_packed(events.tobytes(), widths)
            return self.finish()
        if any(w % 8 for w in widths):
            dense = np.unpackbits(events, axis=1, count=total, bitorder="little")
            start = 0
            for width in widths:
                self.push(dense[:, start : start + width])
                start += width
            return self.finish()

        # The record may alias a caller's packed mechanism table. Correct
        # future endpoint bits in a private copy, without shifting overlap.
        data = events.copy()
        first = right = 0
        for rounds, width in enumerate(widths, 1):
            right += width
            while rounds - first >= self.window:
                stop = self.start + sum(widths[first : first + self.commit])
                if not self._commit_visible(stop, right):
                    break
                self._packed_decision(data, stop, right)
                first += self.commit
        if self.start < right:
            self._packed_decision(data, right, right)
        return self.frame.copy()

    def _packed_decision(self, data: _Bits, stop: int, right: int) -> None:
        left = self.start
        self.start = stop
        self.decisions += 1
        compiled = self.cache.get(left, stop, right)
        n = compiled.detectors
        bits = data[:, left // 8 : right // 8]
        size = (n + 7) // 8
        if bits[:, size:].any() or (n % 8 and (bits[:, size - 1] >> (n % 8)).any()):
            raise ValueError("active isolated detector")
        # The graph has nonnegative weights. A window with no detection
        # events needs no correction, even if later rounds are active.
        active = np.flatnonzero(bits[:, :size].any(axis=1))
        if not len(active):
            return
        result = compiled.decode(bits[active, :size], bit_packed_shots=True)
        labels = self.graph.num_observables
        self.frame[active] ^= result[:, :labels]
        if len(compiled.destinations):
            rows, cols = np.nonzero(result[:, labels:])
            dest = left + compiled.destinations[cols]
            # Multiple committed endpoints may toggle the same byte.
            mask = (1 << (dest % 8)).astype(np.uint8)
            np.bitwise_xor.at(data, (active[rows], dest // 8), mask)

    def push(self, events: _Bits) -> None:
        if self.backend == "native":
            if (
                events.ndim != 2
                or len(events) != self.shots
                or events.dtype not in (np.uint8, np.bool_)
            ):
                raise ValueError("expected one binary detector row per shot")
            try:
                self._update(
                    self._advance(self._stream, events.tobytes(), events.shape[1])
                )
            except BufferError as exc:
                raise CapabilityError(str(exc)) from exc
            return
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
            self.queue.append(events.astype(np.uint8, copy=True))
        self.peak_columns = max(self.peak_columns, end)
        self.peak_rounds = max(self.peak_rounds, len(self.queue))
        # A spectator can go many ticks without extraction. Never decide
        # a band using a virtual boundary for one of its own edges.
        right = self.start + sum(r.shape[1] for r in self.queue)
        while len(self.queue) >= self.window:
            stop = self.start + sum(self.queue[i].shape[1] for i in range(self.commit))
            if not self._commit_visible(stop, right):
                break
            self._decide(self.commit)

    def finish(self) -> _Bits:
        if self.backend == "native":
            raw = self._update(self._advance(self._stream))
            return (
                np.frombuffer(raw, dtype=np.uint8)
                .reshape(self.shots, self.graph.num_observables)
                .copy()
            )
        if self.start + sum(r.shape[1] for r in self.queue) != self.graph.num_detectors:
            raise ValueError("incomplete detector stream")
        if self.queue:
            self._decide(len(self.queue))
        return self.frame.copy()

    def _decide(self, count: int) -> None:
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
        compiled = self.cache.get(left, self.start, right)
        n = compiled.detectors
        labels = self.graph.num_observables
        # Isolated trailing detectors can occur on unused reference patches.
        if bits[:, n:].any():
            raise ValueError("active isolated detector")
        if n:
            result = compiled.decode(np.ascontiguousarray(bits[:, :n]))
            self.frame ^= result[:, :labels]
            if len(compiled.destinations):
                bits[:, compiled.destinations] ^= result[:, labels:]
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
    cache = _WindowCache(graph)
    planner = _Stream(graph, 0, window, commit, cache=cache)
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
        stream = _Stream(graph, size, window, commit, columns, cache=cache)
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
