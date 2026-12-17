"""Round-by-round encoded reference probes for the patch instruction VM."""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from concurrent.futures import Future
from functools import cached_property
from importlib import import_module
from threading import Lock
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec import DetectorErrorModel
from flagquantum.qec._surgery.cache import cache_state as metrics
from flagquantum.qec._surgery.cache.graph_cache import _cached_graph, _NativeGraph
from flagquantum.qec._surgery.cache.template_cache import _Prepared, _Template
from flagquantum.qec._surgery.decoding.channel import _channel
from flagquantum.qec._surgery.decoding.stream import _Stream, _WindowCache
from flagquantum.qec.adapters.stim import stim_circuit_to_dem_text
from flagquantum.qec.dem.graph import DecodingGraph, DecodingGraphEdge
from flagquantum.version import __version__

if TYPE_CHECKING:
    import stim

_Bits = NDArray[np.uint8]


def _native_graph(c: stim.Circuit) -> DecodingGraph:
    """Compile internally generated patch channels without a circuit text round trip."""
    from pymatching import Matching

    # This path only sees generated graphlike channels. The public text
    # adapter still validates externally supplied experiments separately.
    try:
        dem = c.detector_error_model(decompose_errors=True)
    except ValueError as exc:
        raise CapabilityError("cannot decompose the encoded probe") from exc
    matching = Matching.from_detector_error_model(dem)
    del dem
    boundary = c.num_detectors
    edges = []
    for i, j, attributes in matching.edges():
        nodes = (i, boundary) if j is None else (min(i, j), max(i, j))
        edges.append(
            DecodingGraphEdge(
                nodes,
                attributes["error_probability"],
                tuple(sorted(attributes["fault_ids"])),
            )
        )
    return DecodingGraph(boundary, c.num_observables, tuple(edges))


def _ticks(c: stim.Circuit) -> tuple[list[stim.Circuit], stim.Circuit]:
    """Reuse complete extraction rounds in Stim loops, retaining the unticked tail."""
    import stim

    rounds = []
    start = 0
    for i, op in enumerate(c):
        if isinstance(op, stim.CircuitRepeatBlock):
            if start != i:
                raise ValueError("expected a round boundary before a syndrome loop")
            body, tail = _ticks(op.body_copy())
            if len(tail):
                raise ValueError("expected a round boundary after a syndrome loop")
            rounds.extend(body * op.repeat_count)
            start = i + 1
        elif op.name == "TICK":
            rounds.append(c[start : i + 1])
            start = i + 1
    return rounds, c[start:]


def _round_text(fragment: stim.Circuit) -> str:
    """Preserve probabilities when Stim's pretty printer rounds a parameter."""
    import stim

    text = str(fragment)
    if stim.Circuit(text) == fragment:
        return text
    lines = []
    for op in fragment:
        line = str(op)
        args = op.gate_args_copy()
        if args:
            head, _, rest = line.partition("(")
            line = (
                head + "(" + ", ".join(map(repr, args)) + ")" + rest.partition(")")[2]
            )
        lines.append(line)
    text = "\n".join(lines)
    if stim.Circuit(text) != fragment:
        raise CapabilityError("cannot serialize Stim rounds losslessly")
    return text


class _Program:
    """Compile one gate channel. Keep fault injection out of the matching graph."""

    @classmethod
    def gate(
        cls, gate: str, distance: int, noise: float, *, backend: str = "pymatching"
    ) -> _Program:
        return cls(
            _channel(gate, distance, noise or 0.001),
            noise,
            native=distance >= 9,
            backend=backend,
        )

    def __init__(
        self,
        c: stim.Circuit,
        noise: float,
        *,
        native: bool = False,
        backend: str = "pymatching",
    ) -> None:
        source = None if native else str(c)
        use_native = source is None or len(source.encode("utf-8")) > 1_048_576

        def build() -> DecodingGraph:
            if use_native or source is None:
                return _native_graph(c)
            text = stim_circuit_to_dem_text(source, decompose_errors=True)
            model = DetectorErrorModel.from_stim_text(
                text, use_decomp_suggestions=True
            ).merge_duplicate_mechanisms()
            return DecodingGraph.from_detector_error_model(model)

        graph, self.graph_key = _cached_graph(
            c, use_native, noise, build, direct=backend in ("native", "fused")
        )
        self.rounds, self.tail = _ticks(c if noise else c.without_noise())
        self._setup(graph, backend)

    def _setup(self, graph: DecodingGraph | _NativeGraph, backend: str) -> None:
        # A compilation owns one circuit, graph and matching backend. Keep
        # its identity in preparation keys without retaining the live VM.
        self.preparation_token = object()
        self.graph = graph
        self.cache = _WindowCache(graph)
        self.idle: deque[Any] | None = None
        self.backend = backend

    @classmethod
    def restore(cls, prepared: _Prepared, backend: str) -> _Program:
        program = cls.__new__(cls)
        program.graph_key = prepared.graph_key
        program.rounds = prepared.fragments[:-1]
        program.tail = prepared.fragments[-1]
        program.round_texts = prepared.texts
        program._setup(prepared.graph, backend)
        return program

    @cached_property
    def round_texts(self) -> tuple[str, ...]:
        # _ticks reuses fragment objects across repetitions of a Stim loop.
        seen: dict[int, str] = {}
        texts = []
        for fragment in [*self.rounds, self.tail]:
            if id(fragment) not in seen:
                seen[id(fragment)] = _round_text(fragment)
            texts.append(seen[id(fragment)])
        return tuple(texts)

    @cached_property
    def detector_widths(self) -> tuple[int, ...]:
        """Match the detector-bearing rounds consumed by both native paths."""
        return tuple(
            f.num_detectors for f in [*self.rounds, self.tail] if f.num_detectors
        )

    @cached_property
    def frame_plan(self) -> Any:
        try:
            _embedded_stim = import_module(
                "flagquantum.simulation.stabilizer._embedded_stim"
            )
            prepare = _embedded_stim.prepare_rounds
        except (ImportError, AttributeError) as exc:
            raise CapabilityError(
                "fused matching requires a build with FQ_BUILD_EMBEDDED_STIM=1"
            ) from exc
        return prepare(self.round_texts)


class _ProgramCache:
    """Bounded process-local VM templates, with one compiler per pending key."""

    def __init__(self, limit: int = 12, budget: int = 131072) -> None:
        self.epoch = 0
        self.evictions = 0
        self.floor = 0.0
        self.weights: dict[tuple[Any, ...], tuple[float, int, float]] = {}
        self.limit = limit
        self.budget = budget
        self.retained = 0
        self.entries: OrderedDict[tuple[Any, ...], tuple[_Program, int]] = OrderedDict()
        self.pending: dict[tuple[Any, ...], Future[_Program]] = {}
        self.lock = Lock()

    def clear(self) -> int:
        with self.lock:
            released = len(self.entries)
            self.entries.clear()
            self.weights.clear()
            self.floor = 0.0
            self.retained = 0
            self.epoch += 1
            return released

    def _retain(
        self, key: tuple[Any, ...], program: _Program, cost: int, elapsed: int
    ) -> None:
        # GreedyDual-Size-Frequency. Inflation ages idle programs as other
        # entries turn over. OrderedDict order breaks equal scores by recency.
        while len(self.entries) >= self.limit or self.retained + cost > self.budget:
            victim = min(self.entries, key=lambda k: self.weights[k][2])
            self.floor = self.weights.pop(victim)[2]
            self.retained -= self.entries.pop(victim)[1]
            self.evictions += 1
        # A millisecond floor damps timer jitter for very cheap reloads.
        weight = max(1_000_000, elapsed) / max(1, cost)
        self.weights[key] = (weight, 1, self.floor + weight)
        self.entries[key] = (program, cost)
        self.retained += cost

    @staticmethod
    def _load(
        schedule: tuple[Any, ...], backend: str | None, build: Callable[[], _Program]
    ) -> _Program:
        if backend is None:
            return build()
        template = _Template.for_job(schedule, backend)
        if template is None:
            return build()
        with metrics.lookup(
            "templates",
            template.path,
            lambda: template.read(backend in ("native", "fused")),
        ) as (prepared, publish):
            if prepared is not None:
                return _Program.restore(prepared, backend)
            program = build()
            if publish and program.graph_key is not None:
                try:
                    template.write(program.graph_key, program.round_texts)
                except (OSError, CapabilityError, ValueError):
                    metrics.record("templates", "write_errors")
            return program

    def get(
        self,
        key: tuple[Any, ...],
        build: Callable[[], _Program],
        *,
        backend: str | None = None,
    ) -> _Program:
        schedule = key
        root = metrics.directory() if backend else None
        token = metrics.generation(root, __version__)
        with self.lock:
            epoch = self.epoch
            if backend:
                key = (epoch, root, token, schedule)
            if key in self.entries:
                metrics.record("memory", "hits")
                weight, frequency, _ = self.weights[key]
                frequency = min(32, frequency + 1)
                self.weights[key] = (weight, frequency, self.floor + weight * frequency)
                self.entries.move_to_end(key)
                return self.entries[key][0]
            future = self.pending.get(key)
            owner = future is None
            metrics.record("memory", "misses" if owner else "waits")
            if future is None:
                future = self.pending[key] = Future()
        if not owner:
            return future.result()
        # Independent keys compile concurrently. Never hold the cache lock
        # across Stim imports, graph generation or waiting on another worker.
        try:
            started = perf_counter_ns()
            program = self._load(schedule, backend, build)
            cost = (
                program.graph.num_edges
                + program.graph.num_detectors
                + len(program.rounds)
            )
            elapsed = perf_counter_ns() - started
            if self.limit and cost <= self.budget:
                if program.backend in ("native", "fused"):
                    program.idle = deque(maxlen=2)
                with self.lock:
                    if epoch == self.epoch:
                        self._retain(key, program, cost, elapsed)
            future.set_result(program)
            return program
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self.lock:
                del self.pending[key]


_programs = _ProgramCache()


class _Probe:
    """Detector decisions use only the observed prefix and the compiled graph."""

    def __init__(
        self,
        program: _Program,
        shots: int,
        seed: int,
        window: int,
        commit: int,
        counts: Counter[str],
    ) -> None:
        import stim

        self.program = program
        self._fused = program.backend == "fused"
        if self._fused:
            plan = program.frame_plan
            _sparse_blossom = import_module("flagquantum.qec.decoders._sparse_blossom")
            _embedded_stim = import_module(
                "flagquantum.simulation.stabilizer._embedded_stim"
            )
            self._cursor = _embedded_stim.start_frame(plan, shots, seed)
            self._step = _sparse_blossom.advance_frame
        else:
            self.sim = stim.FlipSimulator(batch_size=shots, seed=seed)
        cache = program.cache
        self._idle = program.idle
        if self._idle is not None:
            # A deque pop transfers ownership atomically. Busy workers get
            # independent matchers instead of waiting for an idle one.
            try:
                native = self._idle.pop()
            except IndexError:
                native = None
            cache = cache.fork(native)
        self.decoder = _Stream(
            program.graph,
            shots,
            window,
            commit,
            cache=cache,
            backend="native" if self._fused else program.backend,
        )
        if self.decoder.backend == "native":
            self.decoder.prewarm(program.detector_widths)
        self.offset = 0
        self.counts = counts
        self._widths: list[int] = []
        self._pending = 0

    def _flush(self) -> None:
        if not self._widths:
            return
        previous = self.decoder.decisions
        fired = self.decoder.push_stim(self.sim, tuple(self._widths))
        self._pending -= (self.decoder.decisions - previous) * self.decoder.commit
        self.counts["detection_events"] += fired
        self._widths.clear()

    def _push(self, fragment: stim.Circuit) -> None:
        before = self.sim.num_detectors
        self.sim.do(fragment)
        if self.sim.num_detectors > before:
            if self.decoder.backend == "native":
                self._widths.append(self.sim.num_detectors - before)
                self._pending += 1
                if self._pending >= self.decoder.window:
                    self._flush()
                return
            events = np.stack(
                [
                    self.sim.get_detector_flips(detector_index=i)
                    for i in range(before, self.sim.num_detectors)
                ],
                axis=1,
            )
            self.counts["detection_events"] += int(events.sum())
            self.decoder.push(events.astype(np.uint8))

    def _run_frame(
        self, rounds: int, faults: tuple[tuple[int, int, int], ...]
    ) -> bytes:
        stats, fired = self._step(
            self.decoder._stream, self._cursor, self.offset, rounds, faults
        )
        self.counts["detection_events"] += fired
        if faults:
            self.counts["injected_paulis"] += len(faults)
        self.offset += rounds
        return cast(bytes, self.decoder._update(stats))

    def advance(self, rounds: int, faults: dict[int, list[tuple[str, int]]]) -> None:
        import stim

        if self._fused:
            if rounds < 0 or self.offset + rounds > len(self.program.rounds):
                raise ValueError("invalid frame advance")
            if rounds:
                ordered = tuple(
                    (i, ord(axis), q)
                    for i in sorted(faults)
                    if 0 <= i < rounds
                    for axis, q in faults[i]
                )
                self._run_frame(rounds, ordered)
            return
        for i in range(rounds):
            self._push(self.program.rounds[self.offset])
            self.offset += 1
            for pauli, q in faults.get(i, ()):
                self.sim.do(stim.Circuit(f"{pauli}_ERROR(1) {q}"))
                self.counts["injected_paulis"] += 1
        # Keep externally visible prefix decisions synchronous with the VM.
        self._flush()

    def finish(self) -> tuple[_Bits, _Bits]:
        if self.offset != len(self.program.rounds):
            raise ValueError("incomplete syndrome history")
        if self._fused:
            raw = self._run_frame(1, ())
            actual = (
                np.frombuffer(raw, dtype=np.uint8)
                .reshape(self.decoder.shots, self.program.graph.num_observables)
                .copy()
            )
        else:
            self._push(self.program.tail)
            self._flush()
            actual = self.sim.get_observable_flips().T.astype(np.uint8)
        self.counts["commits_before_flush"] += self.decoder.decisions
        predicted = self.decoder.finish()
        self.counts["peak_buffered_rounds"] = max(
            self.counts["peak_buffered_rounds"], self.decoder.peak_rounds
        )
        self.counts["decoded_blocks"] += len(actual)
        self.counts["nonzero_predictions"] += int(predicted.any(axis=1).sum())
        self.counts["residual_blocks"] += int((predicted ^ actual).any(axis=1).sum())
        if self._idle is not None:
            _sparse_blossom = import_module("flagquantum.qec.decoders._sparse_blossom")
            state = self.decoder.cache.local
            _sparse_blossom.clear_corrections(state.native)
            self._idle.append(state.native)
            state.native = None
            self._idle = None
        return actual, predicted
