"""Sufficient conditions for correcting every set of at most three faults."""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from typing import TYPE_CHECKING

import numpy as np

from flagquantum.qec._surgery.cache.graph_cache import _NativeGraph
from flagquantum.qec._surgery.decoding.stream import _Stream, _Window, _WindowCache
from flagquantum.qec.dem.graph import DecodingGraph

if TYPE_CHECKING:
    import stim

    from flagquantum.qec._surgery._types import _Row
    from flagquantum.qec._surgery.decoding.probe import _Program

_Edge = tuple[int, int]


class _InconclusiveError(Exception):
    """Fall back to the requested ordinary fixed-count budgets."""


def _groups(sizes: list[int], invisible: int) -> list[int]:
    """Count triples by the number of odd edge multiplicities after projection."""
    counts = [[0] * 4 for _ in range(4)]
    for k in range(4):
        counts[k][0] = math.comb(invisible, k)
    for size in sizes:
        for k in range(3, 0, -1):
            for take in range(1, min(k, size) + 1):
                for odd in range(k - take + 1):
                    counts[k][odd + take % 2] += counts[k - take][odd] * math.comb(
                        size, take
                    )
    return counts[3]


def _gap(adj: list[dict[int, int]], left: int, stop: int, right: int) -> int | None:
    """Distance from a committed detector to an unseen physical detector."""
    if right == len(adj):
        return None
    seen = set(range(left, stop))
    queue = deque((u, 0) for u in seen)
    while queue:
        u, d = queue.popleft()
        for v in adj[u]:
            if v >= right:
                return d + 1
            if v >= left and v not in seen:
                seen.add(v)
                queue.append((v, d + 1))
    return None


def _separation(adj: list[dict[int, int]], ports: dict[int, int]) -> int | None:
    """Shortest detector path between different boundary labels plus both ports."""
    best = None
    owner = {u: (label, 0) for u, label in ports.items()}
    queue = deque(ports)
    while queue:
        u = queue.popleft()
        label, d = owner[u]
        for v in adj[u]:
            if v not in owner:
                owner[v] = (label, d + 1)
                queue.append(v)
            elif owner[v][0] != label:
                length = d + owner[v][1] + 3
                best = length if best is None else min(best, length)
    return best


def _project(
    graph: DecodingGraph, model: stim.DetectorErrorModel, total: int
) -> tuple[list[dict[int, int]], list[_Row]]:
    """Each mechanism must equal at most one edge per independent component."""
    n = graph.num_detectors
    if model.num_detectors != n or model.num_observables != graph.num_observables:
        raise _InconclusiveError("graph and model dimensions disagree")
    adj: list[dict[int, int]] = [{} for _ in range(n)]
    labels: dict[_Edge, int] = {}
    for edge in graph.edges:
        u, v = edge.detectors
        if (u, v) in labels or not edge.weight > 0:
            raise _InconclusiveError("parallel or nonpositive graph edges")
        labels[u, v] = mask = sum(1 << bit for bit in edge.observables)
        if v < n:
            adj[u][v] = adj[v][u] = mask

    roots: dict[int, int] = {}
    parity: dict[int, int] = {}
    distances: dict[int, int | None] = {}
    for root in range(n):
        if root in roots:
            continue
        roots[root] = root
        parity[root] = 0
        stack = [root]
        ports = {}
        while stack:
            u = stack.pop()
            if (u, n) in labels:
                ports[u] = parity[u] ^ labels[u, n]
            for v, mask in adj[u].items():
                value = parity[u] ^ mask
                if v not in roots:
                    roots[v] = root
                    parity[v] = value
                    stack.append(v)
                elif parity[v] != value:
                    raise _InconclusiveError("nontrivial internal cycle")
        distance = _separation(adj, ports)
        distances[root] = distance
        if distance is not None and distance <= 6:
            raise _InconclusiveError("logical boundary separation below seven")

    groups: dict[int, Counter[_Edge]] = defaultdict(Counter)
    for op in model:
        if op.type != "error" or not op.args_copy()[0]:
            continue
        projected: dict[int, list[int]] = defaultdict(list)
        mask = 0
        for t in op.targets_copy():
            if t.is_relative_detector_id():
                projected[roots[t.val]].append(t.val)
            elif t.is_logical_observable_id():
                mask ^= 1 << t.val
        for root, nodes in projected.items():
            if len(nodes) > 2:
                raise _InconclusiveError("multiple edges in one component")
            u, v = sorted(nodes) if len(nodes) == 2 else (nodes[0], n)
            if (u, v) not in labels:
                raise _InconclusiveError("missing projected edge")
            mask ^= labels[u, v]
            groups[root][u, v] += 1
        if mask:
            raise _InconclusiveError("unmatched observable parity")

    components = []
    for root, distance in distances.items():
        sizes = list(groups[root].values())
        invisible = total - sum(sizes)
        counts = _groups(sizes, invisible)
        if sum(counts) != math.comb(total, 3):
            raise RuntimeError("incomplete triple partition")
        components.append(
            dict(
                boundary_distance=distance,
                edge_classes=len(sizes),
                invisible=invisible,
                triples_by_odd_edges=counts,
            )
        )
    return adj, components


class _NativeObjective:
    """Probe the native MWPM objective without carrying frame labels."""

    def __init__(
        self, width: int, records: tuple[tuple[int, int, float, tuple[()]], ...]
    ):
        try:
            from importlib import import_module

            _sparse_blossom = import_module("flagquantum.qec.decoders._sparse_blossom")

            self._weighted = _sparse_blossom.decode_batch_with_weights
            create = _sparse_blossom.create
        except (ImportError, AttributeError) as exc:
            raise _InconclusiveError("native weight probes unavailable") from exc
        self._handle = create(width, 1, records)
        self._edges = [(u, None if v == width else v, w) for u, v, w, _ in records]

    def edges(self) -> list[tuple[int, int | None, float]]:
        return self._edges

    def decode(
        self, bits: np.ndarray, *, return_weights: bool
    ) -> tuple[bytes, np.ndarray]:
        if not return_weights:
            raise ValueError("objective probes require weights")
        result, weights = self._weighted(self._handle, bits.tobytes(), False, False)
        return result, np.frombuffer(weights, dtype=np.float64)


class _CostCache(_WindowCache):
    """Build cost probes for the solver selected by the lane certificate."""

    def __init__(self, graph: DecodingGraph, native: bool):
        super().__init__(graph)
        self.native = native

    def _compile(self, left: int, stop: int, right: int) -> _Window:
        if not self.native:
            return super()._compile(left, stop, right)
        # Labels affect frame updates only. Omit them so even a wide
        # overlap fits the native weighted batch interface.
        records = tuple(
            (i - left, j - left, edge.weight, ())
            for (i, j), edge in self._candidates(left, right).items()
        )
        if not records:
            raise _InconclusiveError("empty native window")
        objective = _NativeObjective(right - left, records)
        return _Window(
            right - left, objective.decode, np.empty(0, dtype=np.intp), len(records)
        )


def _costs(compiled: _Window) -> tuple[float, float]:
    """Probe single-edge syndromes using the actual discretized MWPM objective."""
    matcher = getattr(compiled.decode, "__self__", None)
    if matcher is None or not compiled.detectors:
        raise _InconclusiveError("unavailable matching window")
    edges = matcher.edges()
    low, high = math.inf, 0.0
    for start in range(0, len(edges), 256):
        chunk = edges[start : start + 256]
        bits = np.zeros((len(chunk), compiled.detectors), dtype=np.uint8)
        for i, (u, v, _) in enumerate(chunk):
            bits[i, u] = 1
            if v is not None:
                bits[i, v] = 1
        _, cost = compiled.decode(bits, return_weights=True)
        low = min(low, float(cost.min()))
        high = max(high, float(cost.max()))
    # Keep the strict cardinality comparison away from floating point ties.
    if not 0 < low <= high or 3 * high >= 4 * low * (1 - 1e-12):
        raise _InconclusiveError("edge costs do not guarantee cardinality")
    return low, high


def _windows(
    program: _Program,
    graph: DecodingGraph,
    adj: list[dict[int, int]],
    window: int,
    commit: int,
) -> list[_Row]:
    records: list[_Row] = []

    class Trace(_CostCache):
        def get(self, left: int, stop: int, right: int) -> _Window:
            gap = _gap(adj, left, stop, right)
            if gap is not None and gap <= 6:
                raise _InconclusiveError("unseen detectors within six edges of commit")
            compiled = super().get(left, stop, right)
            low, high = _costs(compiled)
            records.append(
                dict(
                    left=left,
                    stop=stop,
                    right=right,
                    gap=gap,
                    min_cost=low,
                    max_cost=high,
                )
            )
            if self.native:
                records[-1]["backend"] = "native"
            # The geometry trace pushes only zero syndromes. It needs no
            # frame updates, and the native probe carries no frame labels.
            return compiled._replace(detectors=0)

    stream = _Stream(
        graph, 1, window, commit, cache=Trace(graph, program.backend == "native")
    )
    for width in program.detector_widths:
        stream.push(np.zeros((1, width), dtype=np.uint8))
    stream.finish()
    if not records or records[-1]["stop"] != len(adj):
        raise _InconclusiveError("incomplete window trace")
    return records


def _certify(
    models: list[tuple[_Program, stim.DetectorErrorModel]],
    total: int,
    window: int,
    commit: int,
) -> _Row:
    """Prove correction per component, without assuming independent fault draws.

    In each window the visible projection of the residual errors is feasible.
    The cost test bounds every minimum correction by the residual edge count
    (at most three). Each component of their symmetric difference touching
    the commit therefore has at most six edges and cannot reach an unseen
    detector. It has trivial logical parity by boundary separation. Replacing
    its errors with correction edges preserves parity and cannot increase the
    count by local optimality. Removing committed edges restores the invariant.
    """
    lanes = []
    try:
        for program, model in models:
            graph = program.graph
            if program.backend == "native" and isinstance(graph, _NativeGraph):
                graph = graph.materialize()
            if program.backend not in ("native", "pymatching") or not isinstance(
                graph, DecodingGraph
            ):
                raise _InconclusiveError("requires a supported matching graph")
            adj, components = _project(graph, model, total)
            lanes.append(
                dict(
                    components=components,
                    windows=_windows(program, graph, adj, window, commit),
                )
            )
    except _InconclusiveError as exc:
        return dict(certified=False, reason=str(exc))
    return dict(certified=True, lanes=lanes, triples=math.comb(total, 3))
