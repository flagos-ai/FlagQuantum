"""Experimental Metal batch matching for short, byte-aligned surgery windows."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.stream import (
    _decode_ranges,
    _Stream,
    _submit_ranges,
    _WindowCache,
)
from flagquantum.qec.dem.graph import DecodingGraph

_INF = (1 << 30) - 1
_MAX = (1 << 24) - 1

# Each pair entry holds distance, two XOR words, and an ambiguity bit.
# An even subset is indexed by dropping its low bit (fixed by parity).
_SHADER = """
#include <metal_stdlib>
using namespace metal;
kernel void match_rows(device int* out, device uchar* data,
                       device const uint4* pairs, device const int* plan,
                       uint shot [[thread_position_in_grid]]) {
    const uint inf = 1073741823u;
    uint labels = plan[1], prediction = 0;
    device uchar* row = data + shot * uint(plan[0]);
    out[shot] = -1;
    for (int w = 0; w < plan[2]; ++w) {
        device const int* cut = plan + 3 + 4*w;
        uint left = cut[0], stop = cut[1], right = cut[2];
        uint size = right - left + 1;
        uint pending[32], used = 0;
        for (uint j = left; j < right; j += 8) {
            uint bits = row[j/8];
            while (bits) {
                if (used == 32) return;
                pending[used++] = j - left + ctz(bits);
                bits &= bits - 1;
            }
        }
        uint2 delta = uint2(0);
        while (used) {
            uint nodes[8], count = 0;
            uint component = pairs[uint(cut[3]) + pending[used-1]*(size+1)].w;
            for (uint p = 0; p < used;) {
                uint id = pending[p];
                if (pairs[uint(cut[3]) + id*(size+1)].w == component) {
                    if (count == 8) return;
                    nodes[count++] = id;
                    pending[p] = pending[--used];
                } else {
                    ++p;
                }
            }
            if (count & 1) nodes[count++] = size - 1;
            uint4 dp[128];
            dp[0] = uint4(0);
            uint limit = 1u << (count - 1);
            for (uint k = 1; k < limit; ++k) {
                uint mask = (k << 1) | (popcount(k) & 1);
                uint i = ctz(mask);
                uint rest = mask & (mask - 1);
                uint4 best = uint4(inf, 0, 0, 1);
                for (uint todo = rest; todo; todo &= todo - 1) {
                    uint j = ctz(todo);
                    uint4 edge = pairs[uint(cut[3]) + nodes[i]*size + nodes[j]];
                    uint4 sub = dp[(rest ^ (1u << j)) >> 1];
                    uint4 trial = uint4(edge.x + sub.x, edge.yz ^ sub.yz, edge.w | sub.w);
                    if (trial.x < best.x) best = trial;
                    else if (trial.x == best.x)
                        best.w |= trial.w | uint(any(trial.yz != best.yz));
                }
                dp[k] = best;
            }
            uint4 answer = dp[limit - 1];
            if (answer.w || answer.x >= inf) return;
            delta ^= answer.yz;
        }
        prediction ^= delta.x & ((1u << labels) - 1);
        for (uint part = 0; part < 2; ++part) {
            uint flips = delta[part];
            if (!part) flips &= ~((1u << labels) - 1);
            while (flips) {
                uint pos = stop + 32*part + ctz(flips) - labels;
                if (pos >= right) return;
                row[pos/8] ^= uchar(1u << (pos%8));
                flips &= flips - 1;
            }
        }
    }
    out[shot] = int(prediction);
}
"""


def _pairs(cache: _WindowCache, left: int, stop: int, right: int) -> NDArray[np.int32]:
    """Compute native integer distances and track conflicting frame updates.

    Positive weights finalize all predecessors before a vertex is settled.
    The common boundary permits any pair to terminate separately. For an
    odd syndrome, include that vertex once more as a matching endpoint.
    A tied shortest path with different labels must be retried on CPU.
    """
    size = right - left + 1
    edges = cache._candidates(left, right)
    weights = [e.weight for e in edges.values()]
    if not weights or not 0 < min(weights) <= max(weights) <= _MAX:
        raise ValueError("expected positive native edge weights")
    scale = 1.0 if all(w.is_integer() for w in weights) else _MAX / max(weights)
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(size)]
    for (a, b), edge in edges.items():
        frac, whole = math.modf(scale * edge.weight)
        weight = int(whole) + int(frac >= 0.5)
        if not weight:
            raise ValueError("zero after quantization")
        mask = 0
        if a < stop:
            for label in edge.observables:
                mask ^= 1 << label
            dest = edge.detectors[1]
            if stop <= dest < cache.graph.num_detectors:
                bit = cache.graph.num_observables + dest - stop
                if dest >= right or bit >= 64:
                    raise ValueError("unsupported carry span")
                mask ^= 1 << bit
        adj[a - left].append((b - left, weight, mask))
        adj[b - left].append((a - left, weight, mask))
    table = np.zeros((size, size, 4), dtype=np.uint32)
    for source in range(size):
        costs = [_INF] * size
        parity = [0] * size
        ambiguous = [False] * size
        costs[source] = 0
        queue = [(0, source)]
        while queue:
            d, u = heapq.heappop(queue)
            if d != costs[u]:
                continue
            for v, weight, mask in adj[u]:
                alt = d + weight
                if alt < costs[v]:
                    costs[v] = alt
                    parity[v] = parity[u] ^ mask
                    ambiguous[v] = ambiguous[u]
                    heapq.heappush(queue, (alt, v))
                elif alt == costs[v] and (
                    ambiguous[u] or parity[v] != parity[u] ^ mask
                ):
                    ambiguous[v] = True
        table[source, :, 0] = costs
        table[source, :, 1:3] = (
            np.asarray(parity, dtype="<u8").view("<u4").reshape(-1, 2)
        )
        table[source, :, 3] = ambiguous
    # Remove the common boundary before finding independent components.
    # Distinct defects never query a diagonal path, so store IDs there.
    seen: set[int] = set()
    for root in range(size - 1):
        if root in seen:
            continue
        stack = [root]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            table[u, u, 3] = root
            stack.extend(v for v, _, _ in adj[u] if v != size - 1 and v not in seen)
    return table.reshape(-1, 4).view(np.int32)


def _tables(
    graph: DecodingGraph, widths: tuple[int, ...], window: int, commit: int
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    if not 1 <= graph.num_observables <= 30 or any(w <= 0 or w % 8 for w in widths):
        raise ValueError("require byte-aligned rounds and 1 to 30 observables")
    if not 1 <= commit < window or sum(widths) != graph.num_detectors:
        raise ValueError("invalid window schedule")
    cache = _WindowCache(graph)
    cuts: list[tuple[int, int, int]] = []
    left = right = first = 0
    for end, width in enumerate(widths, 1):
        right += width
        while end - first >= window:
            stop = left + sum(widths[first : first + commit])
            if cache.reach[left:stop].max() >= right:
                break
            cuts.append((left, stop, right))
            left = stop
            first += commit
    if left < right:
        cuts.append((left, right, right))
    if sum((end - start + 1) ** 2 for start, _, end in cuts) > 4_000_000:
        raise ValueError("pair tables exceed the experimental memory limit")
    plan = [graph.num_detectors // 8, graph.num_observables, len(cuts)]
    tables = []
    offset = 0
    for cut in cuts:
        plan.extend((*cut, offset))
        table = _pairs(cache, *cut)
        offset += len(table)
        tables.append(table)
    return np.concatenate(tables), np.asarray(plan, dtype=np.int32)


class _MetalReplay:
    """Match up to eight defects per component and retry unresolved rows on CPU."""

    def __init__(
        self, graph: DecodingGraph, widths: tuple[int, ...], window: int, commit: int
    ):
        if not torch.backends.mps.is_available() or not hasattr(
            torch.mps, "compile_shader"
        ):
            raise CapabilityError("requires Metal and torch.mps.compile_shader")
        self.records = self.fallback = 0
        self.graph = graph
        self.widths = widths
        self.window = window
        self.commit = commit
        self.cache = _WindowCache(graph)
        self.shader = torch.mps.compile_shader(_SHADER)
        pairs, plan = _tables(graph, widths, window, commit)
        self.pairs = torch.from_numpy(pairs).to("mps")
        self.plan = torch.from_numpy(plan).to("mps")

    def _retry(self, events: NDArray[np.uint8]) -> NDArray[np.uint8]:
        stream = _Stream(
            self.graph,
            len(events),
            self.window,
            self.commit,
            cache=self.cache,
            backend="native",
        )
        return stream.decode_packed_record(events, self.widths)

    def decode(
        self,
        events: NDArray[np.uint8],
        *,
        pool: ThreadPoolExecutor | None = None,
        workers: int = 1,
    ) -> tuple[NDArray[np.uint8], int]:
        """Return ordered predictions and the number of CPU fallback rows."""
        return self.submit(events, pool=pool, workers=workers, defer=False)()

    def submit(
        self,
        events: NDArray[np.uint8],
        *,
        pool: ThreadPoolExecutor | None,
        workers: int,
        defer: bool = True,
    ) -> Callable[[], tuple[NDArray[np.uint8], int]]:
        """Run Metal now and return a join for the native retry ranges."""
        if (
            events.dtype != np.uint8
            or events.ndim != 2
            or events.shape[1] != self.graph.num_detectors // 8
        ):
            raise ValueError("invalid packed detector rows")
        if not len(events):
            return lambda: (
                np.empty((0, self.graph.num_observables), dtype=np.uint8),
                0,
            )
        if events.size > 2**31 - 1:
            raise ValueError("packed batch exceeds Metal indexing limit")
        data = torch.from_numpy(np.ascontiguousarray(events)).to("mps")
        out = torch.empty(len(events), dtype=torch.int32, device="mps")
        self.shader.match_rows(out, data, self.pairs, self.plan)
        raw = out.cpu().numpy()
        missing = raw < 0
        rows = int(missing.sum())
        values = np.unpackbits(
            raw.view(np.uint8).reshape(-1, 4),
            axis=1,
            bitorder="little",
            count=self.graph.num_observables,
        )
        self.records += len(events)
        self.fallback += rows
        if not rows:
            return lambda: (values, 0)
        # Preserve the native multi-shot path for a single unresolved row.
        retry = events[missing]
        if rows == 1 and len(events) > 1:
            retry = np.repeat(retry, 2, axis=0)
        if not defer or pool is None:
            values[missing] = _decode_ranges(
                retry, self._retry, pool, workers, minimum=48
            )[:rows]
            return lambda: (values, rows)
        join = _submit_ranges(
            retry, self._retry, pool, max(1, min(workers, rows // 48))
        )

        def finish() -> tuple[NDArray[np.uint8], int]:
            values[missing] = join()[:rows]
            return values, rows

        return finish
