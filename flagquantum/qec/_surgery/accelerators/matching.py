"""Shared accelerator matching tables and native CPU retry scheduling."""

from __future__ import annotations

import heapq
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from flagquantum.compute.local.pytorch import cuda_current_stream
from flagquantum.errors import CapabilityError
from flagquantum.qec._surgery.accelerators.projection import _components, _Projection
from flagquantum.qec._surgery.cache.pair_cache import (
    _decision_tables,
    _DeviceTables,
    _pair_tables,
    _TableKey,
)
from flagquantum.qec._surgery.decoding.stream import (
    _decode_ranges,
    _Stream,
    _submit_ranges,
    _WindowCache,
)
from flagquantum.qec.dem.graph import DecodingGraph

if TYPE_CHECKING:
    from flagquantum.qec._surgery.accelerators.triton_decisions import _Decisions

_INF = (1 << 30) - 1
_MAX = (1 << 24) - 1


class _TableLimitError(ValueError):
    """The device representation cannot hold this detector layout."""


def _pairs(
    cache: _WindowCache,
    left: int,
    stop: int,
    right: int,
    view: _Projection | None = None,
) -> NDArray[np.int32]:
    """Compute native integer distances and track conflicting frame updates.

    Positive weights finalize all predecessors before a vertex is settled.
    The common boundary permits any pair to terminate separately. For an
    odd syndrome, include that vertex once more as a matching endpoint.
    A nonzero tag marks ambiguity. Store the XOR between two distinct
    frames directly when it fits in 31 bits. Larger or paired deltas use a negative
    row offset into the same window table. Reserve -1 for overflow.
    """
    start, cut, end = (
        (left, stop, right) if view is None else view.window(left, stop, right)
    )
    size = end - start + 1
    # Quantize against every candidate in the original window. Dropping
    # an unrelated edge before choosing the scale can change ties.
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
        if view is not None and a not in view.targets:
            continue
        mask = 0
        if a < stop:
            for label in edge.observables:
                mask ^= 1 << label
            dest = edge.detectors[1]
            if stop <= dest < cache.graph.num_detectors:
                target = dest if view is None else view.targets[dest]
                bit = cache.graph.num_observables + target - cut
                if dest >= right or bit >= 64:
                    raise _TableLimitError("unsupported carry span")
                mask ^= 1 << bit
        u = (a if view is None else view.targets[a]) - start
        v = (b if view is None else end if b == right else view.targets[b]) - start
        adj[u].append((v, weight, mask))
        adj[v].append((u, weight, mask))
    rows = _path_rows(adj)
    table = rows[: size * size].reshape(size, size, 4)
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
    return rows


_Adjacency = list[list[tuple[int, int, int]]]


def _path_rows(adj: _Adjacency) -> NDArray[np.int32]:
    # Older optional extensions still support native replay without this builder.
    try:
        native = import_module("flagquantum.qec.decoders._sparse_blossom")
    except ImportError:
        return _python_paths(adj)
    if not hasattr(native, "pair_paths"):
        return _python_paths(adj)
    arcs = [
        (u, v, weight, mask) for u, edges in enumerate(adj) for v, weight, mask in edges
    ]
    packed = np.asarray(arcs, dtype=np.uint64).tobytes()
    return np.frombuffer(native.pair_paths(len(adj), packed), dtype=np.int32).reshape(
        -1, 4
    )


def _python_paths(adj: _Adjacency) -> NDArray[np.int32]:
    """Portable reference for quantized paths and their frame differences."""
    size = len(adj)
    table = np.zeros((size, size, 4), dtype=np.uint32)
    wide: dict[tuple[int, int], int] = {}
    for source in range(size):
        costs = [_INF] * size
        parity = [0] * size
        delta = [0] * size
        second = [0] * size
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
                    delta[v] = delta[u]
                    second[v] = second[u]
                    heapq.heappush(queue, (alt, v))
                elif alt == costs[v]:
                    # All predecessors have strictly smaller cost. Union
                    # their frames relative to v's representative.
                    diff = parity[v] ^ parity[u] ^ mask
                    if delta[v] == -1 or delta[u] == -1:
                        delta[v] = -1
                        continue
                    for value in (diff, diff ^ delta[u], diff ^ second[u]):
                        if value and value != delta[v] and value != second[v]:
                            if not delta[v]:
                                delta[v] = value
                            elif not second[v]:
                                second[v] = value
                            else:
                                delta[v] = -1
                                break
        for i, value in enumerate(delta):
            if value >= 1 << 31 or (value != -1 and second[i]):
                index = wide.setdefault((value, second[i]), size * size + len(wide))
                delta[i] = -index
        table[source, :, 0] = costs
        table[source, :, 1:3] = (
            np.asarray(parity, dtype="<u8").view("<u4").reshape(-1, 2)
        )
        table[source, :, 3].view(np.int32)[:] = delta
    rows = table.reshape(-1, 4)
    if wide:
        extra = np.zeros((len(wide), 4), dtype=np.uint32)
        extra[:] = np.asarray(list(wide), dtype="<u8").view("<u4")
        rows = np.concatenate((rows, extra))
    return rows.view(np.int32)


def _triangle(rows: NDArray[np.int32], size: int) -> NDArray[np.int32]:
    """Keep one orientation of each undirected path, including its diagonal."""
    # Reversal preserves both the weight and the set of XOR frames. Use
    # the same orientation for every lookup, including tied paths.
    count = size * (size + 1) // 2
    square = size * size
    packed = np.empty((count + len(rows) - square, 4), dtype=np.int32)
    for end in range(size):
        start = end * (end + 1) // 2
        packed[start : start + end + 1] = rows[end:square:size][: end + 1]
    # Negative tags below -1 address wide frame differences after the
    # dense part, relative to this window. Preserve -1 as overflow.
    tags = packed[:count, 3]
    tags[tags < -1] += square - count
    packed[count:] = rows[square:]
    return packed


def _tables(
    graph: DecodingGraph,
    widths: tuple[int, ...],
    window: int,
    commit: int,
    view: _Projection | None = None,
    *,
    limit: int = 4_000_000,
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
            if np.max(cache.reach[left:stop]) >= right:
                break
            cuts.append((left, stop, right))
            left = stop
            first += commit
    if left < right:
        cuts.append((left, right, right))
    mapped = cuts if view is None else [view.window(*cut) for cut in cuts]
    sizes = [end - start + 1 for start, _, end in mapped]
    required = sum(n * n if view is None else n * (n + 1) // 2 for n in sizes)
    if required > limit or max(sizes) ** 2 > 4_000_000:
        raise _TableLimitError("pair tables exceed the experimental memory limit")
    plan = [mapped[-1][2] // 8, graph.num_observables, len(cuts)]
    tables = []
    offset = 0
    for cut, local in zip(cuts, mapped, strict=True):
        # Complement the offset to distinguish triangular CUDA views
        # from square tables used by the other backends.
        plan.extend((*local, offset if view is None else ~offset))
        table = _pairs(cache, *cut, view)
        if view is not None:
            table = _triangle(table, local[2] - local[0] + 1)
        offset += len(table)
        if offset > limit:
            raise _TableLimitError("pair tables exceed the experimental memory limit")
        tables.append(table)
    rows = tables[0] if len(tables) == 1 else np.concatenate(tables)
    return rows, np.asarray(plan, dtype=np.int32)


def _count_mask(
    graph: DecodingGraph, pairs: NDArray[np.int32], plan: NDArray[np.int32]
) -> NDArray[np.uint8] | None:
    """Keep detector components needed for a single-lane observable 1 count."""
    if graph.num_observables != 2:
        return None
    pending: list[int] = []
    # Never hide an impossible syndrome. A discarded component must
    # have a finite path to the boundary from every visible detector.
    for left, _, right, offset in plan[3:].reshape(-1, 4):
        width = int(right - left)
        boundary = pairs[offset + width : offset + width * (width + 1) : width + 1, 0]
        pending.extend((left + np.flatnonzero(boundary >= _INF)).tolist())

    keep = _components(graph, pending)
    return None if keep.all() else np.packbits(keep, bitorder="little")


_Events = NDArray[np.uint8] | torch.Tensor
_HostTables = Callable[[], tuple[NDArray[np.int32], NDArray[np.int32]]]


class _AcceleratorReplay(ABC):
    """Match bounded components on device and retry unresolved rows on CPU."""

    pairs: torch.Tensor
    patterns: torch.Tensor
    mutates_input = False

    def __init__(
        self,
        graph: DecodingGraph,
        widths: tuple[int, ...],
        window: int,
        commit: int,
        *,
        host_tables: _HostTables | None = None,
        retry_cache: _WindowCache | None = None,
    ):
        self.records = self.fallback = 0
        self.resident = self.resident_retries = 0
        self.device_counted = 0
        self.graph = graph
        self.widths = widths
        self.window = window
        self.commit = commit
        self.cache = retry_cache if retry_cache is not None else _WindowCache(graph)
        self.device = self._prepare()
        key = _TableKey.for_schedule(graph, tuple(widths), window, commit, self.device)
        self._table_key = key
        tables = _pair_tables.get(key, lambda: self._upload(host_tables))
        self._decisions: _Decisions | None = None
        self._views = tables if tables.other is not None else None
        self.count_mask = tables.count_mask
        self.retry_mask = np.frombuffer(tables.retry_mask, dtype=np.uint8)
        self.pairs, self.plan, self.block = tables.pairs, tables.plan, tables.block

    def _upload(self, host_tables: _HostTables | None) -> _DeviceTables:
        try:
            pairs, plan = (
                host_tables()
                if host_tables is not None
                else _tables(self.graph, self.widths, self.window, self.commit)
            )
        except _TableLimitError:
            if self.device.type != "cuda" or self.graph.num_observables != 2:
                raise
            return self._split_tables()
        mask = (
            _count_mask(self.graph, pairs, plan) if self.device.type == "cuda" else None
        )
        # Blocking uploads complete before publishing to other callers.
        return _DeviceTables(
            torch.from_numpy(pairs).to(self.device, non_blocking=False),
            torch.from_numpy(plan).to(self.device, non_blocking=False),
            _block_size(plan),
            None if mask is None else torch.from_numpy(mask).to(self.device),
            b"" if mask is None else mask.tobytes(),
        )

    def _split_tables(self) -> _DeviceTables:
        """Split a wide two-observable lane without changing its native decoder."""
        keep = _components(self.graph, [])
        remaining = 4_000_000
        other = None
        mask = np.packbits(keep, bitorder="little")
        # A commit advances by exactly commit rounds. Long edges may
        # postpone a cut, but cannot introduce another possible start.
        last_start = len(self.widths) - self.window + self.commit
        starts = range(self.commit, last_start + 1, self.commit)
        for selected in (~keep, keep):
            view = _Projection.build(selected, self.widths, align_after=starts)
            pairs, plan = _tables(
                self.graph, self.widths, self.window, self.commit, view, limit=remaining
            )
            remaining -= len(pairs)
            if other is None:
                # Count-only calls skip this view. Never hide defects that
                # cannot reach a boundary, ignoring zero-only padding bits.
                for left, _, right, offset in plan[3:].reshape(-1, 4):
                    width = int(right - left)
                    boundary = int(~offset) + width * (width + 1) // 2
                    costs = pairs[boundary : boundary + width, 0]
                    if np.any((view.sources[left:right] >= 0) & (costs >= _INF)):
                        raise ValueError("unreachable projected detector")
            other = _DeviceTables(
                torch.from_numpy(pairs).to(self.device),
                torch.from_numpy(plan).to(self.device),
                _block_size(plan),
                None if other is None else torch.from_numpy(mask).to(self.device),
                b"" if other is None else mask.tobytes(),
                torch.from_numpy(view.sources).to(self.device),
                other,
            )
        assert other is not None
        return other

    def _match_views(self, data: torch.Tensor, *, count_only: bool) -> torch.Tensor:
        if self._views is None:
            return self._match(data)
        from .triton_match import _launch, _project

        tables = self._views
        assert tables.sources is not None
        raw = self._match(_project(data, tables.sources))
        if count_only:
            return raw
        other = tables.other
        assert other is not None and other.sources is not None
        extra = _launch(
            _project(data, other.sources),
            other.pairs,
            other.plan,
            self.patterns,
            other.block,
        )
        return torch.where((raw < 0) | (extra < 0), -1, raw ^ extra)

    @abstractmethod
    def _prepare(self) -> torch.device:
        raise NotImplementedError

    @abstractmethod
    def _match(self, data: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _retry(
        self, events: NDArray[np.uint8], *, count_only: bool = False
    ) -> NDArray[np.uint8]:
        # Native multi-shot decoding solves detector components separately.
        # Keep the same graph, cuts and edge order for tie breaking. A true
        # singleton can use a joint solve and must retain the full syndrome.
        if count_only and len(events) > 1 and self.retry_mask.size:
            events = events & self.retry_mask
        stream = _Stream(
            self.cache.graph,
            len(events),
            self.window,
            self.commit,
            cache=self.cache,
            backend="native",
        )
        return stream.decode_packed_record(events, self.widths)

    def decode(
        self,
        events: _Events,
        *,
        pool: ThreadPoolExecutor | None = None,
        workers: int = 1,
    ) -> tuple[NDArray[np.uint8], int]:
        """Return ordered predictions and the number of CPU fallback rows."""
        return self.submit(events, pool=pool, workers=workers, defer=False)()

    def submit(
        self,
        events: _Events,
        *,
        pool: ThreadPoolExecutor | None,
        workers: int,
        defer: bool = True,
    ) -> Callable[[], tuple[NDArray[np.uint8], int]]:
        """Run the device kernel now and return a join for the native retry ranges."""
        tensor = isinstance(events, torch.Tensor)
        if (
            events.dtype != (torch.uint8 if tensor else np.uint8)
            or events.ndim != 2
            or events.shape[1] != self.graph.num_detectors // 8
        ):
            raise ValueError("invalid packed detector rows")
        if not len(events):
            return lambda: (
                np.empty((0, self.graph.num_observables), dtype=np.uint8),
                0,
            )
        if len(events) * events.shape[1] > 2**31 - 1:
            raise ValueError("packed batch exceeds device indexing limit")
        if isinstance(events, torch.Tensor) and events.device != self.pairs.device:
            # Different device indices must not share pointers.
            events = events.cpu().numpy()
        if isinstance(events, torch.Tensor):
            # Metal writes carry bits into its input. Preserve the original
            # syndromes for native retries even for contiguous single rows.
            data = (
                events.clone(memory_format=torch.contiguous_format)
                if self.mutates_input
                else events.contiguous()
            )
        else:
            data = torch.from_numpy(np.ascontiguousarray(events)).to(self.pairs.device)
        raw = self._match_views(data, count_only=False).cpu().numpy()
        missing = raw < 0
        rows = int(missing.sum())
        values = np.unpackbits(
            raw.view(np.uint8).reshape(-1, 4),
            axis=1,
            bitorder="little",
            count=self.graph.num_observables,
        )
        if isinstance(events, torch.Tensor):
            self.resident += len(events)
            self.resident_retries += rows
        self.records += len(events)
        self.fallback += rows
        if not rows:
            return lambda: (values, 0)
        if isinstance(events, torch.Tensor):
            indices = torch.from_numpy(np.flatnonzero(missing)).to(events.device)
            source = events.contiguous() if self.mutates_input else data
            retry = torch.index_select(source, 0, indices).cpu().numpy()
        else:
            retry = events[missing]
        join = self._schedule_retry(retry, len(events), pool, workers, defer)

        def finish() -> tuple[NDArray[np.uint8], int]:
            values[missing] = join()[:rows]
            return values, rows

        return finish

    def _schedule_retry(
        self,
        retry: NDArray[np.uint8],
        batch_size: int,
        pool: ThreadPoolExecutor | None,
        workers: int,
        defer: bool,
        *,
        count_only: bool = False,
    ) -> Callable[[], NDArray[np.uint8]]:
        # Preserve native multi-shot semantics for one unresolved row.
        rows = len(retry)
        if rows == 1 and batch_size > 1:
            retry = np.repeat(retry, 2, axis=0)
        decode = (
            partial(self._retry, count_only=True)
            if count_only and self.retry_mask.size
            else self._retry
        )
        if defer and pool is not None:
            return _submit_ranges(retry, decode, pool, max(1, min(workers, rows // 48)))
        values = _decode_ranges(retry, decode, pool, workers, minimum=48)
        return lambda: values

    def _decision_table(self, data: torch.Tensor, *, create: bool) -> _Decisions | None:
        """Attach a warm table immediately, or wait for the first native retry."""
        if self._decisions is None:
            from .triton_decisions import _Decisions

            key = (
                self._table_key,
                self.cache.edge_budget,
                self.retry_mask.tobytes(),
                cuda_current_stream(data.device),
            )
            if create or _decision_tables.contains(key):
                self._decisions = _decision_tables.get(key, lambda: _Decisions(data))
        return self._decisions

    def submit_count(
        self,
        packed: torch.Tensor,
        baseline: int,
        *,
        pool: ThreadPoolExecutor | None,
        workers: int,
        defer: bool,
    ) -> Callable[[], int]:
        """Count final X frame errors for a single directed lane."""
        width = self.graph.num_detectors // 8
        if (
            packed.device != self.pairs.device
            or packed.dtype != torch.uint8
            or packed.ndim != 2
            or packed.shape[1] != width + 1
            or self.graph.num_observables != 2
            or baseline not in (0, 1)
            or not len(packed)
            or packed.numel() > 2**31 - 1
        ):
            raise ValueError("invalid packed single-lane batch")
        # Keep the original row intact for native retries. The Metal
        # kernel mutates its input, including for a singleton tail batch.
        events = packed[:, :width]
        if self.count_mask is not None:
            # Preserve the complete packed row for native retries.
            data = (events & self.count_mask).contiguous()
        elif self.mutates_input:
            data = events.clone(memory_format=torch.contiguous_format)
        else:
            data = events.contiguous()
        raw = self._match_views(data, count_only=True)
        # Only projected multi-shot counts have the same native decision
        # for each repeated row. Avoid allocating a table for small batches.
        decisions = None
        eligible = (
            self.count_mask is not None
            and data.is_cuda
            and 0 < width <= (512 if self._views is not None else 256)
            and len(data) >= 4096
        )
        if eligible:
            decisions = self._decision_table(data, create=False)
            if decisions is not None:
                decisions.lookup(data, raw)
        missing = raw < 0
        # Observable 1 toggles X in the final frame. Exclude unresolved
        # rows before reducing, regardless of the negative sentinel value.
        wrong = ((raw ^ packed[:, width].to(torch.int32)) & 2) != (baseline << 1)
        summary = torch.stack(
            ((wrong & ~missing).sum(dtype=torch.int32), missing.sum(dtype=torch.int32))
        )
        hit_count, rows = summary.cpu().tolist()
        hits = int(hit_count)
        self.records += len(packed)
        self.resident += len(packed)
        self.fallback += rows
        self.resident_retries += rows
        self.device_counted += len(packed) - rows
        if not rows:
            return lambda: hits
        # The summary already supplied the exact size. Avoid a second
        # host wait to discover it when gathering CUDA retry rows.
        indices = (
            torch.nonzero_static(missing, size=rows)
            if missing.is_cuda
            else torch.nonzero(missing)
        ).flatten()
        retry = torch.index_select(packed, 0, indices).cpu().numpy()
        if eligible and decisions is None:
            decisions = self._decision_table(data, create=True)
        actual = (retry[:, width] >> 1) & 1
        join = self._schedule_retry(
            np.ascontiguousarray(retry[:, :width]),
            len(packed),
            pool,
            workers,
            defer,
            count_only=self._views is None,
        )

        def finish() -> int:
            predicted = join()[:rows, 1]
            if decisions is not None:
                decisions.remember(retry, self.retry_mask, predicted)
            return hits + int(np.count_nonzero(actual ^ predicted ^ baseline))

        return finish


class _TritonReplay(_AcceleratorReplay):
    """Use the current device of the selected platform runtime."""

    platform = "cuda"
    requirement = "a CUDA or ROCm device"

    def _prepare(self) -> torch.device:
        from flagquantum.compute.local.registry import resolve_platform_device

        try:
            target = resolve_platform_device(self.platform)
        except RuntimeError as exc:
            raise CapabilityError(
                f"Triton matching requires {self.requirement}: {exc}"
            ) from exc
        if os.getenv("TRITON_INTERPRET") == "1":
            raise CapabilityError("disable TRITON_INTERPRET for device matching")
        try:
            import triton.language as triton_language

            from . import triton_match
        except ImportError as exc:
            raise CapabilityError(
                "install the optional Triton runtime for matching"
            ) from exc
        if not hasattr(triton_language, "gather"):
            raise CapabilityError("Triton matching requires triton.language.gather")
        device = torch.device(
            target.type, torch.get_device_module(target).current_device()
        )
        self.patterns = triton_match._patterns(device)
        return device

    def _match(self, data: torch.Tensor) -> torch.Tensor:
        from .triton_match import _launch

        return _launch(data, self.pairs, self.plan, self.patterns, self.block)


class _FlagOSReplay(_TritonReplay):
    """Require Torch-FL and a compatible vendor Triton driver."""

    platform = "flagos"
    requirement = "a FlagOS device"


def _block_size(plan: NDArray[np.int32]) -> int:
    # Include the virtual boundary and all 128 matching candidates.
    width = int(np.max(plan[5::4] - plan[3::4]))
    return max(128, 1 << width.bit_length())
