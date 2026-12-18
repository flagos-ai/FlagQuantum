"""Compare bounded mechanism posteriors with and without the other CSS channel."""

from __future__ import annotations

import sys
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from functools import cached_property
from time import perf_counter

import torch

from flagquantum.qec.decoders._ai.joint_osd import (
    _VERIFY,
    DecoderProfile,
    SparseOSD,
    joint_osd,
)
from flagquantum.qec.decoders.belief_propagation import BeliefPropagationDecoder
from flagquantum.qec.decoders.matching import MinimumWeightMatchingDecoder
from flagquantum.qec.dem.model import DemError, DetectorErrorModel


def _mask(indices: tuple[int, ...]) -> int:
    return sum(1 << i for i in indices)


class _FaultIndex:
    """Index signatures and sum equal-mask pair weights in one pass."""

    def __init__(self, model: DetectorErrorModel, mask: int):
        self.by_bit: dict[int, list[tuple[int, int, int, float]]] = defaultdict(list)
        self.by_mask: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
        self.totals: dict[int, list[float]] = {}
        self.postings: dict[int, list[int]] = defaultdict(list)
        self.neighbors: dict[int, int] = defaultdict(int)
        self.width = 0
        self.zero = [1.0, 0.0]
        for i, e in enumerate(model.errors):
            bits = _mask(e.detectors) & mask
            label = int(bool(e.observables))
            odds = e.probability / (1 - e.probability)
            self.width = max(self.width, bits.bit_count())
            self.by_mask[bits].append((i, label, odds))
            for d in e.detectors:
                bit = 1 << d
                if bits & bit:
                    self.neighbors[bit] |= bits
                    self.by_bit[bit].append((i, bits, label, odds))
                    if bits not in self.totals:
                        self.postings[bit].append(bits)
            total = self.totals.setdefault(bits, [0.0, 0.0])
            self.zero[label] += odds * total[0]
            self.zero[1 - label] += odds * total[1]
            if not bits:
                self.zero[label] += odds
            total[label] += odds

    def _can_cover(self, syndrome: int, count: int) -> bool:
        """Greedily select bits that no single mechanism can flip together."""
        for _ in range(count):
            if not syndrome:
                return True
            syndrome &= ~self.neighbors.get(syndrome & -syndrome, 0)
        return not syndrome

    def pairs(self, observed: set[int]) -> dict[int, bool]:
        # For a nonzero XOR exactly one member contains the pivot. This
        # counts every unordered pair once, including projected duplicates.
        result = {0: self.zero[1] > self.zero[0]}
        for s in observed:
            if not s or s.bit_count() > 2 * self.width or not self._can_cover(s, 2):
                continue
            zero, one = self.totals.get(s, (0.0, 0.0))
            for a in self.postings.get(s & -s, ()):
                other = self.totals.get(s ^ a)
                if other is not None:
                    u, v = self.totals[a]
                    x, y = other
                    zero += u * x + v * y
                    one += u * y + v * x
            if zero or one:
                result[s] = one > zero
        return result

    def triples(self, missing: set[int]) -> dict[int, bool]:
        """Use the smallest index when all three faults contain the pivot."""
        width, by_bit, by_mask = self.width, self.by_bit, self.by_mask
        predictions = {}
        for s in missing:
            if s.bit_count() > 3 * width or not self._can_cover(s, 3):
                continue
            pivot = s & -s
            weights = [0.0, 0.0]
            for i, a, u, p in by_bit.get(pivot, ()):
                residual = s ^ a
                if residual.bit_count() > 2 * width or not self._can_cover(residual, 2):
                    continue
                for j, b, v, q in by_bit.get(residual & -residual, ()):
                    if j == i or (b & pivot and j < i):
                        continue
                    for k, w, r in by_mask.get(residual ^ b, ()):
                        if k != i and k != j and not (b & pivot and k < i):
                            weights[u ^ v ^ w] += p * q * r
            if any(weights):
                predictions[s] = weights[1] > weights[0]
        return predictions


def _classes(
    model: DetectorErrorModel, observed: set[int], mask: int
) -> dict[int, bool]:
    return _FaultIndex(model, mask).pairs(observed)


def _triples(model: DetectorErrorModel, missing: set[int]) -> dict[int, bool]:
    return _FaultIndex(model, (1 << model.num_detectors) - 1).triples(missing)


def _records(model: DetectorErrorModel, detectors: torch.Tensor) -> list[int]:
    if (
        model.num_observables != 1
        or model.exclusive_groups()
        or any(not 0 < e.probability < 1 for e in model.errors)
    ):
        raise ValueError("expected binary shots and an independent one-observable DEM")
    return _binary_rows(model.num_detectors, detectors)


def _binary_rows(width: int, detectors: torch.Tensor) -> list[int]:
    if (
        detectors.ndim != 2
        or detectors.shape[1] != width
        or not bool(((detectors == 0) | (detectors == 1)).all())
    ):
        raise ValueError("expected binary shots and an independent one-observable DEM")
    return [sum(1 << i for i, v in enumerate(row) if v) for row in detectors.tolist()]


def _complete(
    model: DetectorErrorModel,
    records: list[int],
    joint: dict[int, bool],
    triples: dict[int, bool],
    *,
    device: str = "cpu",
) -> tuple[torch.Tensor, int]:
    known = joint | triples
    pending = sorted(set(records) - known.keys())
    solved = joint_osd(model, pending, device=device)
    known.update(solved)
    return torch.tensor([known[s] for s in records], dtype=torch.bool), len(solved)


class CorrelatedDecoder:
    """One model per instance. Cache only completed decisions on the host."""

    def __init__(
        self,
        model: DetectorErrorModel,
        *,
        device: str = "cpu",
        batch_size: int = 128,
        cache_size: int = 4096,
        profile: DecoderProfile | None = None,
        native: bool | None = None,
    ):
        if type(cache_size) is not int or cache_size < 0:
            raise ValueError("cache_size must be a nonnegative integer")
        self._model = model
        self._profile = profile
        self._osd = SparseOSD(
            model, device=device, batch_size=batch_size, profile=profile, native=native
        )
        self._native_size = 0
        self._capacity = cache_size
        self._cache: OrderedDict[int, bool] = OrderedDict()
        self.cache_hits = 0

    @cached_property
    def _index(self) -> _FaultIndex:
        # Only Python execution and near-tie verification need this index.
        return _FaultIndex(self._model, (1 << self._model.num_detectors) - 1)

    @property
    def native_enabled(self) -> bool:
        return self._osd.native is not None

    def _search(self, unseen: set[int]) -> dict[int, bool]:
        known = self._index.pairs(unseen) if unseen else {}
        missing = unseen - known.keys()
        if missing:
            known.update(self._index.triples(missing))
        return known

    @property
    def cached_records(self) -> int:
        return self._native_size if self.native_enabled else len(self._cache)

    def decode(self, detectors: torch.Tensor) -> torch.Tensor:
        if self._profile is not None:
            start = perf_counter()
        # SparseOSD validates the frozen model once at construction.
        records = _binary_rows(self._model.num_detectors, detectors)
        distinct = list(dict.fromkeys(records))
        native = self._osd.native
        if native is None:
            known = {s: self._cache[s] for s in distinct if s in self._cache}
            self.cache_hits += sum(s in known for s in records)
            known.update(self._search(set(distinct) - known.keys()))
        else:
            packed = b"".join(s.to_bytes(128, "little") for s in distinct)
            codes = native.module.search(native.handle, packed)
            hits = set()
            verify = set()
            known = {}
            for s, code in zip(distinct, codes, strict=True):
                if code in (5, 6):
                    hits.add(s)
                    known[s] = code == 6
                elif code == _VERIFY:
                    verify.add(s)
                elif code < 2:
                    known[s] = bool(code)
            self.cache_hits += sum(s in hits for s in records)
            if verify:
                known.update(self._search(verify))
        pending = sorted(set(distinct) - known.keys())
        if self._profile is not None:
            self._profile.search_seconds += perf_counter() - start
        if pending:
            known.update(self._osd.decode(pending))
        if self._capacity and native is not None:
            self._native_size = native.module.commit(
                native.handle,
                packed,
                bytes(known[s] for s in distinct),
                min(sys.maxsize, self._capacity),
            )
        elif self._capacity:
            for s in distinct:
                self._cache[s] = known[s]
                self._cache.move_to_end(s)
                if len(self._cache) > self._capacity:
                    self._cache.popitem(last=False)
        return torch.tensor([known[s] for s in records], dtype=torch.bool)


def decode_correlated(
    model: DetectorErrorModel, detectors: torch.Tensor, *, device: str = "cpu"
) -> torch.Tensor:
    """One-shot decode. Reuse CorrelatedDecoder for multiple batches."""
    return CorrelatedDecoder(model, device=device, cache_size=0).decode(detectors)


@dataclass(frozen=True)
class ChannelComparison:
    independent: torch.Tensor
    joint: torch.Tensor
    extended: torch.Tensor
    fallbacks: dict[str, int]
    triple_hits: int
    baseline_seconds: float
    extra_seconds: float
    correlated: torch.Tensor
    osd_unique: int
    osd_seconds: float


def compare_channels(
    model: DetectorErrorModel, keep: tuple[int, ...], detectors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Preserve the original two-mechanism comparison."""
    result = decode_channels(model, keep, detectors, extend=False)
    return result.independent, result.joint, result.fallbacks


def decode_channels(
    model: DetectorErrorModel,
    keep: tuple[int, ...],
    detectors: torch.Tensor,
    *,
    extend: bool = True,
    device: str = "cpu",
) -> ChannelComparison:
    """Compare projected, paired and optionally extended decoding on the same records."""
    start = perf_counter()
    records = _records(model, detectors)
    if (
        not keep
        or tuple(sorted(set(keep))) != keep
        or min(keep) < 0
        or max(keep) >= model.num_detectors
    ):
        raise ValueError("invalid projected channel indices")
    mask = _mask(keep)
    counts = Counter(records)
    separate = _classes(model, {s & mask for s in counts}, mask)
    index = _FaultIndex(model, (1 << model.num_detectors) - 1)
    joint = index.pairs(set(counts))
    missing = {s & mask for s in counts if s & mask not in separate}
    if missing:
        mapping = {d: i for i, d in enumerate(keep)}
        edges = []
        for error in model.errors:
            targets = tuple(mapping[d] for d in error.detectors if d in mapping)
            if targets:
                edges.append(DemError(error.probability, targets, error.observables))
        graph = DetectorErrorModel(
            len(keep), 1, tuple(edges)
        ).merge_duplicate_mechanisms()
        matcher = MinimumWeightMatchingDecoder.from_detector_error_model(
            graph, max_defects=12
        )
        bp = BeliefPropagationDecoder.from_detector_error_model(graph, max_iterations=5)
        for bits in missing:
            defects = [i for i, d in enumerate(keep) if (bits >> d) & 1]
            decoder = matcher if len(defects) <= 12 else bp
            separate[bits] = bool(decoder.decode(defects).observables)
    baseline = torch.tensor([separate[s & mask] for s in records], dtype=torch.bool)
    combined = torch.tensor(
        [joint.get(s, separate[s & mask]) for s in records], dtype=torch.bool
    )
    boundary = perf_counter()
    triples = index.triples(counts.keys() - joint.keys()) if extend else {}
    extended = (
        torch.tensor(
            [triples.get(s, joint.get(s, separate[s & mask])) for s in records],
            dtype=torch.bool,
        )
        if triples
        else combined
    )
    hits = sum(counts[s] for s in triples)
    search_end = perf_counter()
    if extend:
        correlated, unique = _complete(model, records, joint, triples, device=device)
    else:
        correlated, unique = combined, 0
    return ChannelComparison(
        baseline,
        combined,
        extended,
        dict(
            joint_to_separate=sum(n for s, n in counts.items() if s not in joint),
            separate_to_matching=sum(
                n
                for s, n in counts.items()
                if s & mask in missing and (s & mask).bit_count() <= 12
            ),
            separate_to_bp=sum(
                n
                for s, n in counts.items()
                if s & mask in missing and (s & mask).bit_count() > 12
            ),
        ),
        hits,
        boundary - start,
        search_end - boundary,
        correlated,
        unique,
        perf_counter() - search_end,
    )
