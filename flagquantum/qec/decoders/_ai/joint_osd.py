"""Sparse parity-factor messages and ordered statistics on the full CSS DEM."""

from __future__ import annotations

import math
import struct
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter

import torch

from flagquantum.compute.local import get_platform_runtime
from flagquantum.errors import CapabilityError
from flagquantum.qec.dem.model import DetectorErrorModel

_PREFIX = 256
_FAULT = struct.Struct("<128sddB")
_RETRY, _OUTSIDE, _VERIFY = 2, 3, 4


class _Native:
    """Immutable 1024-bit CPU model. Keep Python for unsupported shapes."""

    def __init__(
        self, model: DetectorErrorModel, columns: list[int], costs: list[float]
    ):
        self.module = import_module("flagquantum.qec.decoders._sparse_osd")
        if not all(hasattr(self.module, name) for name in ("search", "commit")):
            raise ImportError(
                "outdated sparse OSD extension, rebuild the editable installation"
            )
        self.handle = self.module.build(
            b"".join(
                _FAULT.pack(
                    bits.to_bytes(128, "little"),
                    e.probability / (1 - e.probability),
                    cost,
                    bool(e.observables),
                )
                for bits, e, cost in zip(columns, model.errors, costs, strict=True)
            )
        )

    def decode(
        self,
        records: Sequence[int],
        orders: list[list[int]] | None = None,
        partial: bool = False,
    ) -> bytes:
        packed = b"".join(s.to_bytes(128, "little") for s in records)
        result: bytes = self.module.decode(self.handle, packed, orders, partial)
        return result


def _native_model(
    model: DetectorErrorModel,
    columns: list[int],
    costs: list[float],
    enabled: bool | None,
) -> _Native | None:
    if enabled is False:
        return None
    if (
        sys.byteorder == "little"
        and model.num_detectors <= 1024
        and len(columns) <= 65536
    ):
        try:
            return _Native(model, columns, costs)
        except ModuleNotFoundError as exc:
            if exc.name != "flagquantum.qec.decoders._sparse_osd":
                raise
    if enabled:
        raise CapabilityError(
            "native sparse OSD extension unavailable or model outside supported bounds"
        )
    return None


@dataclass
class DecoderProfile:
    """Optional synchronized wall times and logical tensor payloads for one decoder."""

    search_seconds: float = 0.0
    pack_seconds: float = 0.0
    upload_seconds: float = 0.0
    bp_sort_seconds: float = 0.0
    download_seconds: float = 0.0
    unpack_seconds: float = 0.0
    solve_seconds: float = 0.0
    records: int = 0
    batches: int = 0
    retries: int = 0
    upload_bytes: int = 0
    download_bytes: int = 0
    full_order_bytes: int = 0


def _indices(bits: int) -> Iterator[int]:
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


def _solve(
    syndrome: int,
    order: list[int],
    columns: list[int],
    costs: list[float],
    logical: frozenset[int],
    *,
    partial: bool = False,
) -> bool | None:
    """Eliminate in posterior order. Sum a small list of syndrome-equivalent paths."""
    pivots: dict[int, tuple[int, frozenset[int]]] = {}
    cycles: list[frozenset[int]] = []
    remaining = syndrome
    solution: frozenset[int] = frozenset()
    for index in order:
        column = columns[index]
        path = frozenset((index,))
        while column:
            key = column.bit_length()
            pivot = pivots.get(key)
            if pivot is None:
                pivots[key] = (column, path)
                break
            column ^= pivot[0]
            path ^= pivot[1]
        else:
            if len(cycles) < 32:
                cycles.append(path)
        while remaining:
            pivot = pivots.get(remaining.bit_length())
            if pivot is None:
                break
            remaining ^= pivot[0]
            solution ^= pivot[1]
        if not remaining and len(cycles) == 32:
            break
    else:
        # A solved syndrome alone is insufficient. The list also needs all
        # 32 cycles, or proof that the full order has been exhausted.
        if partial:
            return None
    if remaining:
        raise CapabilityError("syndrome outside the joint detector span")
    # Each dependent column defines a distinct null vector. No constraint is
    # placed on the number of simultaneous mechanisms in an explanation.
    paths = [solution] + [solution ^ cycle for cycle in cycles]
    # Keep original mechanism order for reproducible floating-point sums.
    cost = costs.__getitem__
    scores = [sum(map(cost, sorted(path))) for path in paths]
    offset = min(scores)
    mass = [0.0, 0.0]
    for path, score in zip(paths, scores, strict=True):
        label = len(path & logical) % 2
        mass[label] += math.exp(offset - score)
    return mass[1] > mass[0]


class SparseOSD:
    """Reuse edge tensors for one immutable detector model across BP batches."""

    def __init__(
        self,
        model: DetectorErrorModel,
        *,
        device: str = "cpu",
        batch_size: int = 128,
        profile: DecoderProfile | None = None,
        native: bool | None = None,
    ):
        target = torch.device(device)
        if (
            target.type not in ("cpu", "cuda")
            or not get_platform_runtime(target.type).is_available()
        ):
            raise CapabilityError(
                f"requested sparse BP device is unavailable: {device}"
            )
        if type(batch_size) is not int or not 1 <= batch_size <= 1024:
            raise ValueError("batch_size must be between 1 and 1024")
        if (
            model.num_observables != 1
            or model.exclusive_groups()
            or any(not 0 < e.probability < 1 for e in model.errors)
        ):
            raise ValueError("expected independent single-observable detector records")
        self.profile = profile
        self.width = model.num_detectors
        self.batch_size = batch_size
        self.columns = [sum(1 << d for d in e.detectors) for e in model.errors]
        self.logical = frozenset(i for i, e in enumerate(model.errors) if e.observables)
        self.costs = [
            math.log1p(-e.probability) - math.log(e.probability) for e in model.errors
        ]
        self.native = _native_model(model, self.columns, self.costs, native)
        self.prior = torch.tensor(self.costs, device=target, dtype=torch.float64)[
            :, None
        ]
        # Match row-major dense nonzero order without allocating D x E.
        buckets: list[list[int]] = [[] for _ in range(self.width)]
        for i, e in enumerate(model.errors):
            for d in e.detectors:
                buckets[d].append(i)
        self.check = torch.tensor(
            [d for d, row in enumerate(buckets) for _ in row],
            dtype=torch.long,
            device=target,
        )
        self.var = torch.tensor(
            [i for row in buckets for i in row], dtype=torch.long, device=target
        )

    def _read_orders(self, indices: torch.Tensor) -> list[list[int]]:
        profile = self.profile
        if profile is not None:
            start = perf_counter()
        host = indices.contiguous().cpu()
        if profile is not None:
            profile.download_seconds += perf_counter() - start
            if indices.is_cuda:
                profile.download_bytes += host.numel() * host.element_size()
            start = perf_counter()
        orders: list[list[int]] = host.tolist()
        if profile is not None:
            profile.unpack_seconds += perf_counter() - start
        return orders

    def decode(self, records: Sequence[int]) -> dict[int, bool]:
        if any(s < 0 or s.bit_length() > self.width for s in records):
            raise ValueError("expected detector masks within the compiled width")
        out: dict[int, bool] = {}
        # A blocking prefix copy finishes the current rank operation. Launch
        # the next GPU batch before solving these host orders. Retain at most
        # one previous ranking in case a row needs its exact tail.
        pipeline = self.prior.is_cuda and self.profile is None
        previous = None
        for start in range(0, len(records), self.batch_size):
            batch = records[start : start + self.batch_size]
            ranked = self._rank(batch)
            if previous is not None:
                self._solve_batch(*previous, out)
                previous = None
            orders = self._read_orders(ranked[:, :_PREFIX])
            if pipeline and start + self.batch_size < len(records):
                previous = (batch, ranked, orders)
            else:
                self._solve_batch(batch, ranked, orders, out)
        return out

    def _rank(self, batch: Sequence[int]) -> torch.Tensor:
        prior, check, var = self.prior, self.check, self.var
        profile = self.profile
        if profile is not None:
            start_time = perf_counter()
            profile.records += len(batch)
            profile.batches += 1
        signs = torch.ones((self.width, len(batch)), dtype=prior.dtype, device="cpu")
        positions = [
            i * len(batch) + j for j, bits in enumerate(batch) for i in _indices(bits)
        ]
        if positions:
            signs.view(-1)[positions] = -1
        if profile is not None:
            profile.pack_seconds += perf_counter() - start_time
            start_time = perf_counter()
        signs = signs.to(prior.device)
        if profile is not None:
            if signs.is_cuda:
                profile.upload_seconds += perf_counter() - start_time
                profile.upload_bytes += signs.numel() * signs.element_size()
            start_time = perf_counter()
        incoming = prior[var].expand(-1, len(batch))
        messages = torch.zeros_like(incoming)
        for _ in range(8):
            # Contract binary parity factors in the +/- basis. Exclude the
            # destination edge from each check and variable message.
            edge = (0.5 * incoming).tanh()
            edge = torch.where(edge.abs() < 1e-14, 1e-14, edge)
            products = signs.clone().scatter_reduce_(
                0, check[:, None].expand_as(edge), edge, "prod"
            )
            cavity = (products[check] / edge).clamp(-1 + 1e-12, 1 - 1e-12)
            messages.lerp_(2 * cavity.atanh(), 0.65)
            posterior = (
                prior.expand(-1, len(batch)).clone().index_add_(0, var, messages)
            )
            incoming = posterior[var] - messages
        ranked = posterior.T.argsort(dim=1, stable=True)
        if profile is not None:
            if ranked.is_cuda:
                get_platform_runtime(ranked.device.type).synchronize(ranked.device)
                profile.full_order_bytes += ranked.numel() * ranked.element_size()
            profile.bp_sort_seconds += perf_counter() - start_time
        return ranked

    def _decisions(
        self, batch: Sequence[int], orders: list[list[int]], partial: bool
    ) -> Iterator[bool | None]:
        result = self.native.decode(batch, orders, partial) if self.native else None
        for j, (s, order) in enumerate(zip(batch, orders, strict=True)):
            code = result[j] if result is not None else _VERIFY
            if code == _VERIFY:
                yield _solve(
                    s, order, self.columns, self.costs, self.logical, partial=partial
                )
            elif code == _OUTSIDE:
                raise CapabilityError("syndrome outside the joint detector span")
            elif code == _RETRY:
                yield None
            else:
                yield bool(code)

    def _solve_batch(
        self,
        batch: Sequence[int],
        ranked: torch.Tensor,
        orders: list[list[int]],
        out: dict[int, bool],
    ) -> None:
        profile = self.profile
        partial = ranked.shape[1] > _PREFIX
        pending: list[int] = []
        if profile is not None:
            start_time = perf_counter()
        for j, decision in enumerate(self._decisions(batch, orders, partial)):
            s = batch[j]
            if decision is None:
                pending.append(j)
            else:
                out[s] = decision
        if profile is not None:
            profile.solve_seconds += perf_counter() - start_time
            profile.retries += len(pending)
        if pending:
            tails = self._read_orders(ranked[pending, _PREFIX:])
            if profile is not None:
                start_time = perf_counter()
            retry = [batch[j] for j in pending]
            full = [orders[j] + tail for j, tail in zip(pending, tails, strict=True)]
            for s, decision in zip(
                retry, self._decisions(retry, full, False), strict=True
            ):
                assert decision is not None
                out[s] = decision
            if profile is not None:
                profile.solve_seconds += perf_counter() - start_time


def joint_osd(
    model: DetectorErrorModel, records: Sequence[int], *, device: str = "cpu"
) -> dict[int, bool]:
    """Rank columns by damped sum-product BP on the requested device."""
    if not records:
        return {}
    return SparseOSD(model, device=device).decode(records)
