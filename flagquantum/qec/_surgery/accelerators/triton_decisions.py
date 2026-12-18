"""Exact native decisions for repeated projected CUDA count syndromes."""

from __future__ import annotations

from threading import Lock

import numpy as np
import torch
import triton
import triton.language as tl
from numpy.typing import NDArray

from flagquantum.compute.local.pytorch import cuda_current_stream


@triton.jit  # type: ignore[untyped-decorator]
def _slot(values: tl.tensor, offsets: tl.tensor, slots: tl.constexpr) -> tl.tensor:
    # Mix byte positions before reducing so sparse rows use the whole table.
    weights = (offsets + 1).to(tl.uint32) * 0x9E3779B1
    weights = (weights ^ (weights >> 16)) * 0x85EBCA77
    key = tl.sum(values.to(tl.uint32) * weights, 0, dtype=tl.uint32)
    return ((key ^ (key >> 16)) & (slots - 1)).to(tl.int32)


@triton.jit  # type: ignore[untyped-decorator]
def _lookup(
    data: tl.tensor,
    raw: tl.tensor,
    table: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
    slots: tl.constexpr,
) -> None:
    i = tl.program_id(0)
    if tl.load(raw + i) >= 0:
        return
    idx = tl.arange(0, block)
    row = tl.load(data + i * width + idx, idx < width, 0)
    pos = _slot(row, idx, slots) * (width + 1)
    stored = tl.load(table + pos + idx, idx < width, 0)
    tag = tl.load(table + pos + width).to(tl.int32)
    if (tag != 0) & (tl.max((stored != row).to(tl.int32), 0) == 0):
        # Only observable 1 is valid. Never expose this as a full prediction.
        tl.store(raw + i, (tag - 1) << 1)


@triton.jit  # type: ignore[untyped-decorator]
def _publish(
    rows: tl.tensor,
    table: tl.tensor,
    owners: tl.tensor,
    width: tl.constexpr,
    block: tl.constexpr,
    slots: tl.constexpr,
    write: tl.constexpr,
) -> None:
    i = tl.program_id(0)
    idx = tl.arange(0, block)
    src = rows + i * (width + 1)
    row = tl.load(src + idx, idx < width, 0)
    slot = _slot(row, idx, slots)
    if write:
        if tl.load(owners + slot) == i:
            dst = table + slot * (width + 1)
            tl.store(dst + idx, row, idx < width)
            tl.store(dst + width, tl.load(src + width))
    else:
        # Elect one writer per slot before writing any part of a row.
        tl.atomic_max(owners + slot, i)


class _Decisions:
    """Bounded native results shared only on their creating CUDA stream."""

    def __init__(self, data: torch.Tensor, slots: int = 32768):
        self._lock = Lock()
        self.stream = cuda_current_stream(data.device)
        self.width = data.shape[1]
        self.slots = slots
        self.block = triton.next_power_of_2(self.width)
        self.table = torch.zeros(
            (slots, self.width + 1), device=data.device, dtype=torch.uint8
        )
        self.owners = torch.empty(slots, device=data.device, dtype=torch.int32)

    @property
    def size(self) -> int:
        return self.table.nbytes + self.owners.nbytes

    def lookup(self, data: torch.Tensor, raw: torch.Tensor) -> None:
        if cuda_current_stream(data.device) != self.stream:
            return
        with self._lock:
            _lookup[(len(data),)](
                data, raw, self.table, self.width, self.block, self.slots, num_warps=1
            )

    def remember(
        self,
        retry: NDArray[np.uint8],
        mask: NDArray[np.uint8],
        predicted: NDArray[np.uint8],
    ) -> None:
        if cuda_current_stream(self.table.device) != self.stream:
            return
        # The label byte is never part of the key. Cache the native bit,
        # independent of the actual frame and the requested baseline.
        entries = np.empty_like(retry, order="C")
        np.bitwise_and(retry[:, :-1], mask, out=entries[:, :-1])
        entries[:, -1] = predicted + 1
        source = torch.from_numpy(entries).to(self.table.device, non_blocking=True)
        # Different host threads can enqueue work on the same stream.
        # Submit the reset, writer election and publication together.
        # Stream ordering then protects readers without a device barrier.
        with self._lock:
            self.owners.fill_(-1)
            for write in (False, True):
                _publish[(len(source),)](
                    source,
                    self.table,
                    self.owners,
                    self.width,
                    self.block,
                    self.slots,
                    write,
                    num_warps=1,
                )
