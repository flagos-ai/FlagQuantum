"""Private CUDA OSD-0 bindings for the check-major BP topology."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from flagquantum.compute.local.pytorch import (
    cuda_current_stream_handle,
    cuda_device_context,
)
from flagquantum.errors import CapabilityError

if TYPE_CHECKING:
    from flagquantum.qec.decoders._batch_bp import BPPlan


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("_osd_kernels.so")))
    except OSError as exc:
        raise CapabilityError(
            "build csrc/osd_cuda.cu into _osd_kernels.so first"
        ) from exc
    if not hasattr(lib, "detector_forward") or not hasattr(lib, "detector_solve"):
        raise CapabilityError("rebuild _osd_kernels.so for detector-space OSD")
    ptr = ctypes.c_void_p
    detector_forward: list[Any] = [ptr] + [ctypes.c_int] * 4 + [ptr] * 11
    detector_solve: list[Any] = [ptr] + [ctypes.c_int] * 3 + [ptr] * 8
    lib.detector_forward.argtypes = detector_forward
    lib.detector_solve.argtypes = detector_solve
    if hasattr(lib, "detector_packed_panel_words"):
        lib.detector_packed_panel_words.argtypes = [ctypes.c_int]
    if hasattr(lib, "detector_solve_packed"):
        lib.detector_solve_packed.argtypes = detector_solve
    if hasattr(lib, "hybrid_forward"):
        hybrid_forward: list[Any] = [ptr] + [ctypes.c_int] * 4 + [ptr] * 14
        hybrid_solve: list[Any] = [ptr] + [ctypes.c_int] * 4 + [ptr] * 10
        hybrid_retry: list[Any] = [ptr] + [ctypes.c_int] * 3 + [ptr] * 5
        lib.hybrid_forward.argtypes = hybrid_forward
        lib.hybrid_solve.argtypes = hybrid_solve
        lib.hybrid_retry.argtypes = hybrid_retry
    if hasattr(lib, "paged_forward"):
        lib.paged_forward.argtypes = hybrid_forward
        paged_solve: list[Any] = hybrid_solve + [ptr]
        lib.paged_solve.argtypes = paged_solve
    if hasattr(lib, "parallel_solve"):
        parallel_solve: list[Any] = paged_solve + [ptr]
        lib.parallel_solve.argtypes = parallel_solve
        lib.compact_forward.argtypes = hybrid_forward
    if hasattr(lib, "detector_order"):
        order_args: list[Any] = [ptr, ctypes.c_int, ctypes.c_int, ptr, ptr, ptr]
        lib.detector_order.argtypes = order_args
    if hasattr(lib, "detector_solve_small_panel"):
        lib.detector_solve_small_panel.argtypes = detector_solve
    return lib


PAGE_OVERFLOW = 3


def _page_capacity(detectors: int) -> int:
    """Bound the per-shot arena. A page contains a base and 32 words."""
    return detectors // 2


def solve_paged(plan: BPPlan, rows: Tensor, beliefs: Tensor) -> tuple[Tensor, Tensor]:
    """Graph path. The ticket handles overflow outside capture."""
    return solve(plan, rows, beliefs, paged=True)


def _panel_words(d: int, m: int, packed: bool) -> int:
    """Use the allocation width supported by the installed CUDA library."""
    if packed and m > 8192:
        try:
            lib = _library()
        except (CapabilityError, OSError):
            # BP plans can be prepared without the optional OSD library.
            return 256
        if hasattr(lib, "detector_packed_panel_words"):
            return int(lib.detector_packed_panel_words(d))
    return min(256, (m + 31) // 32)


def _single_order(beliefs: Tensor, descending: bool) -> Tensor:
    """Stable magnitude order for one contiguous CUDA FP64 row."""
    if (
        not beliefs.is_cuda
        or beliefs.dtype != torch.float64
        or beliefs.ndim != 2
        or beliefs.size(0) != 1
        or not 1 <= beliefs.size(1) <= 8192
        or not beliefs.is_contiguous()
    ):
        raise ValueError(
            "fast_order requires one contiguous CUDA FP64 row of width 1..8192"
        )
    lib = _library()
    if not hasattr(lib, "detector_order"):
        raise CapabilityError("rebuild _osd_kernels.so for fast_order")
    with cuda_device_context(beliefs.device):
        out = torch.empty_like(beliefs, dtype=torch.int64)
        scratch = torch.empty_like(out)
        code = lib.detector_order(
            cuda_current_stream_handle(beliefs.device),
            beliefs.size(1),
            descending,
            beliefs.data_ptr(),
            out.data_ptr(),
            scratch.data_ptr(),
        )
        if code:
            raise CapabilityError(f"CUDA ordering failed with code {code}")
        return out


def solve(
    plan: BPPlan,
    rows: Tensor,
    beliefs: Tensor,
    *,
    paged: bool = False,
    panel_single: bool = False,
    fast_order: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return complete mechanism masks and per-row failure codes on CUDA."""
    from flagquantum.qec.decoders._batch_bp import _detector_parity

    d, m = plan._graph.num_detectors, plan._graph.num_mechanisms
    b = len(rows)
    if fast_order and (b != 1 or not 1 <= m <= 8192):
        raise ValueError("fast_order requires one row and 1..8192 mechanisms")
    if panel_single and (b != 1 or not 16 <= d < 512 or m == 0):
        raise ValueError(
            "panel_single requires one row, 16..511 detectors and mechanisms"
        )
    dev = rows.device
    if (
        dev.type != "cuda"
        or dev != plan._priors.device
        or beliefs.device != dev
        or rows.shape != (b, d)
        or beliefs.shape != (b, m)
        or rows.dtype != torch.bool
        or beliefs.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("invalid CUDA OSD inputs")
    edges = plan._variables.numel()
    if b > 65535 or d > 32 * (12288 - 1) or max(d, m, edges) >= 2**30:
        raise CapabilityError("CUDA OSD launch exceeds grid limits")
    hard = (beliefs < 0).contiguous()
    rhs = (rows ^ _detector_parity(plan, hard)).contiguous()
    overflow = None
    finite = beliefs.isfinite().all(dim=1)
    if d and m and b:
        with cuda_device_context(dev):
            assert plan._osd_columns is not None and plan._osd_starts is not None
            lib = _library()
            stream = cuda_current_stream_handle(dev)
            w = (d + 31) // 32
            owners = rows.new_full((b, m), -1, dtype=torch.int32)
            leads = rows.new_full((b, d), -1, dtype=torch.int32)
            hybrid = (
                32768 <= d <= 32 * (12288 - 96)
                and 2 <= b <= 32
                and m > 8192
                and plan.kernel == "native"
                and len(plan._updates) <= 4
                and plan._offsets is not None
                and hasattr(lib, "hybrid_forward")
            )
            compact = paged and hybrid and hasattr(lib, "parallel_solve")
            # Bound stable sort scratch without changing ties inside a shot.
            descending = plan._osd_order == "most_reliable_first"
            if fast_order:
                order = _single_order(beliefs, descending)
            elif compact and b > 2:
                order = rows.new_empty((b, m), dtype=torch.int64)
                for first in range(0, b, 2):
                    part = slice(first, first + 2)
                    order[part].copy_(
                        beliefs[part]
                        .abs()
                        .argsort(dim=1, descending=descending, stable=True)
                    )
            else:
                order = (
                    beliefs.abs()
                    .argsort(dim=1, descending=descending, stable=True)
                    .contiguous()
                )
            dtype = torch.int32 if compact else torch.int64
            rank = torch.empty_like(
                order, dtype=dtype, memory_format=torch.contiguous_format
            )
            rank.scatter_(
                1, order, torch.arange(m, device=dev, dtype=dtype).expand(b, m)
            )
            packed = (
                torch.empty_like(order)
                if not hybrid and plan._pack_four and m > 8192
                else None
            )
            # Native updates have one layer per edge depth, so their count
            # bounds column degree even when detector IDs exceed 16 bits.
            if (
                (d > 65535 or hybrid)
                and m > 8192
                and plan.kernel == "native"
                and len(plan._updates) <= 4
                and hasattr(lib, "detector_wide_four")
            ):
                packed = rows.new_empty((b, m, 4), dtype=torch.int32)
            if hybrid:
                assert packed is not None
                if paged and hasattr(lib, "paged_forward"):
                    capacity = _page_capacity(d)
                    _, used = _hybrid(
                        plan,
                        rhs,
                        hard,
                        rank,
                        order,
                        packed,
                        owners,
                        leads,
                        capacity,
                        paged=True,
                    )
                    overflow = used > capacity
                else:
                    _hybrid(plan, rhs, hard, rank, order, packed, owners, leads, d // b)
            else:
                matrix = rows.new_empty((b, d, w), dtype=torch.int32)
                width = _panel_words(d, m, packed is not None)
                tiles = rows.new_zeros((b, d, width), dtype=torch.int32)
                code = lib.detector_forward(
                    stream,
                    b,
                    d,
                    m,
                    edges,
                    matrix.data_ptr(),
                    owners.data_ptr(),
                    leads.data_ptr(),
                    rank.data_ptr(),
                    plan._variables.data_ptr(),
                    plan._checks.data_ptr(),
                    plan._osd_columns.data_ptr(),
                    plan._osd_starts.data_ptr(),
                    tiles.data_ptr(),
                    order.data_ptr(),
                    packed.data_ptr() if packed is not None else None,
                )
                if code:
                    raise CapabilityError(
                        f"CUDA OSD elimination launch failed ({code})"
                    )
                pivots = leads.sort(dim=1, descending=True).values.contiguous()
                backsolve = lib.detector_solve
                columns, starts = plan._osd_columns, plan._osd_starts
                if (
                    packed is not None
                    and plan._pack_four
                    and 512 <= d <= 4096
                    and hasattr(lib, "detector_solve_packed")
                ):
                    # Reuse the retired panel as aligned step storage.
                    backsolve = lib.detector_solve_packed
                    columns, starts = packed, tiles
                if panel_single:
                    if not hasattr(lib, "detector_solve_small_panel"):
                        raise CapabilityError(
                            "rebuild _osd_kernels.so for panel_single"
                        )
                    backsolve = lib.detector_solve_small_panel
                code = backsolve(
                    stream,
                    b,
                    d,
                    m,
                    matrix.data_ptr(),
                    owners.data_ptr(),
                    pivots.data_ptr(),
                    order.data_ptr(),
                    columns.data_ptr(),
                    starts.data_ptr(),
                    rhs.data_ptr(),
                    hard.data_ptr(),
                )
                if code:
                    raise CapabilityError(
                        f"CUDA OSD back substitution launch failed ({code})"
                    )
    invalid = (_detector_parity(plan, hard) != rows).any(dim=1)
    status = torch.where(finite, invalid.to(torch.uint8) * 2, 1)
    if overflow is not None:
        status.masked_fill_(overflow & finite, PAGE_OVERFLOW)
    return hard, status


def _hybrid(
    plan: BPPlan,
    rhs: Tensor,
    hard: Tensor,
    rank: Tensor,
    order: Tensor,
    packed: Tensor,
    owners: Tensor,
    leads: Tensor,
    capacity: int,
    *,
    paged: bool = False,
) -> tuple[Tensor, Tensor]:
    """Use a batch-shared dense slab. Return device counters for diagnostics."""
    lib = _library()
    b, d = rhs.shape
    m = hard.size(1)
    w = (d + 31) // 32
    assert plan._offsets is not None
    assert plan._osd_columns is not None and plan._osd_starts is not None
    cols = plan._osd_columns.data_ptr()
    starts = plan._osd_starts.data_ptr()
    stream = cuda_current_stream_handle(rhs.device)
    if not 0 <= capacity <= (d if paged else d // b):
        raise ValueError("invalid OSD pool capacity")
    pool = leads.new_empty((b, max(1, capacity), 33) if paged else (d, w))
    forward = lib.paged_forward if paged else lib.hybrid_forward
    substitute_kernel = lib.paged_solve if paged else lib.hybrid_solve
    compact = paged and rank.dtype == torch.int32
    if compact:
        forward = lib.compact_forward
        substitute_kernel = lib.parallel_solve
    sparse = leads.new_empty((b, d, 33))
    queue = torch.empty_like(leads)
    counts = leads.new_zeros(b)
    used = leads.new_zeros(b)
    code = forward(
        stream,
        b,
        d,
        m,
        capacity,
        pool.data_ptr(),
        sparse.data_ptr(),
        owners.data_ptr(),
        leads.data_ptr(),
        rank.data_ptr(),
        plan._variables.data_ptr(),
        plan._offsets.data_ptr(),
        cols,
        starts,
        queue.data_ptr(),
        order.data_ptr(),
        packed.data_ptr(),
        counts.data_ptr(),
        used.data_ptr(),
    )
    if code:
        raise CapabilityError(f"Hybrid elimination launch failed ({code})")

    def substitute(part: slice, retry: bool) -> None:
        pivots = leads[part].sort(dim=1, descending=True).values.contiguous()
        steps = leads.new_empty((b, d, 8)) if compact else None
        code = substitute_kernel(
            stream,
            len(pivots),
            d,
            m,
            capacity,
            pool.data_ptr(),
            owners[part].data_ptr(),
            pivots.data_ptr(),
            order[part].data_ptr(),
            cols,
            starts,
            rhs[part].data_ptr(),
            hard[part].data_ptr(),
            None if retry else sparse.data_ptr(),
            used[part].data_ptr(),
            *([packed.data_ptr()] if paged else []),
            *([steps.data_ptr()] if steps is not None else []),
        )
        if code:
            raise CapabilityError(f"Hybrid substitution launch failed ({code})")

    substitute(slice(None), False)
    if paged:
        return counts, used
    # Both the retry and substitution check the device counter. No host
    # reads during graph capture. Successful shots never touch the slab again.
    for i in range(b):
        code = lib.hybrid_retry(
            stream,
            d,
            m,
            capacity,
            pool.data_ptr(),
            owners[i].data_ptr(),
            leads[i].data_ptr(),
            packed[i].data_ptr(),
            used[i].data_ptr(),
        )
        if code:
            raise CapabilityError(f"Hybrid replay launch failed ({code})")
        substitute(slice(i, i + 1), True)
    return counts, used
