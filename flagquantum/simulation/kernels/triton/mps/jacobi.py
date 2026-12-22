"""Tiny complex balanced MPS splits by parallel one-sided Jacobi rotations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import torch
import triton.language as tl

if TYPE_CHECKING:
    from .._jit import jit
else:
    from triton import jit


@jit
def _rotate(
    real: tl.tensor,
    imag: tl.tensor,
    peer: tl.tensor,
    c: tl.tensor,
    sr: tl.tensor,
    si: tl.tensor,
) -> tuple[tl.tensor, tl.tensor]:
    pr = tl.gather(real, peer, axis=1)
    pi = tl.gather(imag, peer, axis=1)
    return (
        real * c[None, :] + pr * sr[None, :] - pi * si[None, :],
        imag * c[None, :] + pi * sr[None, :] + pr * si[None, :],
    )


@jit
def _jacobi_round(a, b, vr, vi, idx, i, other, energy):
    peer = other[None, :] + 0 * i
    ar = tl.gather(a, peer, axis=1)
    ai = tl.gather(b, peer, axis=1)
    diag = tl.sum(a * a + b * b, axis=0)
    diff = diag - tl.gather(diag, other, axis=0)
    zr = tl.sum(a * ar + b * ai, axis=0)
    zi = tl.sum(b * ar - a * ai, axis=0)
    z2 = zr * zr + zi * zi
    # The two columns must choose opposite rotations, even at equal norm.
    sign = tl.where((diff > 0) | ((diff == 0) & (idx < other)), 1.0, -1.0)
    den = tl.abs(diff) + tl.sqrt(diff * diff + 4.0 * z2)
    f = tl.where(
        z2 > energy * energy * 1e-32, 2.0 * sign / tl.where(den > 0, den, 1.0), 0.0
    )
    c = 1.0 / tl.sqrt(1.0 + f * f * z2)
    sr = f * c * zr
    si = f * c * zi
    a, b = _rotate(a, b, peer, c, sr, si)
    vr, vi = _rotate(vr, vi, peer, c, sr, si)
    return a, b, vr, vi, z2


@jit
def _jacobi(
    x: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    report: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    rank: tl.tensor,
    size: tl.constexpr,
    sweeps: tl.constexpr,
    height: tl.constexpr,
    transpose: tl.constexpr,
    roundoff: tl.constexpr = False,
    screen: tl.constexpr = False,
    sweep_peak: tl.constexpr = False,
    fuse_layout: tl.constexpr = False,
    physical_first: tl.tensor = 0,
) -> None:
    bond = tl.program_id(0)
    idx = tl.arange(0, size)
    i = tl.arange(0, height)[:, None]
    j = idx[None, :]
    if fuse_layout:
        # Logical split axes are (left, p, q, right). Read the contraction
        # in (left, q, p, right) for SWAP or (p, q, left, right) for gates.
        # Transposed Jacobi tiles still address the original pair.
        row = tl.where(transpose, j, i)
        col = tl.where(transpose, i, j)
        ldim = tl.where(transpose, cols, rows) // 2
        rdim = tl.where(transpose, rows, cols) // 2
        q = (col >= rdim).to(tl.int32)
        p = row & 1
        if physical_first:
            base = (2 * p + q) * ldim + row // 2
        else:
            base = (row // 2 * 2 + q) * 2 + p
        off = 2 * (bond * rows * cols + (base - q) * rdim + col)
    elif transpose:
        off = 2 * ((bond * cols + j) * rows + i)
    else:
        off = 2 * ((bond * rows + i) * cols + j)
    mask = (i < rows) & (j < cols)
    a = tl.load(x + off, mask, 0.0).to(tl.float64)
    b = tl.load(x + off + 1, mask, 0.0).to(tl.float64)
    vr = (i == j).to(tl.float64)
    vi = tl.zeros((height, size), tl.float64)
    energy = tl.sum(a * a + b * b, axis=None)
    peak = tl.full((), 0.0, tl.float64)
    # In each sweep XOR pairs every column with every other column once.
    # Once a full sweep performs no rotations, further sweeps are identical.
    active = True
    if sweep_peak:
        sweep = 0
        while (sweep < sweeps) & active:
            # Each XOR offset visits all columns. Only a complete sweep
            # needs a cross-column reduction for the convergence test.
            peaks = tl.full((size,), 0.0, tl.float64)
            offset = 1
            while offset < size:
                a, b, vr, vi, z2 = _jacobi_round(
                    a, b, vr, vi, idx, i, idx ^ offset, energy
                )
                peaks = tl.maximum(peaks, z2)
                offset += 1
            peak = tl.max(peaks, axis=0)
            sweep += 1
            active = peak > energy * energy * 1e-32
    else:
        step = 0
        while (step < sweeps * (size - 1)) & active:
            other = idx ^ ((step % (size - 1)) + 1)
            a, b, vr, vi, z2 = _jacobi_round(a, b, vr, vi, idx, i, other, energy)
            peak = tl.maximum(
                tl.where(step % (size - 1) == 0, 0.0, peak), tl.max(z2, axis=0)
            )
            step += 1
            active = (step % (size - 1) != 0) | (peak > energy * energy * 1e-32)
    s = tl.sqrt(tl.sum(a * a + b * b, axis=0))
    # Invalid singular values must never alias destinations in the scatter.
    recovered = tl.sum(s * s, axis=0)
    s = tl.where(s < float("inf"), s, 0.0)
    # Sort destinations without permuting the working matrices.
    prior = (s[:, None] > s[None, :]) | (
        (s[:, None] == s[None, :]) & (idx[:, None] < j)
    )
    pos = tl.sum(prior.to(tl.int32), axis=0)
    # Keep the allocated width. Suppress numerical null directions before
    # the square root can amplify them across successive balanced splits.
    discard = pos >= rank
    if roundoff:
        tiny = s <= 1e-14 * tl.sqrt(energy)
        discard = discard | tiny
        root = tl.sqrt(tl.where(tiny, 0.0, s))
    else:
        root = tl.sqrt(s)
    inv = tl.where(root > 0, 1.0 / tl.where(root > 0, root, 1.0), 0.0)
    if transpose:
        lo = 2 * ((bond * rank + pos[None, :]) * rows + i)
        ro = 2 * ((bond * cols + i) * rank + pos[None, :])
    else:
        lo = 2 * ((bond * rows + i) * rank + pos[None, :])
        ro = 2 * ((bond * rank + pos[None, :]) * cols + i)
    keep = pos[None, :] < rank
    tl.store(left + lo, a * inv[None, :], keep & (i < rows))
    tl.store(left + lo + 1, b * inv[None, :], keep & (i < rows))
    tl.store(right + ro, vr * root[None, :], keep & (i < cols))
    tl.store(right + ro + 1, -vi * root[None, :], keep & (i < cols))
    last = tl.sum(tl.where(pos == rank - 1, s, 0.0), axis=0)
    first = tl.sum(tl.where(pos == rank, s, 0.0), axis=0)
    tail = tl.sum(tl.where(discard, s * s, 0.0), axis=0)
    valid = (
        (energy < float("inf"))
        & (peak <= energy * energy * 1e-24)
        & (tl.abs(recovered - energy) <= energy * 1e-11)
    )
    # A tiny absolute gap can still separate the retained space cleanly.
    # Bound the entire discarded norm by both 1e-9 of the input norm
    # and 1/16 of the smallest retained singular value.
    separated_tail = (tail <= 1e-18 * energy) & (256.0 * tail <= last * last)
    # A tie across the cut makes the retained subspace ambiguous.
    separated = (
        (rank >= tl.minimum(rows, cols))
        | (last - first > 1e-7 * tl.sqrt(energy))
        | ((height >= 32) & separated_tail)
        | (last <= 1e-12 * tl.sqrt(energy))
    )
    status = (valid & separated).to(tl.float64)
    if screen:
        # A small positive gap alone cannot establish subspace stability.
        # State 2 requires an independently validated end-to-end trajectory.
        pending = (
            valid
            & ~separated
            & (last > first)
            & (last * last <= 1e-12 * energy)
            & (tail <= 1e-12 * energy)
        )
        status = tl.where(pending, 2.0, status)
    tl.store(report + 3 * bond, status)
    tl.store(report + 3 * bond + 1, last - first)
    tl.store(report + 3 * bond + 2, tail)


@jit(
    do_not_specialize=[
        "rows", "cols", "rank", "transpose", "roundoff", "screen", "physical_first"
    ]
)
def _shared_jacobi(
    x: tl.tensor,
    left: tl.tensor,
    right: tl.tensor,
    report: tl.tensor,
    rows: tl.tensor,
    cols: tl.tensor,
    rank: tl.tensor,
    size: tl.constexpr,
    sweeps: tl.constexpr,
    height: tl.constexpr,
    transpose: tl.tensor,
    roundoff: tl.tensor,
    screen: tl.tensor,
    sweep_peak: tl.constexpr = False,
    fuse_layout: tl.constexpr = False,
    physical_first: tl.tensor = 0,
) -> None:
    # These flags are uniform across the grid. Keep the per-sweep loop
    # specialized to its tile but reuse it for both legs and orientations.
    _jacobi(
        x,
        left,
        right,
        report,
        rows,
        cols,
        rank,
        size,
        sweeps,
        height,
        transpose != 0,
        roundoff != 0,
        screen != 0,
        sweep_peak,
        fuse_layout,
        physical_first != 0,
    )


_DeviceSplit = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def balanced_jacobi(
    x: torch.Tensor,
    rank: int,
    *,
    device_report: bool | Literal["routing", "screened"] = False,
    roundoff: bool = False,
    independent_bonds: bool = False,
    shared_jacobi: bool = False,
    sweep_peak: bool = False,
    pair_layout: Literal["swap", "physical"] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float, float] | _DeviceSplit | None:
    """Split a pair, optionally deferring exact-split validation for graph replay.

    With device_report the caller must check the first report column on
    every replay before publishing either factor. Only the routing caller
    may request truncated reports and must account for every discarded tail.
    Only the strict leg of a dual trajectory may request "screened".
    Its status 2 requires a passing ordinary shadow and final overlap check.
    With pair_layout the contiguous (batch, 2L, 2R) buffer encodes
    (L, q, p, R) for "swap" or (p, q, L, R) for "physical".
    With independent_bonds the leading axis enumerates disjoint pairs of
    one circuit. Each row gets a distinct device report, including tails.
    """
    if (
        not x.is_cuda
        or (sweep_peak and not shared_jacobi)
        or (
            shared_jacobi
            and (
                x.dtype != torch.complex128
                or device_report not in ("routing", "screened")
            )
        )
        or (roundoff and (x.dtype != torch.complex128 or device_report is True))
        or x.dtype not in (torch.complex64, torch.complex128)
        or x.requires_grad
        or x.ndim != 3
        or (
            pair_layout is not None
            and (
                not shared_jacobi
                or pair_layout not in ("swap", "physical")
                or x.shape[1] % 2
                or x.shape[2] % 2
                or not x.is_contiguous()
            )
        )
        or (
            x.dtype == torch.complex128
            and max(x.shape[-2:]) > 16
            and (
                device_report not in ("routing", "screened")
                or max(x.shape[-2:]) > 32
                or rank > 16
            )
        )
        or (
            independent_bonds
            and (
                x.dtype != torch.complex128
                or device_report not in ("routing", "screened")
                or not 2 <= x.shape[0] <= 65535
            )
        )
        or (not independent_bonds and x.shape[0] != 1)
        or not 1 <= rank <= min(32, *x.shape[-2:])
        or (
            max(x.shape[-2:]) > 32
            and not (
                max(x.shape[-2:]) == 64
                and min(x.shape[-2:]) == rank
                and rank in (16, 32)
            )
        )
    ):
        return None

    if device_report:
        if device_report == "screened":
            if roundoff or x.dtype != torch.complex128:
                return None
            return _launch_device(
                x,
                rank,
                screen=True,
                shared=shared_jacobi,
                sweep_peak=sweep_peak,
                pair_layout=pair_layout,
            )
        if device_report != "routing" and rank != min(x.shape[-2:]):
            return None
        return _launch_device(
            x,
            rank,
            roundoff=roundoff,
            shared=shared_jacobi,
            sweep_peak=sweep_peak,
            pair_layout=pair_layout,
        )
    result = _launch(x, rank, roundoff=roundoff)
    # On wide tiles the null space can delay column orthogonalization.
    # Retry the adjoint with fewer active columns under the same validity checks.
    if result is None and x.shape[-2] < x.shape[-1] and 16 < x.shape[-1] <= 32:
        retry = _launch(x.mH, rank)
        if retry is not None:
            u, v, diagnostics = retry
            gap, weight = diagnostics[0]
            return v.mH.resolve_conj(), u.mH.resolve_conj(), gap, weight
    if result is None:
        return None
    left, right, diagnostics = result
    gap, weight = diagnostics[0]
    return left, right, gap, weight


_Bucket = tuple[torch.Tensor, torch.Tensor, list[tuple[float, float]]]


def balanced_jacobi_bucket(
    x: torch.Tensor, rank: int, *, device_report: bool = False, roundoff: bool = False
) -> _Bucket | _DeviceSplit | None:
    """Split independent bonds of one circuit, rejecting the entire bucket on failure."""
    if (
        not x.is_cuda
        or x.dtype not in (torch.complex64, torch.complex128)
        or (roundoff and x.dtype != torch.complex128)
        or (x.dtype == torch.complex128 and device_report)
        or x.requires_grad
        or x.ndim != 4
        or not 2 <= x.shape[0] <= 65535
        or x.shape[1] != 1
        or not 1 <= rank <= min(x.shape[-2:])
        or max(x.shape[-2:]) > (32 if x.dtype == torch.complex128 else 64)
    ):
        return None
    # Graph callers must validate every report row before using the outputs.
    if device_report:
        return _launch_device(x, rank)
    return _launch(x, rank, roundoff=roundoff)


def _tile(rows: int, cols: int, *, edge: bool = False) -> tuple[int, int, bool]:
    height = max(8, 1 << (max(rows, cols) - 1).bit_length())
    # Orthogonalize only the short dimension. For a wide input split
    # its transpose, then write the two transposed factors in reverse
    # order directly into the original layouts.
    # Keep the separate spatial bucket policy unchanged. Only the
    # single-pair launcher admits full-width 64 by 16/32 rectangles.
    narrow = edge or (16 <= height <= 32 and min(rows, cols) * 2 <= height)
    transpose = narrow and rows < cols
    size = max(8, 1 << (min(rows, cols) - 1).bit_length()) if narrow else height
    return height, size, transpose


@lru_cache(maxsize=128)
def _warm_tiles(
    device: int,
    tiles: tuple[tuple[int, int], ...],
    key: str,
    sweep_peak: bool = False,
    fuse_layout: bool = False,
) -> None:
    # Create the device binder on the caller before worker threads share it.
    # The JIT source key is part of the memoization key. Evicting a compiled
    # binary remains safe: the ordinary launch always performs its own lookup.
    _ = _shared_jacobi.device_caches[device]

    def compile_tile(tile: tuple[int, int]) -> None:
        height, size = tile
        with torch.cuda.device(device):
            _shared_jacobi.warmup(
                torch.float64,
                torch.float64,
                torch.float64,
                torch.float64,
                height,
                size,
                min(size, 16),
                size,
                12,
                height,
                0,
                0,
                1,
                sweep_peak=sweep_peak,
                fuse_layout=fuse_layout,
                physical_first=0,
                grid=(1,),
                num_warps=4 if size == 32 else 1,
            )

    # At most six tile shapes for complex128 graph ranks through 16.
    # Join and surface all compilation errors before CUDA graph capture.
    with ThreadPoolExecutor(max_workers=len(tiles)) as pool:
        list(pool.map(compile_tile, tiles))


def warm_shared_jacobi(
    shapes: set[tuple[int, int]],
    device: torch.device,
    *,
    sweep_peak: bool = False,
    fuse_layout: bool = False,
) -> None:
    """Compile the shared graph variants without allocating or launching tensors."""
    if device.type != "cuda" or device.index is None:
        raise ValueError("Expected an indexed CUDA device")
    if any(not (1 <= min(m, n) <= max(m, n) <= 32) for m, n in shapes):
        raise ValueError("Unsupported shared Jacobi dimensions")
    tiles = {_tile(m, n)[:2] for m, n in shapes}
    if len(tiles) > 1:
        with torch.cuda.device(device):
            _warm_tiles(
                device.index,
                tuple(sorted(tiles, reverse=True)),
                _shared_jacobi.cache_key,
                sweep_peak,
                fuse_layout,
            )


def _launch_device(
    x: torch.Tensor,
    rank: int,
    *,
    roundoff: bool = False,
    screen: bool = False,
    shared: bool = False,
    pair_layout: Literal["swap", "physical"] | None = None,
    sweep_peak: bool = False,
) -> _DeviceSplit:
    rows, cols = x.shape[-2:]
    bonds = x.shape[0]
    edge = x.ndim == 3 and max(rows, cols) > 32
    height, size, transpose = _tile(rows, cols, edge=edge)
    # One program owns both factors. Use more warps for larger
    # tiles to limit spills of the FP64 working set.
    warps = 4 if edge else {8: 1, 16: 1, 32: 4, 64: 8}[size]
    # Rank-deficient pairs with 32 active columns can still rotate near-null directions
    # after twelve sweeps. Keep the early exit and validation unchanged.
    sweeps = 16 if x.ndim != 3 or min(rows, cols) == rank == 32 else 12
    with torch.cuda.device(x.device):
        left = x.new_empty((*x.shape[:-2], rows, rank))
        right = x.new_empty((*x.shape[:-2], rank, cols))
        info = torch.empty((bonds, 3), device=x.device, dtype=torch.float64)
        kernel = _shared_jacobi if shared else _jacobi
        kernel[(bonds,)](
            torch.view_as_real(x.resolve_conj().resolve_neg().contiguous()),
            torch.view_as_real(right if transpose else left),
            torch.view_as_real(left if transpose else right),
            info,
            cols if transpose else rows,
            rows if transpose else cols,
            rank,
            size,
            sweeps,
            height,
            int(transpose) if shared else transpose,
            roundoff=int(roundoff) if shared else roundoff,
            screen=int(screen) if shared else screen,
            sweep_peak=sweep_peak,
            fuse_layout=pair_layout is not None,
            physical_first=int(pair_layout == "physical"),
            num_warps=warps,
        )
        return left, right, info


def _launch(x: torch.Tensor, rank: int, *, roundoff: bool = False) -> _Bucket | None:
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        left, right, info = _launch_device(x, rank, roundoff=roundoff)
        values = info.tolist()
    rows, cols = x.shape[-2:]
    if any(not valid for valid, _, _ in values):
        return None
    truncated = rank < min(rows, cols)
    return (
        left,
        right,
        [(gap, tail if truncated or roundoff else 0.0) for _, gap, tail in values],
    )


__all__ = ["balanced_jacobi", "balanced_jacobi_bucket"]
