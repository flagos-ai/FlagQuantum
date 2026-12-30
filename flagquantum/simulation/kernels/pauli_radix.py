"""Multi-block CUDA compaction and weighted radix selection for sparse sums."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cupy as cp


_SOURCE = r"""
// Positive IEEE doubles have the same ordering as their unsigned bits.
// Retain the exponent and four high mantissa bits. Clamp the tails into
// edge buckets, which still participate in exact boundary refinement.
__device__ int bucket(double x) {
    int b = (int)(__double_as_longlong(x) >> 48) - 960*16;
    return min(1023, max(0, b));
}

extern "C" __global__ void histogram(const double* w, int n, double* sums) {
    __shared__ double bins[1024];
    int t = threadIdx.x;
    for (int i=t; i<1024; i+=256) bins[i]=0;
    __syncthreads();
    for (long long i=blockIdx.x*256+t; i<n; i+=gridDim.x*256) {
        double x = fabs(w[i]);
        if (x != 0) atomicAdd(bins+bucket(x), x);
    }
    __syncthreads();
    for (int i=t; i<1024; i+=256) sums[blockIdx.x*1024+i]=bins[i];
}

extern "C" __global__ void boundary(const double* sums, int blocks,
                                     double allowance, double* state) {
    __shared__ double bins[1024];
    for (int i=threadIdx.x; i<1024; i+=256) {
        double total = 0;
        for (int j=0; j<blocks; ++j) total += sums[j*1024+i];
        bins[i]=total;
    }
    __syncthreads();
    if (!threadIdx.x) {
        double used = 0;
        int b = 0;
        while (b<1024 && used+bins[b]<=allowance) used += bins[b++];
        state[0]=b;
        state[1]=allowance-used;
    }
}

extern "C" __global__ void classify(const double* w, int n, const double* state,
                                     bool* edge, bool* keep, int* counts) {
    int i = blockIdx.x*256+threadIdx.x;
    double x = i<n ? fabs(w[i]) : 0;
    int b = bucket(x);
    bool selected = x!=0 && b==(int)state[0];
    if (i<n) {
        edge[i] = selected;
        keep[i] = x!=0 && b>(int)state[0];
    }
    int total = __syncthreads_count(selected);
    if (!threadIdx.x) counts[blockIdx.x] = total;
}

// Prefix counts locate the tile. Warp ballots preserve row order within it.
__device__ int position(bool live, const int* ends) {
    int t = threadIdx.x;
    unsigned votes = __ballot_sync(0xffffffff, live);
    __shared__ int sizes[8];
    if (!(t&31)) sizes[t/32]=__popc(votes);
    __syncthreads();
    if (!live) return -1;
    int dest = blockIdx.x ? ends[blockIdx.x-1] : 0;
    for (int j=0; j<t/32; ++j) dest+=sizes[j];
    return dest + __popc(votes & ((1u << (t&31))-1));
}

extern "C" __global__ void count_mask(const bool* mask, int n, int* counts) {
    int i = blockIdx.x*256+threadIdx.x;
    int total = __syncthreads_count(i<n && mask[i]);
    if (!threadIdx.x) counts[blockIdx.x]=total;
}

extern "C" __global__ void edge_rows(const bool* edge, int n, const int* ends,
                                      long long* rows) {
    int i = blockIdx.x*256+threadIdx.x;
    int dest = position(i<n && edge[i], ends);
    if (dest>=0) rows[dest]=i;
}

// One block per contiguous tile. Write the mask into the candidate array,
// which is private to this rotation. No global row-index array is needed.
extern "C" __global__ void count_rows(double* w, int n, double cutoff,
                                       const bool* keep, int adaptive,
                                       int* counts, double* losses) {
    int t = threadIdx.x, i = blockIdx.x*256+t;
    double x = i<n ? fabs(w[i]) : 0;
    bool drop = x!=0 && (adaptive ? !keep[i] : x<cutoff);
    if (drop) w[i]=0;
    double loss = drop ? x : 0;
    int count = x!=0 && !drop;
    __shared__ int sizes[8];
    __shared__ double mass[8];
    for (int gap=16; gap; gap/=2) {
        count += __shfl_down_sync(0xffffffff, count, gap);
        loss += __shfl_down_sync(0xffffffff, loss, gap);
    }
    if (!(t&31)) {
        sizes[t/32]=count;
        mass[t/32]=loss;
    }
    __syncthreads();
    if (!t) {
        int total=0;
        double sum=0;
        for (int j=0; j<8; ++j) { total+=sizes[j]; sum+=mass[j]; }
        counts[blockIdx.x]=total;
        losses[blockIdx.x]=sum;
    }
}

extern "C" __global__ void summary(const int* ends, const double* losses,
                                   int blocks, int half, double* status) {
    __shared__ double partial[256];
    int t = threadIdx.x;
    double sum=0;
    for (int i=t; i<blocks; i+=256) sum+=losses[i];
    partial[t]=sum;
    for (int gap=128; gap; gap/=2) {
        __syncthreads();
        if (t<gap) partial[t]+=partial[t+gap];
    }
    if (!t) {
        status[0]=ends[blocks-1];
        status[1]=partial[0];
        status[2]=(half%256==0 && ends[half/256-1]==half && ends[blocks-1]==half);
    }
}

typedef unsigned long long Word;
extern "C" __global__ void scatter(const double* w, const Word* keys,
    const Word* change, const int* ends, int half, int words,
    Word* out, double* values) {
    int t = threadIdx.x, i = blockIdx.x*256+t;
    double x = i<2*half ? w[i] : 0;
    int dest = position(x!=0, ends);
    if (dest<0) return;
    long long src = (long long)(i<half ? i : i-half)*words;
    for (int k=0; k<words; ++k)
        out[(long long)dest*words+k]=keys[src+k] ^ (i<half ? 0ULL : change[k]);
    values[dest]=x;
}
"""


@lru_cache(maxsize=32)
def _kernel(device: int, name: str) -> cp.RawKernel:
    """Cache launches separately for each active CUDA device."""
    import cupy as cp

    return cp.RawKernel(_SOURCE, name)


def mask_rows(mask: cp.ndarray, counts: cp.ndarray | None = None) -> cp.ndarray:
    """Find live indices in input order using warp ballots and tile counts."""
    import cupy as cp
    import numpy as np

    n = mask.size
    if mask.ndim != 1 or mask.dtype != cp.bool_ or not mask.flags.c_contiguous:
        raise ValueError("Expected a contiguous boolean mask")
    if not 0 < n < 2**31:
        return cp.flatnonzero(mask)
    device = mask.device.id
    tiles = (n + 255) // 256
    if counts is None:
        counts = cp.empty(tiles, dtype=cp.int32)
        _kernel(device, "count_mask")((tiles,), (256,), (mask, np.int32(n), counts))
    ends = cp.cumsum(counts, dtype=cp.int32)
    rows = cp.empty(int(ends[-1]), dtype=cp.int64)
    if len(rows):
        _kernel(device, "edge_rows")((tiles,), (256,), (mask, np.int32(n), ends, rows))
    return rows


def radix_keep(weights: cp.ndarray, allowance: float) -> cp.ndarray:
    """Discard the smallest magnitudes, resolving boundary ties in row order."""
    import cupy as cp
    import numpy as np

    if (
        weights.ndim != 1
        or weights.dtype != cp.float64
        or not weights.flags.c_contiguous
        or not 0 < weights.size < 2**31
    ):
        raise ValueError("Expected a nonempty contiguous float64 candidate vector")
    n = len(weights)
    device = weights.device.id
    blocks = min(256, (n + 2047) // 2048)
    sums = cp.empty((blocks, 1024), dtype=cp.float64)
    state = cp.empty(2, dtype=cp.float64)
    edge = cp.empty(n, dtype=cp.bool_)
    keep = cp.empty_like(edge)
    _kernel(device, "histogram")((blocks,), (256,), (weights, np.int32(n), sums))
    _kernel(device, "boundary")(
        (1,), (256,), (sums, np.int32(blocks), np.float64(allowance), state)
    )
    tiles = (n + 255) // 256
    counts = cp.empty(tiles, dtype=cp.int32)
    _kernel(device, "classify")(
        (tiles,), (256,), (weights, np.int32(n), state, edge, keep, counts)
    )
    rows = mask_rows(edge, counts)
    if len(rows):
        mag = cp.abs(weights[rows])
        order = cp.argsort(mag, kind="stable")
        keep[rows[order]] = cp.cumsum(mag[order]) > state[1:2]
    return keep


def compact(
    keys: cp.ndarray,
    weights: cp.ndarray,
    change: cp.ndarray,
    cutoff: float,
    allowance: float,
) -> tuple[cp.ndarray, cp.ndarray, float]:
    """Compact primary then secondary rows and read back count and loss together."""
    import cupy as cp
    import numpy as np

    half, words = keys.shape
    if (
        not 0 < half < 2**30
        or not 0 < words <= 32
        or keys.dtype != cp.uint64
        or change.dtype != cp.uint64
        or weights.dtype != cp.float64
        or weights.shape != (2 * half,)
        or change.shape != (words,)
        or not all(
            a.flags.c_contiguous and a.device == keys.device
            for a in (keys, weights, change)
        )
    ):
        raise ValueError(
            "Expected aligned primary and secondary candidates on one device"
        )
    n = len(weights)
    device = keys.device.id
    blocks = (n + 255) // 256
    counts = cp.empty(blocks, dtype=cp.int32)
    losses = cp.empty(blocks, dtype=cp.float64)
    status = cp.empty(3, dtype=cp.float64)
    keep = (
        radix_keep(weights, allowance) if allowance > 0 else cp.empty(1, dtype=cp.bool_)
    )
    _kernel(device, "count_rows")(
        (blocks,),
        (256,),
        (
            weights,
            np.int32(n),
            np.float64(cutoff),
            keep,
            np.int32(allowance > 0),
            counts,
            losses,
        ),
    )
    ends = cp.cumsum(counts, dtype=cp.int32)
    _kernel(device, "summary")(
        (1,), (256,), (ends, losses, np.int32(blocks), np.int32(half), status)
    )
    size, loss, unchanged = status.get()
    if unchanged:
        return keys, weights[:half], float(loss)
    out = cp.empty((int(size), words), dtype=cp.uint64)
    values = cp.empty(int(size), dtype=cp.float64)
    if size:
        _kernel(device, "scatter")(
            (blocks,),
            (256,),
            (weights, keys, change, ends, np.int32(half), np.int32(words), out, values),
        )
    return out, values, float(loss)
