"""CUDA sparse Pauli updates and exact matching of rotation partners."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cupy as cp


def sparse_kernel() -> cp.ElementwiseKernel:
    """Fuse a reverse Clifford run and its following rotation in place."""

    import cupy as cp

    return cp.ElementwiseKernel(
        "float64 weight, raw int32 shifts, raw uint8 delta, "
        "raw float64 factor, raw float64 branch, int32 start, int32 stop, int32 words",
        "raw uint64 keys, float64 primary, float64 secondary",
        """
        const long long base = (long long)i * words;
        double w = weight;
        double extra = 0;
        for (long long g = start; g < stop; ++g) {
            const int a = shifts[2*g], b = shifts[2*g+1];
            const long long ia = base + a/64, ib = base + b/64;
            const int x = (keys[ia] >> (a%64)) & 3;
            const int y = (keys[ib] >> (b%64)) & 3;
            const long long j = 16*g + x + 4*y;
            extra = w * branch[j];
            w *= factor[j];
            const unsigned long long d = delta[j];
            keys[ia] ^= (d & 3) << (a%64);
            keys[ib] ^= (d >> 2) << (b%64);
        }
        primary = w;
        secondary = extra;
        """,
        "fq_sparse_pauli",
    )


# Distinct incoming terms have distinct keys. Only the row index needs an
# atomic write. The second launch observes the complete table, and checks
# every word before accepting a candidate. There are no floating-point atomics.
_HASH = r"""
typedef unsigned long long Word;
__device__ unsigned slot(const Word* row, const Word* change, int words) {
    Word h = 0x9e3779b97f4a7c15ULL;
    for (int j = 0; j < words; ++j) {
        Word x = row[j] ^ (change ? change[j] : 0);
        h ^= x + (h << 6) + (h >> 2);
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    }
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    return (unsigned)(h ^ (h >> 31));
}

__device__ bool partner(const Word* row, const Word* other,
                        const Word* change, int words) {
    for (int k = 0; k < words; ++k)
        if ((row[k] ^ change[k]) != other[k]) return false;
    return true;
}

extern "C" __global__ void insert_keys(const Word* keys, const Word* change,
    double* primary, double* secondary, int* slots, int count, int words, unsigned mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Complete splits append a copy of the current rows, so flipping a
    // generator can correspond to toggling a single row bit. Infer a hint
    // per block, then verify the entire key for each pair before using it.
    if (count >= 8192 && !(count & (count-1))) {
        __shared__ int stride;
        if (!threadIdx.x) stride = 0;
        __syncthreads();
        if (threadIdx.x < 31 && (1u << threadIdx.x) < count) {
            int d = 1 << threadIdx.x;
            if (partner(keys, keys + (long long)d*words, change, words))
                stride = d;  // Input keys are unique.
        }
        __syncthreads();
        int target = i ^ stride;
        if (stride && partner(keys + (long long)i*words,
                              keys + (long long)target*words, change, words)) {
            // XOR is an involution. The other row skips insertion too.
            primary[target] += secondary[i];
            secondary[i] = 0;
            return;
        }
    }
    if (i >= count) return;
    unsigned pos = slot(keys + (long long)i * words, nullptr, words) & mask;
    while (atomicCAS(slots + pos, -1, i) != -1) pos = (pos + 1) & mask;
}

extern "C" __global__ void combine(const Word* keys, const Word* change,
    const int* slots, double* primary, double* secondary,
    int count, int words, unsigned mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || secondary[i] == 0) return;
    const Word* row = keys + (long long)i * words;
    unsigned pos = slot(row, change, words) & mask;
    while (slots[pos] != -1) {
        const int target = slots[pos];
        const Word* other = keys + (long long)target * words;
        if (partner(row, other, change, words)) {
            // XOR with a fixed generator is a bijection: one writer per target.
            primary[target] += secondary[i];
            secondary[i] = 0;
            return;
        }
        pos = (pos + 1) & mask;
    }
}
"""


def merge_partners(
    keys: cp.ndarray, change: cp.ndarray, primary: cp.ndarray, secondary: cp.ndarray
) -> None:
    """Fold matching branches in place. Keep unmatched branches for compaction."""

    import cupy as cp
    import numpy as np

    count, words = keys.shape
    if not 0 < count < 2**31:
        raise ValueError("CUDA hash table requires 1 to 2**31-1 terms")
    capacity = 1 << (2 * count - 1).bit_length()
    slots = cp.full(capacity, -1, dtype=cp.int32)
    grid = ((count + 255) // 256,)
    dims = (np.int32(count), np.int32(words), np.uint32(capacity - 1))
    cp.RawKernel(_HASH, "insert_keys")(
        grid, (256,), (keys, change, primary, secondary, slots, *dims)
    )
    cp.RawKernel(_HASH, "combine")(
        grid, (256,), (keys, change, slots, primary, secondary, *dims)
    )


# One block owns the small frontier. Order equal magnitudes by original row,
# matching a stable sort. A positive allowance removes a prefix of ascending
# magnitudes. A cap keeps a prefix of descending magnitudes instead.
_SELECT = r"""
__device__ void select_block(
    const double* values, unsigned char* keep, int n, int padded,
    double cutoff, int cap, double allowance) {
    __shared__ double mag[2048];
    __shared__ int row[2048];
    __shared__ double prefix[256];
    const int t = threadIdx.x;
    const bool adaptive = allowance > 0;
    for (int i = t; i < padded; i += 256) {
        row[i] = i;
        mag[i] = i < n ? (adaptive ? fabs(values[i]) : -fabs(values[i])) : 1.0e300;
    }
    __syncthreads();
    for (int size = 2; size <= padded; size *= 2) {
        for (int gap = size / 2; gap; gap /= 2) {
            for (int k = t; k < padded / 2; k += 256) {
                const int i = 2*k - (k & (gap-1));
                const int j = i + gap;
                bool greater = mag[i] > mag[j] || (mag[i] == mag[j] && row[i] > row[j]);
                if (greater != ((i & size) != 0)) {
                    double m = mag[i]; mag[i] = mag[j]; mag[j] = m;
                    int r = row[i]; row[i] = row[j]; row[j] = r;
                }
            }
            __syncthreads();
        }
    }
    if (!adaptive) {
        for (int i = t; i < n; i += 256)
            keep[row[i]] = i < cap && -mag[i] >= cutoff;
        return;
    }
    const int chunk = (n + 255) / 256;
    const int begin = t * chunk;
    const int end = min(n, begin + chunk);
    double sum = 0;
    for (int i = begin; i < end; ++i) sum += mag[i];
    prefix[t] = sum;
    __syncthreads();
    for (int gap = 1; gap < 256; gap *= 2) {
        double prev = t >= gap ? prefix[t-gap] : 0;
        __syncthreads();
        prefix[t] += prev;
        __syncthreads();
    }
    sum = t ? prefix[t-1] : 0;
    for (int i = begin; i < end; ++i) {
        sum += mag[i];
        keep[row[i]] = sum > allowance;
    }
}

extern "C" __global__ void select_terms(
    const double* values, unsigned char* keep, int n, int padded,
    double cutoff, int cap, double allowance) {
    select_block(values, keep, n, padded, cutoff, cap, allowance);
}
"""


def select_terms(
    values: cp.ndarray, cutoff: float, cap: int | None, allowance: float
) -> cp.ndarray:
    """Select up to 2048 terms without materializing a global sort or scan."""

    import cupy as cp
    import numpy as np

    n = len(values)
    if not 0 < n <= 2048 or values.dtype != cp.float64 or not values.flags.c_contiguous:
        raise ValueError("Expected 1 to 2048 contiguous float64 coefficients")
    keep = cp.empty(n, dtype=cp.bool_)
    cp.RawKernel(_SELECT, "select_terms")(
        (1,),
        (256,),
        (
            values,
            keep,
            np.int32(n),
            np.int32(1 << (n - 1).bit_length()),
            np.float64(cutoff),
            np.int32(min(cap or n, n)),
            np.float64(allowance),
        ),
    )
    return keep


# With disjoint branches no intermediate key can cancel another. A path is
# one bit per rotation, even when a commuting term has a zero branch.
_PATHS = r"""
extern "C" __global__ void paths(
    const unsigned long long* initial, const int* shifts,
    const unsigned char* delta, const double* factor, const double* branch,
    const unsigned long long* change, const unsigned char* rotations,
    int words, int gates, int paths, double* partial) {
    typedef unsigned long long Word;
    const int t = threadIdx.x;
    int path = blockIdx.x * 256 + t;
    double w = path < paths ? 1.0 : 0.0;
    Word key[32];
    for (int k = 0; k < words; ++k) key[k] = initial[k];
    for (long long g = 0; g < gates && w != 0; ++g) {
        const int a = shifts[2*g], b = shifts[2*g+1];
        const int x = (key[a/64] >> (a%64)) & 3;
        const int y = (key[b/64] >> (b%64)) & 3;
        const long long j = 16*g + x + 4*y;
        if (rotations[g] && (path & 1)) {
            w *= branch[j];
            for (int k = 0; k < words; ++k) key[k] ^= change[g*words+k];
        } else {
            w *= factor[j];
            const Word d = delta[j];
            key[a/64] ^= (d & 3) << (a%64);
            key[b/64] ^= (d >> 2) << (b%64);
        }
        path >>= rotations[g];
    }
    Word bits = 0;
    for (int k = 0; k < words; ++k) bits |= key[k];
    __shared__ double value[256];
    __shared__ int count[256];
    value[t] = (bits & 0x5555555555555555ULL) ? 0 : w;
    count[t] = w != 0;
    for (int stride = 128; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) {
            value[t] += value[t+stride];
            count[t] += count[t+stride];
        }
    }
    if (!t) {
        partial[2*blockIdx.x] = value[0];
        partial[2*blockIdx.x+1] = count[0];
    }
}
"""


def path_kernel() -> cp.RawKernel:
    """Run one bounded disjoint expansion in a single CUDA launch."""
    import cupy as cp

    return cp.RawKernel(_PATHS, "paths")


def gather_terms(
    rows: cp.ndarray, keys: cp.ndarray, change: cp.ndarray, weights: cp.ndarray
) -> tuple[cp.ndarray, cp.ndarray]:
    """Collect surviving keys and coefficients without intermediate index arrays."""
    import cupy as cp

    n, words = keys.shape
    out = cp.empty((len(rows), words), dtype=cp.uint64)
    values = cp.empty(len(rows), dtype=cp.float64)
    gather = cp.ElementwiseKernel(
        "int64 index, raw uint64 keys, raw uint64 change, raw float64 weights, "
        "int64 n, int32 words",
        "raw uint64 out, float64 value",
        """
        const long long src = (index < n ? index : index-n) * words;
        for (int k = 0; k < words; ++k)
            out[(long long)i*words+k] = keys[src+k] ^ (index < n ? 0ULL : change[k]);
        value = weights[index];
        """,
        "fq_sparse_gather",
    )
    gather(rows, keys, change, weights, cp.int64(n), cp.int32(words), out, values)
    return out, values
