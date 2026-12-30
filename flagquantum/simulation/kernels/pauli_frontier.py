"""Bounded persistent CUDA execution of a sparse Pauli plan prefix."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .pauli_sparse import _HASH, _SELECT

if TYPE_CHECKING:
    import cupy as cp


# A single block owns both banks. Each rotation takes at most 1024 inputs,
# expands to at most 2048 candidates, then writes survivors in stable order
# to the opposite bank. The host resumes only at a complete gate boundary.
_FRONTIER = r"""
extern "C" __global__ void frontier(
    Word* keys, double* weights, const int* shifts, const unsigned char* delta,
    const double* factor, const double* branch, const Word* changes,
    const unsigned char* flags, int words, int gates, int remaining,
    double cutoff, int cap, double budget, double* status) {
    keys += blockIdx.x * 4096 * words;
    weights += blockIdx.x * 4096;
    status += blockIdx.x * 6;
    __shared__ int slots[2048];
    __shared__ unsigned char keep[2048];
    __shared__ int counts[256];
    __shared__ double losses[256];
    const int t = threadIdx.x;
    int n = 1, bank = 0, start = 0;
    double loss = 0;
    for (int g = 0; g < gates; ++g) {
        if (!flags[g] && g+1 != gates) continue;
        Word* rows = keys + bank * words;
        double* vals = weights + bank;
        const Word* change = changes + g * words;
        // Bits above the mode select an independent local split.
        const unsigned owner = flags[g] >> 2;
        const bool overlap = flags[g] == 2;
        const unsigned mask = (1u << (32 - __clz(2*n - 1))) - 1;
        if (overlap) {
            for (int i = t; i <= mask; i += 256) slots[i] = -1;
            __syncthreads();
        }
        for (int i = t; i < n; i += 256) {
            Word* row = rows + i * words;
            double w = vals[i];
            for (int h = start; h <= g; ++h) {
                const int a = shifts[2*h], b = shifts[2*h+1];
                const int j = 16*h + ((row[a/64] >> (a%64)) & 3)
                                  + 4*((row[b/64] >> (b%64)) & 3);
                if (h == g) vals[n+i] = w * branch[j];
                w *= factor[j];
                const Word d = delta[j];
                row[a/64] ^= (d & 3) << (a%64);
                row[b/64] ^= (d >> 2) << (b%64);
            }
            if (owner) {
                if (blockIdx.x & owner) w = 0;
                else vals[n+i] = 0;
            }
            vals[i] = w;
            if (overlap) {
                unsigned pos = slot(row, nullptr, words) & mask;
                while (atomicCAS(slots+pos, -1, i) != -1) pos = (pos+1) & mask;
            }
        }
        __syncthreads();
        start = g+1;
        if (!flags[g]) break;
        if (overlap) {
            for (int i = t; i < n; i += 256) {
                if (vals[n+i] == 0) continue;
                const Word* row = rows + i * words;
                unsigned pos = slot(row, change, words) & mask;
                while (slots[pos] >= 0) {
                    int target = slots[pos], k = 0;
                    while (k < words && (row[k] ^ change[k]) == rows[target*words+k]) ++k;
                    if (k == words) {
                        // Each destination has exactly one possible XOR source.
                        vals[target] += vals[n+i];
                        vals[n+i] = 0;
                        break;
                    }
                    pos = (pos+1) & mask;
                }
            }
            __syncthreads();
        }
        const double allowance = budget >= 0 ? (budget-loss)/remaining : 0;
        --remaining;
        const bool rank = cap < 2*n || allowance > 0;
        if (rank) {
            select_block(vals, keep, 2*n, mask+1, cutoff, cap, allowance);
            __syncthreads();
        }
        const int chunk = (2*n+255)/256, begin = t*chunk, end = min(2*n, begin+chunk);
        int count = 0;
        double dropped = 0;
        for (int i = begin; i < end; ++i) {
            bool live = vals[i] != 0 && (rank ? keep[i] : fabs(vals[i]) >= cutoff);
            keep[i] = live;
            count += live;
            if (!live) dropped += fabs(vals[i]);
        }
        counts[t] = count;
        losses[t] = dropped;
        __syncthreads();
        for (int gap = 1; gap < 256; gap *= 2) {
            int c = t >= gap ? counts[t-gap] : 0;
            double d = t >= gap ? losses[t-gap] : 0;
            __syncthreads();
            counts[t] += c;
            losses[t] += d;
            __syncthreads();
        }
        bank ^= 2048;
        int out = bank + (t ? counts[t-1] : 0);
        for (int i = begin; i < end; ++i) {
            if (!keep[i]) continue;
            const Word* src = rows + (i < n ? i : i-n)*words;
            for (int k = 0; k < words; ++k)
                keys[out*words+k] = src[k] ^ (i < n ? 0ULL : change[k]);
            weights[out++] = vals[i];
        }
        n = counts[255];
        loss += losses[255];
        __syncthreads();
        if (!n || n > 1024 || (budget >= 0 && loss > budget)) break;
    }
    // When this block completed the program, reduce the diagonal here.
    // Reuse the loss scratch only after every lane has consumed it.
    __syncthreads();
    double total = 0;
    if (start == gates) {
        for (int i = t; i < n; i += 256) {
            Word x = 0;
            for (int k = 0; k < words; ++k)
                x |= keys[(bank+i)*words+k];
            if (!(x & 0x5555555555555555ULL)) total += weights[bank+i];
        }
        losses[t] = total;
        for (int gap = 128; gap; gap /= 2) {
            __syncthreads();
            if (t < gap) losses[t] += losses[t+gap];
        }
        __syncthreads();
        if (!t) total = losses[0];
    }
    if (!t) {
        status[5] = total;
        status[0] = bank;
        status[1] = n;
        status[2] = start;
        status[3] = remaining;
        status[4] = loss;
    }
}
"""


def frontier_kernel() -> cp.RawKernel:
    """Compile the prefix kernel with the same hash and selector as the general path."""
    import cupy as cp

    return cp.RawKernel(_HASH + _SELECT + _FRONTIER, "frontier")
