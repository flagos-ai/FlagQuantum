"""Stream disjoint Pauli coefficient tiles on a CUDA device."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cupy as cp

_SOURCE = r"""
extern "C" __global__ void pauli_tiles(
    unsigned long long initial, unsigned first, unsigned size,
    const int* shifts, const unsigned char* delta, const double* factors,
    const double* branches, const unsigned long long* changes,
    const unsigned* split, const unsigned* peer, int gates, double* out) {
    const unsigned t = threadIdx.x;
    const unsigned i = blockIdx.x * 256 + t;
    const unsigned slot = first + i;
    unsigned long long key = initial;
    double w = i < size ? 1.0 : 0.0;
    __shared__ double other[256];
    for (int g = 0; g < gates; ++g) {
        const int a = shifts[2*g], b = shifts[2*g+1];
        const int j = 16*g + ((key >> a)&3) + 4*((key >> b)&3);
        if (peer[g]) {
            // Receive the contribution from the unique XOR partner. All
            // lanes participate, including zero coefficients and padding.
            const double sent = w * branches[j];
            if (peer[g] < 32) {
                w = w*factors[j] + __shfl_xor_sync(0xffffffff, sent, peer[g]);
            } else {
                other[t] = sent;
                __syncthreads();
                w = w*factors[j] + other[t ^ peer[g]];
                __syncthreads();
            }
        } else if (slot & split[g]) {
            key ^= changes[g];
            w *= branches[j];
        } else {
            w *= factors[j];
            const unsigned long long d = delta[j];
            key ^= (d & 3) << a;
            key ^= (d >> 2) << b;
        }
    }
    __shared__ unsigned count[256];
    count[t] = w != 0;
    other[t] = key & 0x5555555555555555ULL ? 0 : w;
    for (int gap = 128; gap; gap /= 2) {
        __syncthreads();
        if (t < gap) {
            other[t] += other[t+gap];
            count[t] += count[t+gap];
        }
    }
    if (!t) {
        out[2*blockIdx.x] = other[0];
        out[2*blockIdx.x+1] = count[0];
    }
}
"""


def tile_kernel() -> cp.RawKernel:
    """Keep the same multiply and addition boundaries as sparse readout."""
    import cupy as cp

    return cp.RawKernel(_SOURCE, "pauli_tiles", options=("--fmad=false",))
