"""Fuse a Clifford run and its following Pauli rotation in one CUDA launch."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cupy as cp


def sparse_kernel() -> cp.ElementwiseKernel:
    """Each input contributes a primary term and at most one secondary term."""

    import cupy as cp

    return cp.ElementwiseKernel(
        "uint64 key, float64 weight, raw int32 shifts, raw uint64 delta, "
        "raw float64 factor, raw float64 branch, int32 start, int32 stop",
        "uint64 updated, float64 primary, float64 secondary",
        """
        unsigned long long k = key;
        double w = weight;
        double extra = 0;
        for (long long g = start; g < stop; ++g) {
            const int a = (k >> shifts[2*g]) & 3;
            const int b = (k >> shifts[2*g+1]) & 3;
            const long long j = 16*g + a + 4*b;
            extra = w * branch[j];
            w *= factor[j];
            k ^= delta[j];
        }
        updated = k;
        primary = w;
        secondary = extra;
        """,
        "fq_sparse_pauli",
    )
