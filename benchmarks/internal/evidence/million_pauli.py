"""Measure large CUDA expansions, including CuPy pool reservations per case."""

from __future__ import annotations

import statistics
import time

import cupy as cp

import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan


def measure(width: int, active: int, mode: str) -> None:
    sites = [i * (width - 1) // (active - 1) for i in range(active)]
    circuit = fq.Circuit(width)
    for q in sites:
        circuit.h(q)
    if mode != "split":
        for i in range(4):
            a, b = sites[i], sites[i + 1]
            circuit.cx(a, b).rz(a, 0.117 + 0.008 * i).cz(a, b).cx(a, b).rz(b, -0.071)
    for i, q in enumerate(sites):
        circuit.rz(q, 0.19 + 0.0031 * i)
    label = "".join("X" if i in sites else "I" for i in range(width))
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        plan = SparsePauliPlan(circuit.to_ir(), device="cuda")
        times = []
        for _ in range(9):
            start = time.perf_counter()
            out = plan.readout(
                label,
                cutoff=1e-6 if mode == "cutoff" else 0.0,
                error_budget=0.01 if mode == "budget" else None,
            )
            times.append(1000 * (time.perf_counter() - start))
        print(
            width,
            active,
            mode,
            out.term_count,
            out.expectation,
            out.discarded_l1,
            statistics.median(times[2:]),
            pool.total_bytes() / 2**20,
            sep=",",
            flush=True,
        )


if __name__ == "__main__":
    print("width,active,mode,terms,expectation,discarded_l1,median_ms,pool_mib")
    for n, active in ((32, 20), (128, 21), (32, 22)):
        for mode in ("split", "merge", "cutoff", "budget"):
            measure(n, active, mode)
