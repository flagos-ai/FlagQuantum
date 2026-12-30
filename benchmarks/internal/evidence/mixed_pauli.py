"""Time mixed Clifford/rotation readout with repeated overlapping generators."""

from __future__ import annotations

import argparse
import statistics
import time

import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan


def measure(width: int, active: int, mode: str, device: str) -> None:
    sites = [i * (width - 1) // (active - 1) for i in range(active)]
    c = fq.Circuit(width)
    for q in sites:
        c.h(q)
    for i in range(12):
        a, b = sites[i % active], sites[(i + 1) % active]
        c.cx(a, b).rz(a, 0.11 + i * 0.007).cz(a, b).cx(a, b).rz(b, -0.07)
    for i, q in enumerate(sites):
        c.rz(q, 0.14 + i * 0.003)
    plan = SparsePauliPlan(c.to_ir(), device=device)
    label = "".join("X" if q in sites else "I" for q in range(width))
    cap = 512 if mode == "cap" else None
    budget = 0.01 if mode == "budget" else None
    cutoff = 1e-6 if mode == "cutoff" else 0.0
    times = []
    for _ in range(10):
        start = time.perf_counter()
        out = plan.readout(label, max_terms=cap, error_budget=budget, cutoff=cutoff)
        times.append((time.perf_counter() - start) * 1000)
    print(
        width,
        active,
        mode,
        out.term_count,
        out.expectation,
        out.discarded_l1,
        statistics.median(times[1:]),
        sep=",",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    print("width,active,mode,terms,expectation,discarded_l1,median_ms")
    for width, active in ((32, 9), (128, 14), (32, 19)):
        for mode in ("exact", "cap", "cutoff", "budget"):
            measure(width, active, mode, args.device)
