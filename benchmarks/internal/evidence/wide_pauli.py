"""Match the Julia circuit cases and measure GPU merging and pruning separately."""

from __future__ import annotations

import argparse
import statistics
import time

import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan


def measure(n: int, active: int, mixed: bool, cutoff: float, device: str) -> None:
    sites = [i * (n - 1) // (active - 1) for i in range(active)]
    circuit = fq.Circuit(n)
    for q in sites:
        circuit.h(q)
    for i, q in enumerate(sites):
        circuit.rz(q, 0.12 + 0.023 * (i % 5))
    if mixed:
        for a, b in zip(sites, sites[1:], strict=False):
            circuit.cx(a, b).ry(a, -0.13)
    label = "".join("X" if q in sites else "I" for q in range(n))
    plan = SparsePauliPlan(circuit.to_ir(), device=device)
    result = plan.readout(label, cutoff=cutoff)
    times = []
    for _ in range(9):
        t = time.perf_counter()
        plan.readout(label, cutoff=cutoff)
        times.append(1000 * (time.perf_counter() - t))
    print(
        n,
        active,
        int(mixed),
        cutoff,
        result.term_count,
        result.expectation,
        statistics.median(times),
        sep=",",
        flush=True,
    )


def full_width(device: str) -> None:
    """Touch every wire, including a CNOT ladder before the rotations."""
    print("width,rotations,terms,expectation,median_ms")
    for n in (32, 128, 1024):
        circuit = fq.Circuit(n)
        for q in range(n):
            circuit.h(q)
        for q in range(n - 1):
            circuit.cx(q, q + 1)
        for i in range(12):
            circuit.rz(i * (n - 1) // 11, 0.12 + 0.023 * (i % 5))
        plan = SparsePauliPlan(circuit.to_ir(), device=device)
        label = "X" * n
        result = plan.readout(label)
        samples = []
        for _ in range(9):
            start = time.perf_counter()
            plan.readout(label)
            samples.append(1000 * (time.perf_counter() - start))
        print(
            n,
            12,
            result.term_count,
            result.expectation,
            statistics.median(samples),
            sep=",",
            flush=True,
        )


def scaling(device: str) -> None:
    """Exercise disjoint splits, colliding branches, term caps and adaptive budgets."""
    print("active,mode,terms,expectation,discarded_l1,median_ms")
    for active in (10, 16, 19):
        for mode in ("split", "merge", "cap", "budget"):
            c = fq.Circuit(active)
            for q in range(active):
                c.h(q)
            if mode != "split":
                for q in range(4):
                    c.rz(q, 0.10)
            for q in range(active):
                c.rz(q, 0.15 + q * 0.004)
            plan = SparsePauliPlan(c.to_ir(), device=device)
            cap = 1024 if mode == "cap" else None
            budget = 0.01 if mode == "budget" else None
            label = "X" * active
            times = []
            for _ in range(8):
                t = time.perf_counter()
                result = plan.readout(label, max_terms=cap, error_budget=budget)
                times.append(1000 * (time.perf_counter() - t))
            print(
                active,
                mode,
                result.term_count,
                result.expectation,
                result.discarded_l1,
                statistics.median(times[1:]),
                sep=",",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scaling", action="store_true")
    mode.add_argument("--full-width", action="store_true")
    args = parser.parse_args()
    if args.full_width:
        full_width(args.device)
    elif args.scaling:
        scaling(args.device)
    else:
        print("width,active,mixed,cutoff,terms,expectation,median_ms")
        for width in (32, 128, 1024):
            for case in (
                (8, False, 0.0),
                (12, False, 0.0),
                (8, True, 0.0),
                (12, True, 1e-4),
            ):
                measure(width, *case, device=args.device)
        for width, active in ((32, 18), (128, 18), (1024, 16)):
            measure(width, active, False, 0.0, args.device)
