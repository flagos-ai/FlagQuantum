"""Single-node, forward-only strong scaling of one exact Pauli observable."""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict

import cupy as cp

import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sharded import ShardedPauliPlan
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan


def measure(case: str, n: int) -> None:
    c = fq.Circuit(n)
    for i in range(n):
        c.h(i)
    if case == "repeated":
        for i in range(6):
            c.rz(i, 0.071)
        for i in range(n):
            c.rz(i, 0.12 + 0.003 * i)
        label = "X" * n
    else:
        for i in range(1, n):
            if case == "qaoa_star":
                c.rzz(0, i, -0.31 * (1 + 0.017 * i))
            else:
                c.rzz(i - 1, i, 0.23)
        for i in range(n):
            c.rx(i, 0.37)
        label = (
            "ZZ" + "I" * (n - 2)
            if case == "qaoa_star"
            else "Y" + ("IX" * n)[: n - 2] + "Y"
        )
    ir = c.to_ir()
    pool = cp.cuda.MemoryPool()
    prior = None
    for ranks in (1, 2, 4, 8):
        if ranks > cp.cuda.runtime.getDeviceCount():
            break
        for d in range(ranks):
            with cp.cuda.Device(d):
                pool.free_all_blocks()
        with cp.cuda.using_allocator(pool.malloc):
            plan = ShardedPauliPlan(ir, label, devices=tuple(range(ranks)))
            samples = []
            for _ in range(11):
                start = time.perf_counter()
                result = plan.readout()
                samples.append(1000 * (time.perf_counter() - start))
        if prior is not None:
            assert result.term_count == prior.term_count
            assert math.isclose(
                result.expectation, prior.expectation, abs_tol=1e-12, rel_tol=0
            )
        prior = result
        reserved = []
        for d in range(ranks):
            with cp.cuda.Device(d):
                reserved.append(pool.total_bytes())
        if case == "repeated":
            expected = math.prod(
                math.cos(0.12 + 0.003 * i + (0.071 if i < 6 else 0)) for i in range(n)
            )
            assert result.term_count == 2**n
            assert math.isclose(result.expectation, expected, abs_tol=1e-12, rel_tol=0)
        print(
            json.dumps(
                dict(
                    case=case,
                    qubits=n,
                    slots=plan.size,
                    pool_reserved_bytes=reserved,
                    median_ms=statistics.median(samples[2:]),
                    **asdict(result),
                )
            ),
            flush=True,
        )
        del plan
    if n <= 26:
        assert prior is not None
        with cp.cuda.Device(0):
            sparse = SparsePauliPlan(ir, device="cuda")
            times = []
            for _ in range(11):
                start = time.perf_counter()
                ref = sparse.readout(label)
                times.append(1000 * (time.perf_counter() - start))
            assert ref.term_count == prior.term_count
            assert math.isclose(
                ref.expectation, prior.expectation, abs_tol=1e-12, rel_tol=0
            )
            print(
                json.dumps(
                    dict(
                        case=case,
                        qubits=n,
                        baseline="sparse",
                        median_ms=statistics.median(times[2:]),
                        terms=ref.term_count,
                        expectation=ref.expectation,
                    )
                ),
                flush=True,
            )
            del sparse
            cp.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    measure("qaoa_star", 24)
    measure("ising_chain", 25)
    measure("repeated", 24)
    measure("repeated", 26)
    measure("repeated", 28)
