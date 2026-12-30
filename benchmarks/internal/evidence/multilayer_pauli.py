"""Single-node strong scaling of an edge correlation in weighted MaxCut QAOA."""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import asdict

import cupy as cp
import torch

import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sharded import ShardedPauliPlan


def measure(n: int, depth: int) -> None:
    circuit = fq.Circuit(n)
    for i in range(n):
        circuit.h(i)
    for layer in range(depth):
        for i in range(1, n):
            circuit.rzz(0, i, -(0.31 + 0.04 * layer) * (1 + 0.017 * i))
        for i in range(n):
            circuit.rx(i, 0.37 - 0.023 * layer)
    z = torch.tensor([1.0, -1.0])
    probs = circuit.state().reshape(2, 2, -1).abs().square().sum(dim=-1).cpu()
    expected = (probs * z[:, None] * z[None, :]).sum().item()
    label = "ZZ" + "I" * (n - 2)
    ir = circuit.to_ir()
    prior = None
    for ranks in (1, 2, 4, 8):
        if ranks > cp.cuda.runtime.getDeviceCount():
            break
        devices = tuple(range(ranks))
        pool = cp.cuda.MemoryPool()
        with cp.cuda.using_allocator(pool.malloc):
            plan = ShardedPauliPlan(ir, label, devices=devices)
            times = []
            for _ in range(9):
                t = time.perf_counter()
                result = plan.readout()
                times.append(1000 * (time.perf_counter() - t))
        assert math.isclose(result.expectation, expected, abs_tol=1e-6, rel_tol=0)
        if prior is not None:
            assert result.term_count == prior.term_count
            assert math.isclose(
                result.expectation, prior.expectation, abs_tol=1e-12, rel_tol=0
            )
        prior = result
        reserved = []
        for d in devices:
            with cp.cuda.Device(d):
                reserved.append(pool.total_bytes())
        print(
            json.dumps(
                dict(
                    case="weighted_star",
                    qubits=n,
                    depth=depth,
                    statevector_expectation=expected,
                    slots=plan.size,
                    median_ms=statistics.median(times[2:]),
                    pool_reserved_bytes=reserved,
                    **asdict(result),
                )
            ),
            flush=True,
        )
        del plan, pool


if __name__ == "__main__":
    for width, layers in ((12, 2), (12, 3), (13, 3), (14, 3)):
        measure(width, layers)
