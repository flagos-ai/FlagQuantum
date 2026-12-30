"""Exact wide sparse readout with an analytically sized Pauli expansion."""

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


def chain(width: int, anchors: int) -> tuple[fq.Circuit, str]:
    """Only the longest string anticommutes with the next alternating edge."""
    c = fq.Circuit(width)
    for i in range(anchors):
        c.h(i)
    for i in reversed(range(anchors, width - 1)):
        gate = c.rxx if (i - anchors) % 2 == 0 else c.rzz
        if i == width - 2:
            gate(i, i + 1, 0.19)
        gate(i, i + 1, 0.91)
    for i in range(anchors):
        c.rz(i, 0.4)
    return c, "X" * anchors + "Z" + "I" * (width - anchors - 1)


def measure(width: int, anchors: int, layout: str, ranks: int) -> None:
    c, label = chain(width, anchors)
    ir = c.to_ir()
    devices = tuple(range(ranks))
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        start = time.perf_counter()
        if layout == "reference":
            base = SparsePauliPlan(ir, device="cuda")
        else:
            plan = ShardedPauliPlan(ir, label, devices=devices, layout=layout)
        setup = 1000 * (time.perf_counter() - start)
        samples = []
        for _ in range(9):
            start = time.perf_counter()
            out = base.readout(label) if layout == "reference" else plan.readout()
            samples.append(1000 * (time.perf_counter() - start))
            assert out.term_count == (width - anchors) * 2**anchors
            assert (
                abs(out.expectation - math.cos(0.4) ** anchors * math.cos(0.91)) < 1e-12
            )
        reserved = []
        for d in devices:
            with cp.cuda.Device(d):
                reserved.append(pool.total_bytes())
        evidence = asdict(out)
        if layout != "reference":
            evidence["slots"] = plan.size
        print(
            json.dumps(
                dict(
                    width=width,
                    anchors=anchors,
                    layout=layout,
                    ranks=ranks,
                    setup_ms=setup,
                    median_ms=statistics.median(samples[2:]),
                    pool_reserved_bytes=reserved,
                    **evidence,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    for n, a in ((24, 3), (64, 3), (128, 3), (128, 6)):
        measure(n, a, "reference", 1)
        for count in (1, 2, 4, 8):
            if count <= cp.cuda.runtime.getDeviceCount():
                if n == 24:
                    measure(n, a, "dense", count)
                measure(n, a, "sparse", count)
