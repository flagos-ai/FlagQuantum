"""Measure exact, unrouted quadratic synthesis with the native Rust compiler."""

import hashlib
import json
from collections import Counter
from itertools import combinations
from time import perf_counter

from flagquantum.compiler import CouplingMap
from flagquantum.compiler.artifacts import upstream_static_compilation as upstream
from flagquantum.compiler.construction.codegen.wide import wide_candidate
from flagquantum.compiler.frontends.python.python import capture
from flagquantum.core.ir import CircuitIR

BASIS = ("rz", "sx", "x", "cx")


def compile_native(source: CircuitIR) -> tuple[CircuitIR, float, float, float]:
    """Return the basis circuit, global phase and separate setup and compile times."""
    width = source.n_wires
    layout = tuple(range(width))
    start = perf_counter()
    target = upstream._prepare_native_topology(
        CouplingMap(width, combinations(layout, 2)), BASIS, optimization_level=0
    )
    ready = perf_counter()
    gates, initial, final, phase = target._compile_word(source, 17, layout)
    elapsed = perf_counter() - ready
    if initial != layout or final != layout:
        raise ValueError("unexpected routing in the all-to-all benchmark")
    return CircuitIR(width, tuple(gates)), phase, ready - start, elapsed


def measure(source: CircuitIR) -> dict[str, object]:
    """Measure full gate depth with simultaneous operations on disjoint qubits."""
    if any(g.name not in {"x", "cx", "ccx"} for g in source.instructions):
        raise ValueError("expected a reversible arithmetic circuit")
    digest = hashlib.sha256(
        repr([(g.name, g.wires) for g in source.instructions]).encode()
    ).hexdigest()
    mapped, phase, setup, elapsed = compile_native(source)
    start = perf_counter()
    layers = [0] * mapped.n_wires
    counts: Counter[str] = Counter()
    for gate in mapped.instructions:
        counts[gate.name] += 1
        layer = 1 + max(layers[q] for q in gate.wires)
        for q in gate.wires:
            layers[q] = layer
    return {
        "digest": digest,
        "qubits": source.n_wires,
        "ops": len(source.instructions),
        "counts": dict(counts),
        "cx": counts["cx"],
        "depth": max(layers),
        "phase": phase,
        "setup_s": setup,
        "native_s": elapsed,
        "metrics_s": perf_counter() - start,
    }


def dense(x: int, y: int) -> int:
    return 3 * x * x + 3 * x * y + 4 * y * y + 3 * x + 2 * y + 9


def benchmark(n: int = 32) -> dict[str, object]:
    """Compile the dense XOR workload with one input word of clean scratch."""
    graph = capture(dense, {"x": n, "y": n})
    block = graph.body.blocks[0]
    x, y = block.arguments
    width = int(block.operations[-1].operands[0].type.parameters[0])
    start = 2 * n + width
    candidate = wide_candidate(
        (graph,),
        graph.name,
        {x.id: tuple(range(n)), y.id: tuple(range(n, 2 * n))},
        tuple(range(2 * n, start)),
        tuple(range(start, start + n)),
        n_qubits=start + n,
        scheduling="recompute",
        max_operations=100_000,
        max_workspace=n,
    )
    if candidate is None:
        raise ValueError("dense quadratic exceeded its synthesis budget")
    source = CircuitIR(start + candidate.peak_workspace, candidate.circuit.instructions)
    return {"bits": n, "workspace": candidate.peak_workspace, **measure(source)}


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True))
