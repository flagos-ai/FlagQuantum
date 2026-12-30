"""Compare zero-state expectations on identical, prebuilt Clifford + rotation circuits."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections.abc import Callable

import cupy as cp
import qiskit
import qiskit_aer
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator

import flagquantum as fq
from flagquantum.simulation.pauli_propagation.sparse import SparsePauliPlan


def median_ms(fn: Callable[[], object]) -> float:
    fn()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        fn()
        times.append(1000 * (time.perf_counter() - start))
    return round(statistics.median(times), 5)


def compare_expansion(ir: fq.CircuitIR, reference: QuantumCircuit, label: str) -> None:
    """Include plan construction and conversion to a signed host dictionary."""

    from qiskit.quantum_info import SparsePauliOp
    from qiskit_addon_obp import backpropagate
    from qiskit_addon_obp.utils.simplify import OperatorBudget

    observable = SparsePauliOp(label[::-1])
    options = OperatorBudget(atol=0.0, rtol=0.0)

    def obp() -> dict[str, complex]:
        operator, rest, _ = backpropagate(
            observable, [reference], operator_budget=options
        )
        assert not rest
        return {word[::-1]: v for word, v in operator.to_list()}

    def expansion(device: str) -> dict[str, float]:
        plan = SparsePauliPlan(ir, device=device)
        terms = plan.readout(label, return_terms=True).terms
        assert terms is not None
        return terms

    expected = obp()
    largest = 0.0
    for device in ("cpu", "cuda"):
        result = expansion(device)
        largest = max(
            largest,
            max(
                abs(result.get(k, 0) - expected.get(k, 0))
                for k in result.keys() | expected.keys()
            ),
        )
    assert largest < 1e-10
    print(
        json.dumps(
            dict(
                wires=len(label),
                terms=len(expected),
                coefficient_error=largest,
                obp_ms=median_ms(obp),
                cpu_expansion_ms=median_ms(lambda: expansion("cpu")),
                gpu_expansion_ms=median_ms(lambda: expansion("cuda")),
            )
        ),
        flush=True,
    )


def benchmark(
    width: int, active: int, repeat: bool, *, expansion: bool = False
) -> None:
    circuit = fq.Circuit(width)
    reference = QuantumCircuit(width)
    for q in range(width):
        circuit.h(q)
        reference.h(q)
    for q in range(width - 1):
        circuit.cx(q, q + 1)
        reference.cx(q, q + 1)
    for q in range(active):
        theta = 0.01 + (q % 5) * 0.023
        circuit.rz(q, theta)
        reference.rz(theta, q)
    if repeat:
        for q in range(active - 1):
            circuit.cx(q, q + 1).ry(q, -0.13)
            reference.cx(q, q + 1)
            reference.ry(-0.13, q)
    label = "X" * width
    if expansion:
        compare_expansion(circuit.to_ir(), reference, label)
        return
    reference.save_expectation_value(Pauli(label[::-1]), list(range(width)))
    sim = AerSimulator(method="statevector", precision="double", max_parallel_threads=1)

    def aer() -> float:
        return float(sim.run(reference, shots=1).result().data(0)["expectation_value"])

    expected = aer()
    ir = circuit.to_ir()
    cpu = SparsePauliPlan(ir)
    gpu = SparsePauliPlan(ir, device="cuda")
    exact = cpu.readout(label)
    result = gpu.readout(label)
    approx = gpu.readout(label, error_budget=0.01)
    assert math.isclose(exact.expectation, expected, abs_tol=1e-10, rel_tol=0)
    assert math.isclose(result.expectation, expected, abs_tol=1e-10, rel_tol=0)
    assert abs(approx.expectation - expected) <= approx.discarded_l1 + 1e-10
    assert approx.discarded_l1 <= 0.01
    print(
        json.dumps(
            dict(
                wires=width,
                active=active,
                mixed=repeat,
                expectation=expected,
                exact_terms=result.term_count,
                kept_terms=approx.term_count,
                exact_error=abs(result.expectation - expected),
                error=abs(approx.expectation - expected),
                bound=approx.discarded_l1,
                aer_ms=median_ms(aer),
                cpu_ms=median_ms(lambda: cpu.readout(label)),
                gpu_ms=median_ms(lambda: gpu.readout(label)),
                gpu_with_plan_ms=median_ms(
                    lambda: SparsePauliPlan(ir, device="cuda").readout(label)
                ),
                budget_gpu_ms=median_ms(lambda: gpu.readout(label, error_budget=0.01)),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--obp",
        action="store_true",
        help="Compare full sparse coefficient maps with Qiskit Addon OBP",
    )
    if parser.parse_args().obp:
        for sample in ((10, 8, False), (16, 8, False), (12, 8, True)):
            benchmark(*sample, expansion=True)
        raise SystemExit(0)
    print(
        json.dumps(
            dict(
                qiskit=qiskit.__version__,
                aer=qiskit_aer.__version__,
                cupy=cp.__version__,
                gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            )
        ),
        flush=True,
    )
    for case in (
        (10, 8, False),
        (16, 8, False),
        (22, 8, False),
        (16, 16, False),
        (20, 20, False),
        (12, 8, True),
        (20, 10, True),
    ):
        benchmark(*case)
